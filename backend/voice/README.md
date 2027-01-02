# Voice layer

Voice mode lets you talk to the assistant and interrupt it the way you would interrupt a person. The server decides when you have finished speaking and whether something you said while it was talking was a real interruption. It also reads the tone of your voice so it can adjust how it answers.

The voice layer sits in front of the existing agent and does not change it. A spoken turn goes through the same `iter_chat_stream` as a typed message, with the same tools, memory and login checks.

Everything that decides anything runs on the server, and no service in the chain is paid. Two parts are free online services rather than self-hosted: speech recognition (the browser's Web Speech API) and speech synthesis (edge-tts).

## How it works

```
Browser                                      Server (FastAPI, /voice/ws)
───────                                      ───────────────────────────
Microphone ─► Silero VAD (speech start/end)  ─► VoiceSession (state machine)
          └─► audio, 16 kHz PCM            ─►   ├─ Smart Turn: has the user finished?
Web Speech API ─► words as they come       ─►   ├─ interruption rules + word lists
                                                ├─ SenseVoice + voice analysis: tone
Speaker ◄─ MP3 clips + word timings ◄─────────  ├─ agent (iter_chat_stream, unchanged)
                                                └─ edge-tts, one clip per sentence
```

1. The browser runs voice activity detection (VAD: telling speech apart from silence and noise) and streams the microphone audio to the server. Speech recognition stays in the browser for now, behind the `STTProvider` interface in `providers.py`, so it can be swapped for a server model later.
2. The server holds the conversation state: `IDLE`, `LISTENING`, `THINKING`, `SPEAKING` or `OVERLAP` (the user speaks while the assistant is talking). Every change of state is sent to the browser as an event.
3. When the user stops, the server decides whether the turn is over. If so, it sends the text to the agent and turns the reply into speech one sentence at a time.
4. Every reply can be cancelled. Audio from a cancelled reply that is still on its way is dropped by the browser.

| File | What it does |
|---|---|
| `ws.py` | The `/voice/token` and `/voice/ws` routes: login, origin check, limits, heartbeat |
| `session.py` | The state machine: turns, interruptions, replies, timings |
| `runtime.py` | Loads the models once, runs them off the event loop, connects the agent and edge-tts |
| `smart_turn.py` | End-of-turn model |
| `sensevoice.py` | Emotion, sound event and language model; also gives an English backup transcript |
| `prosody.py`, `tone.py` | Pitch, loudness and pace compared with the user's own normal; combined tone |
| `words.py` | Stop words, backchannels and answer words in English and Hindi, in Latin and Devanagari script |
| `echo.py` | Ignores the assistant's own voice when the microphone picks it up |
| `text_split.py` | Cuts the reply into sentences and removes Markdown before speaking |
| `config.py` | All settings; each can be overridden with an environment variable |
| `download_models.py` | Downloads the models and checks their SHA-256 |

On the browser side, `src/voiceServer.js` handles the socket and playback. `src/voiceChat.js` picks the voice mode:

- **Desktop browsers** use this server voice layer.
- **If the socket can't be opened,** they fall back to the older voice mode that runs only in the browser.
- **Phones and the Android app** keep the turn-based mode: the assistant listens, then speaks, and you can't interrupt it by voice.

## When a turn ends

- **VAD settings:** speech must last 200 ms to count, 250 ms of silence ends a speech segment, and 300 ms of audio before the start is kept.
- **Smart Turn runs on the whole turn** (the last 8 seconds) each time a speech segment ends. It looks at intonation and rhythm, not words.
  - If the turn sounds finished (probability ≥ 0.5), it is sent at once.
  - If it sounds unfinished ("I want to book a…"), the server waits for 2 seconds of silence first.
  - If the model is not loaded, the server waits for 1.2 seconds of silence.
- **The check runs again** if the user starts speaking before the turn is sent.
- **The browser is asked for its final text** before the turn is sent. The server waits up to 300 ms for it, then uses the latest partial text.
- **A turn is never sent empty or twice.** Short answers such as "yes", "no" and "haan" are kept.
- **If the user goes on talking** while the assistant is still thinking (before any audio has played), both parts are joined into one question. The first, unfinished question is removed from the chat history.

## Interruptions

When the user starts speaking during a reply, playback drops to 12% volume at once (browser voices, which can't be turned down, stop instead), and the server decides within 700 ms what to do:

| What the user said | What happens |
|---|---|
| A stop word: "stop", "wait", "listen", "ruko", "bas", "रुको"… | The reply stops |
| Two or more meaningful words | The reply stops and the new question is answered |
| A backchannel: "hmm", "okay", "very good", "thank you", "go on", "haan", "bahut accha"… | The reply goes on at full volume |
| No words within 700 ms (a cough, noise) | The reply goes on at full volume |
| "yes" or "okay" within 4 s of the assistant asking a question | Treated as the answer |
| The assistant's own words picked up by the microphone | Ignored |

When a reply is cut off, the chat history keeps only the part the user actually heard, marked `[interrupted]`, so the agent knows what the user missed. The browser works out what was heard from edge-tts word timings. If it doesn't report within 800 ms, the server estimates it. If nothing was heard, the reply is removed.

Extra words can be added without code changes. Set `VOICE_WORDS_FILE` to a JSON file such as `{"stop_words": {"en": ["hold on"]}, "backchannels": {"hi": ["theek"]}, "answers": {"en": ["sure"]}}`.

## Tone

Tone is worked out in parallel and never delays a reply. Three signals are combined:

| Signal | Weight | What it gives |
|---|---|---|
| SenseVoice | 60% | Emotion scores (happy, sad, angry, fearful…) and sound events such as laughter |
| Voice analysis | 25% | Pitch, loudness and speaking pace, compared with this user's own normal in this session (from the second turn on) |
| Words | 15% | A few clear words, such as "frustrating" or "haha" |

The result is one of neutral, positive, frustrated, upset or anxious, with a confidence and a trend over the last 3 turns. When SenseVoice has nothing to add, or the user isn't speaking English, the confidence is lowered by 30%.

The agent only gets a hint when the tone is clear (confidence ≥ 0.55 and seen in more than one turn, or ≥ 0.75 on its own). The hint says the reading is uncertain, and that it should only change length, pace and warmth. The agent is told never to mention the user's emotions or that their voice was analysed. Speech also slows down slightly when the user sounds upset or speaks slowly, and speeds up a little when they speak fast.

## Protocol

The browser first gets a single-use token from `POST /voice/token` (valid for 60 s, needs the normal login cookie), then opens `/voice/ws` and sends `{"type": "hello", "token": …, "thread_id": …}`.

- **Audio** goes up as binary messages: 4 bytes with the position of the first sample (little-endian), then 16-bit PCM at 16 kHz, mono.
- **Speech** comes down as binary messages: 4 bytes with the header length, a JSON header (reply id, clip number, text, word timings), then the MP3.
- **Everything else** is JSON with a `type` field:

| Direction | Events |
|---|---|
| Browser → server | `vad` (start, confirmed, end, misfire), `stt` (partial and final text), `stt.flushed`, `playback` (started, finished, heard), `interrupt`, `text_turn`, `configure`, `ping`, `client_log` (browser error names only, at most 20 per session) |
| Server → browser | `ready`, `state`, `turn`, `turn.dropped`, `stt.finalize`, `reply.start`, `reply.delta`, `reply.status`, `reply.speak`, `reply.text_done`, `reply.audio_done`, `reply.end`, `overlap.resume`, `cancel`, `error`, `pong` |

## Security and limits

- Login is checked with a token that is used once and expires after 60 s. The token can't be used as a login cookie.
- The `Origin` header must be `FRONTEND_ORIGIN` or one of `VOICE_ALLOWED_ORIGINS`.
- The chat must belong to the user.
- A user can have at most 2 voice sessions open. Opening a third closes the oldest.
- At most 120 messages per second, at most 32 KB per audio message and 8 KB per JSON message.
- A session is closed after 5 s without `hello` or 45 s without any message. The browser sends a ping every 15 s and reconnects after a dropped connection (waiting 0.5, 1, 2, 4, then 8 s).
- When the connection is slow, the browser drops microphone audio rather than letting it pile up.

## Settings

Every field in `config.py` can be set as `VOICE_<NAME>`, for example `VOICE_INCOMPLETE_SILENCE_MS=1500`. The ones you are most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `VOICE_PUBLIC_WS_URL` | empty | Socket address given to the browser. In production, the backend host itself (see below) |
| `VOICE_ALLOWED_ORIGINS` | empty | Extra origins allowed besides `FRONTEND_ORIGIN` |
| `VOICE_MODELS_DIR` | `backend/models` | Where the models are |
| `VOICE_ENABLE_SENSEVOICE` | `true` | Turn off to save about 300 MB of RAM |
| `VOICE_ENABLE_SMART_TURN` | `true` | Turn off to end turns on silence only |
| `VOICE_SMART_TURN_THRESHOLD` | `0.5` | How sure Smart Turn must be that the turn is finished |
| `VOICE_INCOMPLETE_SILENCE_MS` | `2000` | Silence needed when the turn sounds unfinished |
| `VOICE_OVERLAP_DECISION_MS` | `700` | Time to decide about an interruption |
| `VOICE_TTS_RATE_NORMAL` | `+12%` | Speaking speed |

In production the frontend is on Vercel, which can't forward WebSockets. The browser therefore connects to the backend host directly. `deploy/aws/docker-compose.yml` sets `VOICE_PUBLIC_WS_URL` from `SITE_ADDRESS`, and `FRONTEND_ORIGIN` must be the Vercel address.

## Models

Both models run on the CPU with ONNX Runtime. They are loaded once, in the background, when the server starts. If a model is missing, voice mode still works without it.

| Model | Size | RAM | Licence |
|---|---|---|---|
| [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) by Pipecat, CPU version | 8.7 MB | about 50 MB | BSD-2-Clause |
| [SenseVoiceSmall](https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx) by FunAudioLLM (Alibaba Tongyi Lab), quantised ONNX | 241 MB | about 300 MB | [FunASR Model Open Source License Agreement v1.1](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) |

The Docker image downloads both while it is built and checks each file's SHA-256. To get them locally, run this from `backend/`:

```powershell
python -m voice.download_models
```

SenseVoiceSmall is used under the FunASR Model Open Source License Agreement, which asks for this credit: the model is **SenseVoiceSmall**, developed by FunAudioLLM / Alibaba Tongyi Lab ([github.com/FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)). It is used unchanged. Only its input preparation is reimplemented here, following the official `funasr-onnx` code.

## Measured speed

These numbers come from a local run on a Windows laptop. The real backend, the real models, the Groq agent and edge-tts were used, with Chrome driven by a scripted microphone. They are not yet measured on the EC2 server, whose CPU is slower.

| Step | Time |
|---|---|
| Smart Turn, one check | 80–90 ms |
| VAD end → turn sent to the agent (includes Smart Turn and the final-text wait) | 200–215 ms |
| Agent's first sentence ready | about 0.8 s |
| edge-tts, first clip | 0.9–1.2 s |
| **VAD end → first audio playing** | **1.8–2.2 s** |
| Interruption: VAD detects speech → playback paused | same audio frame (0 ms) |

The VAD reports the end 250 ms after the user stops. So from the end of speech to the first audio is about 2.0–2.5 s. The goal of under 1 second is not met. Most of the time goes to edge-tts and the language model, and both are outside this layer. A faster or local speech engine can be plugged in through `TTSProvider`.

Each turn writes its timings to the log, for example:

```
[voice] timing {"smart_turn_ms": 78, "smart_turn_p": 0.97, "commit": 203, "first_token": 1781, "first_audio": 2844, "playback_start": 2891}
```

## Tests

```powershell
cd backend
python -m pytest -q tests/test_voice_session.py tests/test_voice_parts.py tests/test_voice_ws.py tests/test_voice_history.py
```

There are 85 voice tests. They use a fake clock and fake models, so they run in seconds and give the same result every time. They cover:

- when turns end and when they are joined;
- interruptions, backchannels and answers after a question;
- late audio from cancelled replies;
- saving the heard part of a cut-off reply;
- tone;
- the socket's login, origin, size and rate checks.

## Manual check before a release

1. Ask a question and stop: the answer starts in about 2 s.
2. Say "I want to know…", pause for one second, then finish the sentence: it is answered as one question.
3. Say "stop" while it speaks: it stops, and the chat shows only the part you heard.
4. Say "hmm" while it speaks: it pauses briefly and goes on.
5. Ask a new question while it speaks: it stops and answers the new one.
6. Let it ask you something, and answer "yes".
7. Type a message while voice mode is on.
8. Switch to another chat and back while it speaks.
9. Turn the Wi-Fi off for a few seconds: voice mode reconnects.
10. On a phone, voice mode works turn by turn: it listens, answers, then listens again.

## Known limits

- **Speech recognition** is the browser's Web Speech API. In Chrome, it sends the audio to Google. Browsers without it, such as Firefox, don't offer voice mode.
- **Chrome's recognizer is restarted after each turn** so that it reports its last words. A word said in that fraction of a second can be lost. If the recognizer can't get the microphone (`audio-capture`), it is retried up to 5 times, switching between the shared microphone track and Chrome's own. Server-side speech recognition would remove both problems.
- **Phones and the Android app** don't use this layer yet. They keep the turn-based voice mode.
- **SenseVoice** understands English, Chinese, Cantonese, Japanese and Korean, but not Hindi. For Hindi, tone comes mostly from voice analysis and words, with lower confidence.
- **edge-tts** is a free Microsoft online service, not a self-hosted model, and adds about 1 s.
- **Tone** is a guess. It is used only to adjust how the agent answers. It is never shown to the user or saved in the chat; it appears only in the server log.
- **Server memory:** the models need about 360 MB of extra RAM. On a 2 GB server, set `VOICE_ENABLE_SENSEVOICE=false` if memory runs short.
