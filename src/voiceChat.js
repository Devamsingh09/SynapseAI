/**
 * Voice layer for Synapse AI.
 * Preferred: server-driven voice mode (voiceServer.js, /voice/ws) — the server
 *      decides when a turn ends (Smart Turn), handles interruptions and tone,
 *      and streams the spoken reply.
 * Fallback: browser-only — same chat pipeline as text (POST /chat/stream).
 * VAD: Silero, in the browser (vad.js) — decides when you start and stop
 *      talking, including while the assistant is speaking
 * STT: transcriber.js — Web Speech API for now
 * TTS: Web Speech Synthesis API (browser) or server voices (speechAudio.js);
 *      speechText.js splits answers into pieces to speak
 */

import { fetchSpeech, playSpeech, suspendAudio } from "./speechAudio";
import { splitForSpeech, stripMarkdownForSpeech } from "./speechText";
import { createVad, isVadSupported, microphoneErrorMessage, vadOptions } from "./vad";
import { createWebSpeechTranscriber } from "./transcriber";
import { startServerVoice, VoiceUnavailable } from "./voiceServer";

const LISTEN_RESUME_DELAY_MS = 1200;

let preferredVoice = null;
let activeVoiceId = "browser"; // "browser" = Web Speech API; anything else = edge-tts voice id
let currentAudio = null;       // server-voice clip being played (see playSpeech)

// Server voices (POST /voice/tts → edge-tts) can fail when Microsoft's
// service rejects the server (e.g. an outdated edge-tts gets HTTP 403).
// Then we speak with the browser instead of going silent, and skip the
// server for a while so every sentence doesn't wait for another failure.
const SERVER_TTS_RETRY_MS = 60_000;
let serverTtsRetryAt = 0;
let fallbackNotified = false;

export function setActiveVoice(voiceId) {
  activeVoiceId = voiceId || "browser";
  serverTtsRetryAt = 0;        // a newly picked voice gets a fresh try
  fallbackNotified = false;
}

// Closest browser voice to an edge-tts id like "hi-IN-SwaraNeural": the same
// voice if the browser has it (Edge lists "Microsoft Swara Online (Natural)"),
// else any voice for that language, else any voice for the language family.
function browserVoiceFor(voiceId) {
  const m = /^([a-z]{2,3}-[A-Z]{2})-(\w+?)Neural$/.exec(voiceId || "");
  if (!m || !window.speechSynthesis) return null;
  const [, lang, name] = m;
  const voices = window.speechSynthesis.getVoices();
  const langOf = (v) => (v.lang || "").replace("_", "-");
  return (
    voices.find((v) => langOf(v) === lang && v.name.includes(name)) ||
    voices.find((v) => langOf(v) === lang) ||
    voices.find((v) => langOf(v).startsWith(lang.slice(0, 2))) ||
    null
  );
}

export function getActiveVoice() {
  return activeVoiceId;
}

function serverVoiceAvailable() {
  return activeVoiceId !== "browser" && Date.now() >= serverTtsRetryAt;
}

function loadSpeech(text, signal) {
  return fetchSpeech(stripMarkdownForSpeech(text), activeVoiceId, signal);
}

// Plays one piece fetched by loadSpeech. `signal` stops it at any point and
// resolves the promise; `ready` can delay it (used while the user is talking).
async function speakServer(text, clip, { signal, ready } = {}) {
  let buffer;
  try {
    buffer = await clip;
  } catch (e) {
    if (signal?.aborted) return;
    throw e;
  }
  await ready?.();
  if (signal?.aborted) return;

  const audio = playSpeech(buffer);
  const onAbort = () => audio.stop();
  signal?.addEventListener("abort", onAbort);
  currentAudio = audio;
  rememberSpoken(stripMarkdownForSpeech(text));
  await audio.done;
  signal?.removeEventListener("abort", onAbort);
  if (currentAudio === audio) currentAudio = null;
  lastAudibleAt = Date.now();
}

// ── What the assistant said most recently ──────────────────────────────────
// The microphone can pick up the assistant's own voice from the speakers.
// Comparing what was heard with what was just spoken stops the assistant from
// interrupting or answering itself.
const ECHO_WINDOW_MS = 1000;
const ECHO_MATCH = 0.75;
// One word is usually too little to tell speech from a misheard echo. These
// are the single words people use to cut someone off.
const INTERRUPT_WORDS = new Set(["stop", "wait", "no", "hey", "okay", "ok", "hold", "enough", "cancel", "pause", "quiet"]);

let lastAudibleAt = 0;
let spokenRecently = [];

function rememberSpoken(text) {
  spokenRecently = [...spokenRecently.slice(-2), text];
}

function wordsOf(text) {
  return text.toLowerCase().replace(/['’]/g, "").match(/[\p{L}\p{M}\p{N}]+/gu) || [];
}

// True when most of the heard words appear, in the same order, in `spoken`.
export function isEcho(heard, spoken = spokenRecently.join(" ")) {
  const a = wordsOf(heard);
  const b = wordsOf(spoken);
  if (!a.length || !b.length) return false;
  let previous = new Array(b.length + 1).fill(0);
  for (const word of a) {
    const row = [0];
    for (let j = 0; j < b.length; j++) {
      row.push(word === b[j] ? previous[j] + 1 : Math.max(previous[j + 1], row[j]));
    }
    previous = row;
  }
  return previous[b.length] / a.length >= ECHO_MATCH;
}

// Drops a leading stretch of the assistant's own words, for when its voice and
// the user's ended up in one utterance. Short overlaps are left alone: people
// do repeat a few words of what they just heard.
const MIN_ECHO_PREFIX = 4;

export function withoutEcho(heard, spoken = spokenRecently.join(" ")) {
  if (isEcho(heard, spoken)) return "";
  const said = ` ${wordsOf(spoken).join(" ")} `;
  const tokens = heard.trim().split(/\s+/);
  let n = 0;
  while (n < tokens.length && said.includes(` ${wordsOf(tokens.slice(0, n + 1).join(" ")).join(" ")} `)) n += 1;
  return n >= MIN_ECHO_PREFIX ? tokens.slice(n).join(" ") : heard;
}

export function isInterruption(heard, spoken) {
  const words = wordsOf(withoutEcho(heard, spoken));
  if (!words.length) return false;
  return words.length > 1 || INTERRUPT_WORDS.has(words[0]);
}

// "Okay", "very good", "go on"…: the user is listening, not interrupting. A
// short version of backend/voice/words.py, for when the voice server is away.
const BACKCHANNEL = new Set((
  "hmm hm mm mhm okay ok right yeah yes yep sure cool nice great good perfect awesome amazing excellent wonderful " +
  "interesting exactly correct true absolutely fine alright wow oh ah thanks thank you very so much that thats its is " +
  "i see understand understood got it makes sense go on ahead continue carry keep going job well done of course really " +
  "haan ji accha acha achha theek thik hai sahi badhiya bahut shukriya dhanyavaad samajh gaya gayi aage bolo"
).split(" "));
const NOT_ALONE = new Set("that thats its is i it of on you so very much".split(" "));

export function isBackchannel(text) {
  const words = wordsOf(text);
  return words.length > 0 && words.every(w => BACKCHANNEL.has(w)) && !words.every(w => NOT_ALONE.has(w));
}

function askedQuestion() {
  return /\?["'”’)\s]*$/.test(spokenRecently[spokenRecently.length - 1] || "");
}

function loadPreferredVoice() {
  if (!window.speechSynthesis) return;
  const voices = window.speechSynthesis.getVoices();
  preferredVoice =
    voices.find((v) => /google uk english female|google us english/i.test(v.name)) ||
    voices.find((v) => /microsoft (zira|aria|jenny|natural)/i.test(v.name)) ||
    voices.find((v) => v.lang === "en-IN") ||
    voices.find((v) => v.lang === "en-US") ||
    voices.find((v) => v.lang.startsWith("en")) ||
    null;
}

if (typeof window !== "undefined" && window.speechSynthesis) {
  loadPreferredVoice();
  window.speechSynthesis.onvoiceschanged = loadPreferredVoice;
}

export function isVoiceSupported() {
  return (
    !!(window.SpeechRecognition || window.webkitSpeechRecognition) &&
    !!window.speechSynthesis
  );
}

function isSynthSpeaking() {
  return !!window.speechSynthesis?.speaking || !!window.speechSynthesis?.pending || !!currentAudio;
}

// Sound is coming out of the speakers (a paused answer is not audible).
function isAudible() {
  return !!window.speechSynthesis?.speaking || (!!currentAudio && !currentAudio.paused);
}

function speakBrowser(text, voiceOverride = null, { signal, onBoundary } = {}) {
  return new Promise((resolve, reject) => {
    if (!window.speechSynthesis) {
      reject(new Error("Speech synthesis not supported in this browser."));
      return;
    }
    const clean = stripMarkdownForSpeech(text);
    if (!clean || signal?.aborted) {
      resolve();
      return;
    }
    loadPreferredVoice();
    const voice = voiceOverride || preferredVoice;
    const u = new SpeechSynthesisUtterance(clean);
    u.rate = 1.12;
    u.pitch = 1;
    u.lang = voice?.lang || "en-US";
    if (voice) u.voice = voice;
    const finish = (error) => {
      signal?.removeEventListener("abort", onAbort);
      lastAudibleAt = Date.now();
      if (error) reject(error); else resolve();
    };
    const onAbort = () => { window.speechSynthesis.cancel(); finish(); };
    signal?.addEventListener("abort", onAbort);
    u.onend = () => finish();
    u.onboundary = (e) => onBoundary?.(e.charIndex + (e.charLength || 0));
    // Stopping speech on purpose is reported as an error too; it isn't one.
    u.onerror = (e) => finish(
      e.error === "canceled" || e.error === "interrupted" ? null : new Error("Speech playback failed")
    );
    rememberSpoken(clean);
    window.speechSynthesis.speak(u);
  });
}

// ── "Read aloud" for a single answer (message action) ──────────────────────
// Speaks with the voice picked in voice settings (server voice, falling back
// to the browser like voice mode does).
let readAloudController = null;

export function stopReadAloud() {
  readAloudController?.abort();
  readAloudController = null;
}

export async function readAloud(text, { onDone, onNotice } = {}) {
  stopReadAloud();
  const controller = new AbortController();
  readAloudController = controller;
  const { signal } = controller;
  try {
    const chunks = splitForSpeech(text);
    const load = (i) => {
      if (i >= chunks.length || !serverVoiceAvailable()) return null;
      const clip = loadSpeech(chunks[i], signal);
      clip.catch(() => {});      // handled when it's this piece's turn
      return clip;
    };
    let next = load(0);
    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      if (signal.aborted) return;
      const serverVoice = activeVoiceId !== "browser";
      const clip = next || load(i);
      next = load(i + 1);        // fetched while this one plays, so there's no gap
      if (clip) {
        try {
          await speakServer(chunk, clip, { signal });
          continue;
        } catch (e) {
          if (signal.aborted) return;
          serverTtsRetryAt = Date.now() + SERVER_TTS_RETRY_MS;
          if (!fallbackNotified) {
            fallbackNotified = true;
            onNotice?.("The selected voice isn't available right now, so the browser voice is being used instead.");
          }
        }
      }
      try {
        await speakBrowser(chunk, serverVoice ? browserVoiceFor(activeVoiceId) : null, { signal });
      } catch {
        if (signal.aborted) return;
      }
    }
  } finally {
    if (readAloudController === controller) {
      readAloudController = null;
      if (!currentAudio) suspendAudio();
      onDone?.();
    }
  }
}

// ── Voice session ───────────────────────────────────────────────────────────
// Pieces of the answer fetched ahead, so one can follow the other directly.
const FETCH_AHEAD = 4;
// Browser voices pause between requests; speaking waiting pieces together
// avoids that. Kept short because an interrupted request is repeated.
const BROWSER_REQUEST_MAX = 220;
// Without any recognised words for this long, it wasn't someone talking to us.
const HOLD_LIMIT_MS = 5000;
// "Wait, stop." is usually followed by what the user really wants. After so few
// words, give them a moment to continue before sending.
const SHORT_UTTERANCE_WORDS = 3;
const CONTINUE_WAIT_MS = 600;

/**
 * Runs the voice conversation. Three ways of taking turns:
 *
 * "server" The server decides (voiceServer.js); onServerEvent receives the
 *          turns and replies to show. Used whenever the server offers it.
 * "vad"    The microphone stays open. Talking over the assistant pauses it at
 *          once; when words are recognised the answer is dropped and the new
 *          message sent, otherwise (cough, noise) it continues where it was.
 * "turns"  Listen, answer, listen again. Used where the VAD can't run (phones,
 *          old browsers) or fails to load.
 *
 * onPhaseChange(phase): off · starting · listening · hearing · transcribing ·
 *                       thinking · speaking · standby
 */
export function createVoiceSession({
  onTranscript,
  onPhaseChange,
  onLevel,
  onError,
  getThreadId,
  onServerEvent,
}) {
  let voiceMode = false;
  let engine = null;             // "server" | "vad" | "turns", null while starting
  let server = null;             // "server" engine
  let serverPhase = "starting";
  let phase = "off";
  let refreshQueued = false;
  let session = 0;               // changes whenever voice mode is entered or left

  // Answer playback
  let speechQueue = [];          // [{ text, clip }], clip: promise of the server voice's audio
  let playback = null;           // AbortController of the speech being played
  let held = false;              // paused because the user is talking
  let heldWaiters = [];
  let browserSpeech = null;      // AbortController of the browser-voice sentence
  let replayChunk = false;
  let holdTimer = null;

  // Conversation turn
  let abortController = null;
  let awaitingAssistant = false;

  // "vad" engine
  let vad = null;
  let transcriber = null;
  let sensitivity = "normal";
  let segment = null;            // speech currently being heard: { echoRisk, confirmed }
  let transcribing = 0;
  let carriedText = "";          // first part of a sentence that had a pause in it
  let continueTimer = null;      // set while waiting to see if the user continues

  // "turns" engine
  let recognition = null;
  let listening = false;
  let resumeTimer = null;

  // ── Phase ────────────────────────────────────────────────────────────────

  function currentPhase() {
    if (!voiceMode) return "off";
    if (engine === "server") return serverPhase;
    if (!engine) return "starting";
    const speaking = !!playback && !held;
    if (engine === "vad") {
      if (segment && !speaking) return "hearing";
      if ((transcribing || continueTimer) && !speaking) return "transcribing";
    } else if (listening) return "listening";
    if (speaking) return "speaking";
    if (awaitingAssistant) return "thinking";
    return engine === "vad" ? "listening" : "standby";
  }

  // Batched, so a burst of changes within one task counts as one.
  function refresh() {
    if (refreshQueued) return;
    refreshQueued = true;
    queueMicrotask(() => {
      refreshQueued = false;
      const next = currentPhase();
      if (engine === "vad" && !segment) {
        vad.setOptions(vadOptions(sensitivity, next === "speaking"));
        // Listen ahead while idle so the first word isn't missed; otherwise
        // start when the VAD hears something.
        if (next === "listening" || continueTimer) transcriber.listen();
        else transcriber.cancel();
      }
      if (next === phase) return;
      phase = next;
      onPhaseChange?.(next);
    });
  }

  // ── Playback ─────────────────────────────────────────────────────────────

  function whenReleased() {
    return held ? new Promise((resolve) => heldWaiters.push(resolve)) : Promise.resolve();
  }

  function hold() {
    if (held) return;
    held = true;
    if (currentAudio) currentAudio.pause();
    else if (browserSpeech) {
      // Browser voices can't be paused reliably: stop, then repeat the sentence.
      replayChunk = true;
      browserSpeech.abort();
    }
    clearTimeout(holdTimer);
    holdTimer = setTimeout(() => {
      if (held && !transcriber?.text() && !carriedText) release();
    }, HOLD_LIMIT_MS);
    refresh();
  }

  function release() {
    clearTimeout(holdTimer);
    if (held) {
      held = false;
      currentAudio?.play();
      heldWaiters.forEach((resolve) => resolve());
      heldWaiters = [];
    }
    refresh();
  }

  async function playQueue() {
    if (playback) return;
    const controller = new AbortController();
    const { signal } = controller;
    playback = controller;
    refresh();

    while (speechQueue.length > 0) {
      await whenReleased();
      if (signal.aborted) return;
      replayChunk = false;
      const spoken = await playNext(signal);
      if (signal.aborted) return;
      if (!replayChunk) speechQueue.splice(0, spoken);
    }

    playback = null;
    if (engine === "turns") scheduleResumeListening();
    refresh();
  }

  function fetchAhead() {
    if (!playback || !serverVoiceAvailable()) return;
    for (const item of speechQueue.slice(0, FETCH_AHEAD)) {
      if (item.clip) continue;
      item.clip = loadSpeech(item.text, playback.signal);
      item.clip.catch(() => {});   // handled when it's this piece's turn
    }
  }

  // Speaks the front of the queue; returns how many pieces that was.
  async function playNext(signal) {
    const serverVoice = activeVoiceId !== "browser";
    fetchAhead();
    const { text: first, clip } = speechQueue[0];
    if (clip && serverVoiceAvailable()) {
      try {
        await speakServer(first, clip, { signal, ready: whenReleased });
        return 1;
      } catch (e) {
        if (signal.aborted) return 0;
        console.warn("Server TTS failed — using the browser voice instead:", e);
        serverTtsRetryAt = Date.now() + SERVER_TTS_RETRY_MS;
        if (!fallbackNotified) {
          fallbackNotified = true;
          onError?.("The selected voice isn't available right now, so the browser voice is being used instead.");
        }
        await whenReleased();
        if (signal.aborted) return 0;
      }
    }

    let text = first;
    let count = 1;
    while (count < speechQueue.length && text.length + speechQueue[count].text.length < BROWSER_REQUEST_MAX) {
      text += ` ${speechQueue[count].text}`;
      count += 1;
    }
    const controller = new AbortController();
    const onAbort = () => controller.abort();
    signal.addEventListener("abort", onAbort);
    browserSpeech = controller;
    try {
      await speakBrowser(text, serverVoice ? browserVoiceFor(activeVoiceId) : null, { signal: controller.signal });
    } catch (e) {
      console.warn("TTS:", e);
      onError?.(e.message || "Speech failed");
    } finally {
      signal.removeEventListener("abort", onAbort);
      if (browserSpeech === controller) browserSpeech = null;
    }
    return count;
  }

  function enqueueSpeech(text) {
    if (!text?.trim() || !voiceMode) return;
    speechQueue.push({ text, clip: null });
    playQueue();
    fetchAhead();
  }

  // Stops the current answer: its speech and, through the signal given out by
  // newAbortSignal, its generation.
  function interrupt() {
    if (engine === "server") { server?.interrupt(); return; }
    stopWaitingToContinue();
    carriedText = "";
    speechQueue = [];
    playback?.abort();
    playback = null;
    awaitingAssistant = false;
    clearTimeout(resumeTimer);
    release();
    const controller = abortController;
    abortController = null;
    controller?.abort();
  }

  // The user pressed Interrupt: be quiet and listen.
  function interruptAndListen() {
    interrupt();
    if (engine === "turns") scheduleResumeListening();
  }

  function newAbortSignal() {
    interrupt();
    awaitingAssistant = true;
    abortController = new AbortController();
    refresh();
    return abortController.signal;
  }

  function notifyAssistantTurnComplete(signal) {
    if (!abortController || abortController.signal !== signal) return;   // an interrupted turn
    awaitingAssistant = false;
    if (engine === "turns") scheduleResumeListening();
    refresh();
  }

  function submit(text) {
    interrupt();
    awaitingAssistant = true;
    refresh();
    onTranscript?.(text);
  }

  // ── "vad" engine ─────────────────────────────────────────────────────────

  function stopWaitingToContinue() {
    clearTimeout(continueTimer);
    continueTimer = null;
  }

  function handleSpeechStart() {
    stopWaitingToContinue();
    const audible = isAudible();
    segment = {
      echoRisk: audible || Date.now() - lastAudibleAt < ECHO_WINDOW_MS,
      confirmed: false,
    };
    transcriber.listen();
    if (!audible && (awaitingAssistant || playback)) hold();   // don't start talking over the user
    refresh();
  }

  function handleSpeechConfirmed() {
    if (!segment) return;
    segment.confirmed = true;
    // Echo cancellation covers audio played by the page. Browser voices are
    // played by the system, so those also need words that aren't their own.
    if (!window.speechSynthesis?.speaking || isInterruption(transcriber.text())) hold();
  }

  function handleInterim(text) {
    if (segment?.confirmed && !held && isAudible() && isInterruption(text)) hold();
  }

  function handleFalseAlarm() {
    segment = null;
    transcriber.cancel();
    settle("");
  }

  async function handleSpeechEnd(audio) {
    const { echoRisk } = segment || {};
    const mySession = session;
    segment = null;
    transcribing += 1;
    refresh();
    let text = "";
    try {
      text = await transcriber.finish(audio);
    } catch (e) {
      console.warn("STT:", e);
      if (mySession === session) onError?.("Your speech couldn't be transcribed. Please try again.");
    }
    if (mySession !== session) return;
    transcribing -= 1;
    settle(echoRisk ? withoutEcho(text) : text);
  }

  // An utterance is over: send it, or carry on as if nothing happened.
  function settle(text) {
    carriedText = `${carriedText} ${text}`.trim();
    if (segment || transcribing) {   // already talking again: one message, not two
      refresh();
      return;
    }
    if (playback && isBackchannel(carriedText) && !askedQuestion()) carriedText = "";   // just listening
    if (!carriedText) release();
    else if (wordsOf(carriedText).length > SHORT_UTTERANCE_WORDS) submit(carriedText);
    else {
      stopWaitingToContinue();
      continueTimer = setTimeout(() => submit(carriedText), CONTINUE_WAIT_MS);
      refresh();
    }
  }

  // ── "server" engine ──────────────────────────────────────────────────────

  async function startServerEngine(mySession) {
    const guarded = (fn) => (...args) => { if (mySession === session) fn(...args); };
    const created = await startServerVoice({
      threadId: getThreadId?.(),
      voice: activeVoiceId,
      sensitivity,
      speakBrowser: (text, options) =>
        speakBrowser(text, activeVoiceId !== "browser" ? browserVoiceFor(activeVoiceId) : null, options),
      onPhase: guarded((value) => { serverPhase = value; refresh(); }),
      onLevel: guarded((value) => onLevel?.(value)),
      onError: guarded((message) => onError?.(message)),
      onEvent: guarded((type, data) => onServerEvent?.(type, data)),
      onClosed: guarded((message) => {
        server = null;
        exitVoiceMode();
        if (message) onError?.(message);
      }),
    });
    if (mySession !== session) {     // voice mode was closed while connecting
      created.close();
      return;
    }
    server = created;
    engine = "server";
    refresh();
  }

  async function startVadEngine(mySession) {
    const guarded = (fn) => (...args) => { if (mySession === session) fn(...args); };
    const created = await createVad({
      options: vadOptions(sensitivity, false),
      onStart: guarded(handleSpeechStart),
      onConfirmed: guarded(handleSpeechConfirmed),
      onFalseAlarm: guarded(handleFalseAlarm),
      onEnd: guarded(handleSpeechEnd),
      onLevel: guarded((level) => onLevel?.(level)),
    });
    if (mySession !== session) {     // voice mode was closed while loading
      created.destroy();
      return;
    }
    vad = created;
    created.track.onended = guarded(() => {   // not fired when we close it ourselves
      exitVoiceMode();
      onError?.("The microphone was disconnected.");
    });
    transcriber = createWebSpeechTranscriber({
      track: created.track,
      onInterim: guarded(handleInterim),
      onError: guarded((message) => onError?.(message)),
    });
    engine = "vad";
    refresh();
  }

  // ── "turns" engine ───────────────────────────────────────────────────────

  function scheduleResumeListening() {
    clearTimeout(resumeTimer);
    if (!voiceMode || engine !== "turns") return;
    const busy = awaitingAssistant || playback || isSynthSpeaking();
    resumeTimer = busy
      ? setTimeout(scheduleResumeListening, 100)
      : setTimeout(startListening, LISTEN_RESUME_DELAY_MS);
  }

  function startListening() {
    if (!voiceMode || listening || awaitingAssistant) return;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const r = new SR();
    r.continuous = false;
    r.interimResults = true;
    r.lang = "en-US";
    r.maxAlternatives = 1;
    recognition = r;
    let finalText = "";
    let fatal = false;

    r.onstart = () => {
      listening = true;
      refresh();
    };

    r.onresult = (e) => {
      for (let i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) finalText += e.results[i][0].transcript;
      }
    };

    r.onerror = (e) => {
      if (e.error === "aborted" || e.error === "no-speech") return;   // "end" follows
      fatal = true;
      onError?.(e.error || "Microphone error");
    };

    r.onend = () => {
      if (recognition !== r) return;   // stopped by stopListening
      recognition = null;
      listening = false;
      refresh();
      const text = finalText.trim();
      if (!voiceMode) return;
      if (text) submit(text);
      else if (!fatal) scheduleResumeListening();
    };

    try {
      r.start();
    } catch (e) {
      onError?.(e.message);
    }
  }

  function stopListening() {
    const r = recognition;
    recognition = null;
    listening = false;
    try { r?.stop(); } catch { /* already ended */ }
  }

  // ── Voice mode ───────────────────────────────────────────────────────────

  async function enterVoiceMode() {
    if (voiceMode) return;
    voiceMode = true;
    session += 1;
    const mySession = session;
    refresh();

    if (isVadSupported()) {
      try {
        await startServerEngine(mySession);
        return;
      } catch (e) {
        if (mySession !== session) return;
        const micMessage = await microphoneErrorMessage(e);
        if (mySession !== session) return;
        if (micMessage) {
          exitVoiceMode();
          onError?.(micMessage);
          return;
        }
        if (!(e instanceof VoiceUnavailable)) console.warn("Server voice failed:", e);
        else console.info("Server voice unavailable — using browser-only voice mode:", e.message);
      }
      try {
        await startVadEngine(mySession);
        return;
      } catch (e) {
        if (mySession !== session) return;
        const micMessage = await microphoneErrorMessage(e);
        if (mySession !== session) return;
        if (micMessage) {
          exitVoiceMode();
          onError?.(micMessage);
          return;
        }
        console.warn("VAD unavailable — using turn-based voice mode:", e);
        onError?.("Voice interruption couldn't be loaded, so replies will play to the end before listening again.");
      }
    }
    engine = "turns";
    startListening();
    refresh();
  }

  function exitVoiceMode() {
    voiceMode = false;
    session += 1;
    const serverEngine = server;
    server = null;
    serverPhase = "starting";
    if (engine === "server") engine = null;
    serverEngine?.close();
    interrupt();
    stopListening();
    transcriber?.cancel();
    transcriber = null;
    vad?.destroy();
    vad = null;
    engine = null;
    segment = null;
    transcribing = 0;
    carriedText = "";
    suspendAudio();
    onLevel?.(0);
    refresh();
  }

  function setSensitivity(value) {
    sensitivity = value;
    server?.setSensitivity(value);
    refresh();
  }

  return {
    enterVoiceMode,
    exitVoiceMode,
    isVoiceMode: () => voiceMode,
    // "server" engine: the server answers, so typed messages go there too.
    isServerDriven: () => engine === "server" && !!server,
    sendText: (text) => server?.sendText(text),
    setThread: (threadId) => server?.setThread(threadId),
    setVoice: (voiceId) => server?.setVoice(voiceId),
    interrupt,
    interruptAndListen,
    newAbortSignal,
    enqueueSpeech,
    notifyAssistantTurnComplete,
    setSensitivity,
  };
}
