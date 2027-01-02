/**
 * Server-driven voice mode, over a WebSocket to /voice/ws.
 *
 * The browser keeps what has to be local: the microphone, the VAD (so it can
 * react the instant the user speaks), speech recognition (Web Speech API) and
 * playback. The server owns the conversation: when a turn is over (Smart
 * Turn), whether talking over the reply interrupts it, the tone of voice, and
 * the reply itself, sent as audio sentence by sentence.
 *
 * Browser → server  binary: 4-byte little-endian start sample + PCM16 mono 16 kHz
 *                   JSON: hello, vad, stt, playback, text_turn, configure, interrupt, ping
 * Server → browser  binary: 4-byte header length + JSON header + MP3
 *                   JSON: ready, state, turn, reply.*, overlap.resume, cancel,
 *                         stt.finalize, error, pong
 */

import { API_BASE } from "./apiConfig";
import { decodeSpeech, originalMs, playSpeech } from "./speechAudio";
import { createStreamingTranscriber } from "./transcriber";
import { createVad, vadOptions } from "./vad";

const CONNECT_TIMEOUT_MS = 8000;
const PING_EVERY_MS = 15000;
const PONG_TIMEOUT_MS = 10000;
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
// The server decides within 0.7 s whether talking over the reply interrupts
// it. If its answer never comes, carry on after this long.
const HOLD_SAFETY_MS = 2500;
// A slow connection drops microphone audio rather than queueing it up.
const MAX_BUFFERED_BYTES = 256 * 1024;
const FRAME_SAMPLES = 512;

const CLOSE_MESSAGES = {
  4404: "This conversation can't be used in voice mode.",
  4409: "Voice mode was opened in another tab.",
  1008: "The voice server refused the connection.",
};

/** The server doesn't offer voice mode (or can't be reached right now). */
export class VoiceUnavailable extends Error {
  constructor(message, code) {
    super(message);
    this.name = "VoiceUnavailable";
    this.code = code;
  }
}

async function fetchToken() {
  let res;
  try {
    res = await fetch(`${API_BASE}/voice/token`, { method: "POST", credentials: "include" });
  } catch (e) {
    throw new VoiceUnavailable(`voice token: ${e.message}`);
  }
  if (!res.ok) throw new VoiceUnavailable(`voice token: HTTP ${res.status}`, res.status);
  return res.json();
}

function socketUrl(wsUrl) {
  if (wsUrl) return wsUrl;
  if (API_BASE) return `${API_BASE.replace(/^http/, "ws")}/voice/ws`;
  return `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/voice/ws`;
}

function toPcm16(frame) {
  const out = new Int16Array(frame.length);
  for (let i = 0; i < frame.length; i++) {
    const s = Math.max(-1, Math.min(1, frame[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function audioMessage(startSample, pcm) {
  const data = new ArrayBuffer(4 + pcm.byteLength);
  new DataView(data).setUint32(0, startSample >>> 0, true);
  new Int16Array(data, 4).set(pcm);
  return data;
}

function parseAudio(data) {
  const length = new DataView(data).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, length)));
  return { header, audio: data.slice(4 + length) };
}

/**
 * Starts server-driven voice mode. Resolves once connected and listening.
 * Rejects with VoiceUnavailable when the server doesn't offer it (use the
 * browser-only voice mode instead), or with the microphone's error.
 *
 * speakBrowser(text, { signal, onBoundary })  speaks with a browser voice
 * onPhase(phase)   starting · listening · hearing · thinking · speaking
 * onEvent(type, data)  turn, reply.start, reply.delta, reply.status, reply.end
 * onClosed(message)    voice mode can't go on (message may be null)
 */
export async function startServerVoice({
  threadId, voice, sensitivity, speakBrowser, onPhase, onLevel, onError, onEvent, onClosed,
}) {
  let ws = null;
  let connected = false;
  let closed = false;
  let reconnects = 0;
  let reconnectTimer = null;
  let pingTimer = null;
  let pongTimer = null;
  let timing = {};               // VAD timing chosen by the server
  let samples = 0;               // microphone samples sent on this connection
  let serverState = "listening";
  let userSpeaking = false;
  let level = sensitivity;
  let thread = threadId;
  let currentVoice = voice;
  let phase = null;
  let vadSpeakingMode = null;
  let micReady = false;          // "listening" only once the microphone is really on

  let reply = null;              // { id, clips: Map(seq → clip), next, current, heard: [], lastSeq }
  const cancelled = new Set();
  let held = false;              // the user is talking: quiet (or waiting to start)
  let ducking = false;           // held while a clip was playing: it goes on, quietly
  let holdTimer = null;
  let releaseWaiters = [];

  let vad = null;
  let transcriber = null;

  // ── sending ──────────────────────────────────────────────────────────────

  function send(message) {
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(message));
  }

  // Error names only (no audio, no text), so failures on real devices show
  // up in the server log.
  function report(details) {
    send({ type: "client_log", ...details, browser: navigator.userAgent.slice(0, 160) });
  }

  // ── phase ────────────────────────────────────────────────────────────────

  function refresh() {
    let next;
    if (!connected || !micReady) next = "starting";
    else if (userSpeaking || serverState === "overlap" || held) next = "hearing";
    else if (serverState === "speaking") next = "speaking";
    else if (serverState === "thinking" || reply) next = "thinking";
    else next = "listening";
    const speakingMode = next === "speaking";
    if (vad && speakingMode !== vadSpeakingMode) {
      vadSpeakingMode = speakingMode;
      vad.setOptions({ ...vadOptions(level, speakingMode), ...timing });
    }
    if (next !== phase) {
      phase = next;
      onPhase?.(next);
    }
  }

  // ── connection ───────────────────────────────────────────────────────────

  async function connect() {
    const { token, ws_url: wsUrl } = await fetchToken();
    const socket = new WebSocket(socketUrl(wsUrl));
    socket.binaryType = "arraybuffer";
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        socket.close();
        reject(new VoiceUnavailable("the voice server didn't answer"));
      }, CONNECT_TIMEOUT_MS);
      socket.onopen = () => socket.send(JSON.stringify({ type: "hello", token, thread_id: thread, voice: currentVoice }));
      socket.onmessage = (e) => {
        if (typeof e.data !== "string") return;
        const msg = JSON.parse(e.data);
        if (msg.type !== "ready") return;
        clearTimeout(timer);
        const v = msg.vad || {};
        timing = { redemptionMs: v.redemptionMs, minSpeechMs: v.minSpeechMs, preSpeechPadMs: v.preSpeechPadMs };
        resolve();
      };
      socket.onerror = () => {};       // onclose follows with the reason
      socket.onclose = (e) => {
        clearTimeout(timer);
        reject(new VoiceUnavailable(CLOSE_MESSAGES[e.code] || `connection closed (${e.code})`, e.code));
      };
    });
    if (closed) { socket.close(1000); return; }
    ws = socket;
    samples = 0;
    connected = true;
    reconnects = 0;
    serverState = "listening";
    socket.onmessage = onMessage;
    socket.onclose = onSocketClosed;
    clearInterval(pingTimer);
    pingTimer = setInterval(ping, PING_EVERY_MS);
    vadSpeakingMode = null;
    refresh();
  }

  function ping() {
    send({ type: "ping", id: Date.now() });
    clearTimeout(pongTimer);
    pongTimer = setTimeout(() => ws?.close(4000, "no pong"), PONG_TIMEOUT_MS);
  }

  function onSocketClosed(e) {
    connected = false;
    ws = null;
    clearInterval(pingTimer);
    clearTimeout(pongTimer);
    if (closed) return;
    const lost = reply;
    if (lost) {                         // the server stopped it too
      const heard = heardText(lost);
      stopPlayback();
      onEvent?.("reply.end", { reply_id: lost.id, text: heard, heard_text: heard, interrupted: true });
    }
    refresh();
    const fatal = CLOSE_MESSAGES[e.code];
    if (fatal || reconnects >= RECONNECT_DELAYS_MS.length) {
      finish(fatal || "Lost the connection to the voice server.");
      return;
    }
    reconnectTimer = setTimeout(() => {
      connect().catch((err) => { if (!closed && !connected) onSocketClosed({ code: err.code || 1006 }); });
    }, RECONNECT_DELAYS_MS[reconnects++]);
  }

  function onMessage(e) {
    if (typeof e.data !== "string") { onAudio(e.data); return; }
    let msg;
    try { msg = JSON.parse(e.data); } catch { return; }
    switch (msg.type) {
      case "state":
        serverState = msg.state;
        refresh();
        break;
      case "stt.finalize":
        // The server is about to use the text: report everything heard first.
        Promise.resolve(transcriber?.flush()).then(() => send({ type: "stt.flushed", turn_id: msg.turn_id }));
        break;
      case "reply.start":
        startReply(msg.reply_id);
        onEvent?.(msg.type, msg);
        break;
      case "reply.speak":
        addClip(msg.reply_id, { seq: msg.seq, text: msg.text, words: [], kind: "browser" });
        break;
      case "reply.audio_done":
        if (reply?.id === msg.reply_id) reply.lastSeq = msg.last_seq;
        break;
      case "overlap.resume":
        if (reply?.id === msg.reply_id) release();
        break;
      case "cancel":
        cancelReply(msg.reply_id);
        break;
      case "reply.end":
        if (reply?.id === msg.reply_id && !msg.interrupted) { reply = null; release(); }
        onEvent?.(msg.type, msg);
        refresh();
        break;
      case "turn.dropped":
        // Make the recognizer start a fresh result, so the next words aren't
        // added to the ones that were just set aside.
        transcriber?.flush();
        break;
      case "turn":
      case "reply.delta":
      case "reply.status":
      case "reply.text_done":
        onEvent?.(msg.type, msg);
        break;
      case "error":
        if (msg.message) onError?.(msg.message);
        break;
      case "pong":
        clearTimeout(pongTimer);
        break;
      default:
        break;
    }
  }

  // ── playback ─────────────────────────────────────────────────────────────

  function startReply(id) {
    stopPlayback();
    reply = { id, clips: new Map(), next: 0, current: null, heard: [], lastSeq: null };
    refresh();
  }

  function onAudio(data) {
    let parsed;
    try { parsed = parseAudio(data); } catch { return; }
    const { header, audio } = parsed;
    if (cancelled.has(header.reply_id) || reply?.id !== header.reply_id) return;   // late audio
    const clip = { seq: header.seq, text: header.text, words: header.words || [], kind: "audio", decoded: null };
    clip.ready = decodeSpeech(audio, header.text)
      .then((decoded) => { clip.decoded = decoded; })
      .catch((err) => { console.warn("Couldn't decode the reply audio:", err); clip.kind = "browser"; });
    addClip(header.reply_id, clip);
  }

  function addClip(replyId, clip) {
    if (cancelled.has(replyId) || reply?.id !== replyId) return;
    reply.clips.set(clip.seq, clip);
    pump();
  }

  // While the user talks, only a reply they are already hearing goes on, and
  // only with audio that can be turned down.
  function canPlay(clip) {
    return !held || (ducking && clip.kind === "audio");
  }

  async function pump() {
    const r = reply;
    if (!r || r.current) return;
    const clip = r.clips.get(r.next);
    if (!clip || !canPlay(clip)) return;
    const current = { clip, player: null, controller: null, spokenChars: 0, stopped: false, replay: false };
    r.current = current;
    if (clip.ready) await clip.ready;
    if (reply !== r || r.current !== current) return;
    if (!canPlay(clip)) { r.current = null; return; }          // pump() runs again on release
    send({ type: "playback", event: "started", reply_id: r.id, seq: clip.seq });
    const finished = await playClip(current);
    if (reply !== r || !finished) return;
    r.heard.push(clip.text);
    r.current = null;
    r.next += 1;
    send({ type: "playback", event: "finished", reply_id: r.id, seq: clip.seq });
    pump();
  }

  // Resolves true when the clip played to the end, false when it was stopped.
  async function playClip(current) {
    const { clip } = current;
    if (clip.kind === "audio" && clip.decoded) {
      current.player = playSpeech(clip.decoded.buffer);
      if (held) current.player.duck(true);
      await current.player.done;
      return !current.stopped;
    }
    // Browser voices can't be paused or turned down: stop, then go on from the
    // word that was cut off (voices that don't report words start over).
    for (;;) {
      const from = clip.text.lastIndexOf(" ", Math.max(0, current.spokenChars - 1)) + 1;
      current.controller = new AbortController();
      current.replay = false;
      try {
        await speakBrowser(clip.text.slice(from), {
          signal: current.controller.signal,
          onBoundary: (index) => { current.spokenChars = from + index; },
        });
      } catch (e) {
        console.warn("Browser voice:", e);
      }
      if (current.stopped) return false;
      if (!current.replay) return true;
      await new Promise((resolve) => releaseWaiters.push(resolve));
      if (current.stopped) return false;
    }
  }

  // The user started talking. The reply drops to a whisper at once; the server
  // then decides whether it stops (cancel) or comes back up (overlap.resume).
  function hold() {
    if (held || !reply) return;
    held = true;
    const c = reply.current;
    ducking = !!c?.player;
    if (ducking) c.player.duck(true);
    else if (c?.controller) { c.replay = true; c.controller.abort(); }
    clearTimeout(holdTimer);
    holdTimer = setTimeout(release, HOLD_SAFETY_MS);
    refresh();
  }

  function release() {
    clearTimeout(holdTimer);
    if (!held) return;
    held = false;
    ducking = false;
    reply?.current?.player?.duck(false);
    releaseWaiters.forEach((resolve) => resolve());
    releaseWaiters = [];
    refresh();
    pump();
  }

  // What the user has heard of a reply: whole sentences, plus the words of
  // the current one that have been played (from the server's word timings).
  function heardText(r) {
    const parts = [...r.heard];
    const c = r.current;
    if (c?.player && c.clip.decoded) {
      const { keep, buffer } = c.clip.decoded;
      const ms = originalMs(keep, buffer.sampleRate, c.player.played);
      const words = c.clip.words.filter((w) => w[2] <= ms).map((w) => w[0]);
      if (words.length) parts.push(words.join(" "));
    } else if (c?.controller && c.spokenChars) {
      parts.push(c.clip.text.slice(0, c.spokenChars).trim());
    }
    return parts.join(" ").replace(/\s+/g, " ").trim();
  }

  // The reply is shown as heard right away: the server saves the same text,
  // but its own confirmation can arrive after the user's next turn.
  function cancelReply(id) {
    cancelled.add(id);
    if (reply?.id !== id) return;
    const heard = heardText(reply);
    send({ type: "playback", event: "heard", reply_id: id, text: heard });
    stopPlayback();
    onEvent?.("reply.end", { reply_id: id, text: heard, heard_text: heard, interrupted: true });
  }

  function stopPlayback() {
    const r = reply;
    reply = null;
    held = false;
    ducking = false;
    clearTimeout(holdTimer);
    const c = r?.current;
    if (c) {
      c.stopped = true;
      c.player?.stop();
      c.controller?.abort();
    }
    releaseWaiters.forEach((resolve) => resolve());
    releaseWaiters = [];
    refresh();
  }

  // ── microphone ───────────────────────────────────────────────────────────

  function onFrame(frame) {
    const start = samples;
    samples += frame.length;
    if (ws?.readyState === WebSocket.OPEN && ws.bufferedAmount < MAX_BUFFERED_BYTES) {
      ws.send(audioMessage(start, toPcm16(frame)));
    }
  }

  function onSpeechStart() {
    userSpeaking = true;
    send({ type: "vad", event: "start", sample: Math.max(0, samples - FRAME_SAMPLES) });
    if (reply) hold();                  // instantly; the server decides what it means
    refresh();
  }

  function onSpeechEnd(event) {
    userSpeaking = false;
    send({ type: "vad", event, sample: samples });
    refresh();
  }

  // ── lifecycle ────────────────────────────────────────────────────────────

  function finish(message, notify = true) {
    if (closed) return;
    closed = true;
    clearTimeout(reconnectTimer);
    clearInterval(pingTimer);
    clearTimeout(pongTimer);
    stopPlayback();
    transcriber?.stop();
    vad?.destroy();
    const socket = ws;
    ws = null;
    connected = false;
    try { socket?.close(1000); } catch { /* already closed */ }
    onLevel?.(0);
    if (notify) onClosed?.(message);
  }

  onPhase?.("starting");
  phase = "starting";
  await connect();
  if (closed) throw new VoiceUnavailable("voice mode was closed while starting");
  try {
    vad = await createVad({
      options: { ...vadOptions(level, false), ...timing },
      onStart: () => !closed && onSpeechStart(),
      onConfirmed: () => !closed && send({ type: "vad", event: "confirmed", sample: samples }),
      onFalseAlarm: () => !closed && onSpeechEnd("misfire"),
      onEnd: () => !closed && onSpeechEnd("end"),
      onLevel: (value) => !closed && onLevel?.(value),
      onFrame: (frame) => !closed && onFrame(frame),
    });
  } catch (e) {
    report({ event: "mic_error", error: e?.name || "Error" });
    closed = true;
    clearInterval(pingTimer);
    try { ws?.close(1000); } catch { /* closed */ }
    throw e;
  }
  if (closed) { vad.destroy(); throw new VoiceUnavailable("voice mode was closed while starting"); }
  vad.track.onended = () => finish("The microphone was disconnected.");
  transcriber = createStreamingTranscriber({
    track: vad.track,
    onResult: (utterance, text, final) => send({ type: "stt", utterance, text, final }),
    onError: (message) => finish(message),
    onDiag: report,
  });
  transcriber.start();
  micReady = true;
  vadSpeakingMode = null;
  refresh();

  return {
    setThread(id) {
      if (!id || id === thread) return;
      thread = id;
      send({ type: "configure", thread_id: id });
    },
    setVoice(id) {
      if (!id || id === currentVoice) return;
      currentVoice = id;
      send({ type: "configure", voice: id });
    },
    setSensitivity(value) {
      level = value;
      vadSpeakingMode = null;
      refresh();
    },
    interrupt() {
      send({ type: "interrupt" });
      if (reply) cancelReply(reply.id);
    },
    sendText(text) {
      send({ type: "text_turn", text });
    },
    close() {
      finish(null, false);
    },
  };
}
