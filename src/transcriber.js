/**
 * Speech-to-text used together with the VAD. The VAD decides when an utterance
 * starts and ends; a transcriber only turns it into words.
 *
 * This one uses the browser's Web Speech API. A self-hosted Whisper version can
 * replace it by providing the same four methods, where finish(audio) posts the
 * audio (16 kHz mono) recorded by the VAD:
 *
 *   listen()       get ready for speech; keeps going if already listening
 *   text()         words recognised so far
 *   finish(audio)  the utterance ended → Promise of its final text
 *   cancel()       forget everything heard so far
 */

const FINISH_TIMEOUT_MS = 2500;
const RESTART_DELAY_MS = 250;
const MAX_NETWORK_ERRORS = 3;
// Words heard this long before the VAD detected speech belong to something else.
const STALE_TEXT_MS = 1500;

const ERROR_MESSAGES = {
  "not-allowed": "Microphone access is blocked. Allow it in the browser's site settings to use voice mode.",
  "service-not-allowed": "Speech recognition is turned off in this browser.",
  "audio-capture": "No microphone was found.",
  "language-not-supported": "Speech recognition isn't available for this language.",
  network: "Speech recognition couldn't reach its service. Check your connection and try again.",
};

export function createWebSpeechTranscriber({ track, onInterim, onError }) {
  let active = null;         // the utterance being recognised
  let networkErrors = 0;

  function start(utterance) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const r = new SR();
    r.continuous = true;     // the VAD, not the recognizer, ends the utterance
    r.interimResults = true;
    r.lang = "en-US";
    r.maxAlternatives = 1;
    utterance.recognition = r;

    r.onresult = (e) => {
      networkErrors = 0;
      let text = "";
      for (let i = 0; i < e.results.length; i++) text += ` ${e.results[i][0].transcript}`;
      utterance.current = text;
      utterance.changedAt = Date.now();
      if (utterance === active) onInterim?.(read(utterance));
    };

    r.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;   // "end" follows
      if (e.error === "network" && ++networkErrors < MAX_NETWORK_ERRORS) return;
      utterance.failed = true;
      if (utterance === active) onError?.(ERROR_MESSAGES[e.error] || "Speech recognition stopped working.");
    };

    r.onend = () => {
      utterance.recognition = null;
      // Browsers end a session after a while; keep its words and carry on.
      utterance.carried = read(utterance);
      utterance.current = "";
      if (utterance.resolve) utterance.resolve();
      else if (utterance === active && !utterance.failed) {
        utterance.restart = setTimeout(() => start(utterance), RESTART_DELAY_MS);
      }
    };

    try {
      // Share the echo-cancelled track where supported; other versions ignore
      // the argument and open the default microphone themselves.
      r.start(track);
    } catch {
      try { r.start(); } catch (e) { utterance.failed = true; onError?.(e.message); }
    }
  }

  function read(u) {
    return `${u.carried} ${u.current}`.replace(/\s+/g, " ").trim();
  }

  function listen() {
    if (active && read(active) && Date.now() - active.changedAt > STALE_TEXT_MS) cancel();
    if (active) return;
    active = {
      recognition: null, carried: "", current: "", changedAt: 0,
      failed: false, restart: null, resolve: null,
    };
    start(active);
  }

  function text() {
    return active ? read(active) : "";
  }

  function finish() {
    const u = active;
    active = null;
    if (!u) return Promise.resolve("");
    clearTimeout(u.restart);
    const r = u.recognition;
    if (!r) return Promise.resolve(read(u));
    return new Promise((resolve) => {
      const timeout = setTimeout(() => { try { r.abort(); } catch { /* ended */ } u.resolve(); }, FINISH_TIMEOUT_MS);
      u.resolve = () => { clearTimeout(timeout); resolve(read(u)); };
      try { r.stop(); } catch { u.resolve(); }
    });
  }

  function cancel() {
    const u = active;
    active = null;
    if (!u) return;
    clearTimeout(u.restart);
    try { u.recognition?.abort(); } catch { /* already ended */ }
  }

  return { listen, text, finish, cancel };
}
