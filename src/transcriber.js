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
  "audio-capture": "Speech recognition couldn't use the microphone. Close other apps that are using it, then try again.",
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

/**
 * Continuous recognition for server-driven voice mode. Every result is
 * reported as it changes; the server decides which turn it belongs to.
 *
 *   onResult(utterance, text, final)   utterance: a number unique to the result
 *   start()      begin (restarts by itself when the browser ends a session)
 *   flush()      → Promise: final results for everything heard so far
 *   stop()
 */
const FLUSH_QUIET_MS = 800;       // no results for this long: nothing is pending
const FLUSH_TIMEOUT_MS = 1000;
const FATAL_ERRORS = new Set(["not-allowed", "service-not-allowed", "language-not-supported"]);
const MAX_RESTART_DELAY_MS = 5000;
// "audio-capture" means the recognizer couldn't open the microphone. It
// happens for a moment when the microphone is being opened by the VAD too, or
// a headset switches mode, so it is retried, alternating between the shared
// track and the browser's own microphone, before voice mode gives up.
const MAX_CAPTURE_ERRORS = 5;
const CAPTURE_RETRY_MS = 300;    // × the number of capture errors so far

export function createStreamingTranscriber({ track, lang = "en-US", onResult, onError, onDiag }) {
  let running = false;
  let recognition = null;
  let run = 0;
  let failures = 0;
  let captureErrors = 0;
  let useTrack = !!track;        // pass the VAD's track to start(); switched after a capture error
  let restartTimer = null;
  let lastResultAt = 0;
  let pendingInterim = false;
  let flushWaiters = [];

  function fail(message) {
    running = false;
    clearTimeout(restartTimer);
    onError?.(message);
  }

  function begin() {
    if (!running || recognition) return;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { fail("Speech recognition isn't available in this browser."); return; }
    const r = new SR();
    r.continuous = true;
    r.interimResults = true;
    r.lang = lang;
    r.maxAlternatives = 1;
    const id = (run += 1);
    recognition = r;

    const mode = useTrack ? "track" : "default";
    r.onaudiostart = () => {
      if (captureErrors) onDiag?.({ event: "stt_recovered", mode, attempt: captureErrors });
      captureErrors = 0;
    };
    r.onresult = (e) => {
      failures = 0;
      captureErrors = 0;
      lastResultAt = Date.now();
      // Chrome splits an unfinished sentence into a stable and a less certain
      // result ("what is the capital of" + " Maharashtra") and later merges
      // them into one. All unfinished results are therefore reported as one,
      // under the number the finished sentence will have; otherwise the second
      // piece would be left over and the last words would appear twice.
      let i = e.resultIndex;
      while (i > 0 && !e.results[i - 1].isFinal) i--;
      for (; i < e.results.length && e.results[i].isFinal; i++) {
        onResult?.(id * 1000 + i, e.results[i][0].transcript.trim(), true);
      }
      if (i < e.results.length) {
        const unfinished = Array.from(e.results).slice(i).map((result) => result[0].transcript).join("");
        onResult?.(id * 1000 + i, unfinished.trim(), false);
      }
      pendingInterim = !e.results[e.results.length - 1].isFinal;
    };
    r.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;   // "end" follows
      onDiag?.({ event: "stt_error", error: e.error, mode, attempt: captureErrors + 1 });
      if (FATAL_ERRORS.has(e.error)) { fail(ERROR_MESSAGES[e.error]); return; }
      if (e.error === "audio-capture") {
        if (track?.readyState === "ended") { fail("The microphone was disconnected."); return; }
        captureErrors += 1;
        if (captureErrors >= MAX_CAPTURE_ERRORS) { fail(ERROR_MESSAGES["audio-capture"]); return; }
        if (track) useTrack = !useTrack;
        return;                          // retried soon, see onend
      }
      failures += 1;                     // network and others: retried with backoff
      if (e.error === "network" && failures >= MAX_NETWORK_ERRORS * 3) fail(ERROR_MESSAGES.network);
    };
    r.onend = () => {
      if (recognition === r) recognition = null;
      pendingInterim = false;
      flushWaiters.forEach((resolve) => resolve());
      flushWaiters = [];
      if (!running) return;
      const delay = captureErrors
        ? CAPTURE_RETRY_MS * captureErrors
        : failures ? Math.min(MAX_RESTART_DELAY_MS, RESTART_DELAY_MS * 2 ** failures) : 0;
      restartTimer = setTimeout(begin, delay);
    };

    try {
      if (useTrack) r.start(track);      // the shared, echo-cancelled microphone
      else r.start();
    } catch {
      try { r.start(); } catch (e) { recognition = null; fail(e.message || "Speech recognition couldn't start."); }
    }
  }

  return {
    start() { running = true; begin(); },
    /**
     * Resolves once every word heard so far has been reported as final. The
     * recognizer may still be working on the last words even when everything
     * it has reported is final, so recent speech means stopping it (it
     * reports what it heard, then starts again).
     */
    flush() {
      const r = recognition;
      if (!r || (!pendingInterim && Date.now() - lastResultAt > FLUSH_QUIET_MS)) return Promise.resolve();
      return new Promise((resolve) => {
        flushWaiters.push(resolve);
        setTimeout(resolve, FLUSH_TIMEOUT_MS);
        try { r.stop(); } catch { resolve(); }
      });
    },
    stop() {
      running = false;
      clearTimeout(restartTimer);
      const r = recognition;
      recognition = null;
      try { r?.abort(); } catch { /* already ended */ }
    },
  };
}
