/**
 * Voice activity detection — Silero VAD running in the browser.
 * Microphone audio is analysed on the device; nothing is uploaded from here.
 * The model and runtime are served from /vad (see scripts/copy-vad-assets.js)
 * and downloaded the first time voice mode is opened.
 */

const ASSETS = `${process.env.PUBLIC_URL || ""}/vad/`;

// How sure the model must be that a frame is speech (0–1).
const THRESHOLDS = { low: 0.7, normal: 0.5, high: 0.35 };
// While the assistant is talking its own voice can leak into the microphone,
// so more certainty and a longer stretch of speech are needed to interrupt it.
const SPEAKING_EXTRA_THRESHOLD = 0.15;
const MIN_SPEECH_MS = 160;
const MIN_SPEECH_WHILE_SPEAKING_MS = 350;
// Silence that ends an utterance, and audio kept from before it began.
const END_SILENCE_MS = 700;
const PRE_SPEECH_MS = 500;

export function vadOptions(sensitivity, assistantSpeaking) {
  const base = THRESHOLDS[sensitivity] || THRESHOLDS.normal;
  const positive = Math.min(0.9, base + (assistantSpeaking ? SPEAKING_EXTRA_THRESHOLD : 0));
  return {
    positiveSpeechThreshold: positive,
    negativeSpeechThreshold: positive - 0.15,
    minSpeechMs: assistantSpeaking ? MIN_SPEECH_WHILE_SPEAKING_MS : MIN_SPEECH_MS,
    redemptionMs: END_SILENCE_MS,
    preSpeechPadMs: PRE_SPEECH_MS,
  };
}

/**
 * Phones can't share the microphone between this detector and the built-in
 * speech recognizer, so they keep the turn-based voice mode for now.
 */
export function isVadSupported() {
  return (
    window.isSecureContext &&
    !!navigator.mediaDevices?.getUserMedia &&
    typeof AudioWorkletNode === "function" &&
    typeof WebAssembly === "object" &&
    !window.__synapseBridge &&
    !/Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
  );
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement("script");
    el.src = src;
    el.onload = resolve;
    el.onerror = () => { el.remove(); reject(new Error(`Could not load ${src}`)); };
    document.head.appendChild(el);
  });
}

let library = null;
function loadLibrary() {
  if (!library) {
    library = loadScript(`${ASSETS}ort.wasm.min.js`)
      .then(() => loadScript(`${ASSETS}bundle.min.js`))
      .then(() => window.vad)
      .catch((e) => { library = null; throw e; });   // allow another try
  }
  return library;
}

function rms(frame) {
  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
  return Math.sqrt(sum / frame.length);
}

/**
 * Opens the microphone and starts detecting. Rejects with a NotAllowedError
 * when the microphone is blocked. Returns { track, setOptions, destroy }.
 *
 * onStart       speech may have started
 * onConfirmed   it lasted long enough to be real speech
 * onFalseAlarm  it was too short (click, cough)
 * onEnd(audio)  the utterance ended; Float32Array, 16 kHz mono
 * onLevel(0–1)  microphone level, about 30 times a second
 * onFrame(f)    every analysed frame (512 samples, 16 kHz mono), before the
 *               start or end it triggers is reported
 */
// Errors that can be momentary: a headset switching mode, or the device being
// reopened right after it was closed. Retried before giving up.
const RETRY_MIC_ERRORS = new Set(["NotFoundError", "NotReadableError", "AbortError"]);
const MIC_RETRY_DELAYS_MS = [400, 1000];

async function openMicrophone() {
  for (let attempt = 0; ; attempt++) {
    try {
      return await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (e) {
      if (!RETRY_MIC_ERRORS.has(e.name) || attempt >= MIC_RETRY_DELAYS_MS.length) throw e;
      await new Promise((resolve) => setTimeout(resolve, MIC_RETRY_DELAYS_MS[attempt]));
    }
  }
}

/** User-facing message for a microphone error, or null if it isn't one. */
export async function microphoneErrorMessage(e) {
  if (e?.name === "NotAllowedError") {
    return "Microphone access is blocked. Allow it in the browser's site settings to use voice mode.";
  }
  if (e?.name !== "NotFoundError" && e?.name !== "NotReadableError") return null;
  let hasInput = false;
  try {
    hasInput = (await navigator.mediaDevices.enumerateDevices()).some((d) => d.kind === "audioinput");
  } catch { /* unknown */ }
  if (e.name === "NotFoundError" && !hasInput) return "No microphone was found.";
  return "The microphone couldn't be opened. Another app may be using it, or a headset may still be connecting. Try again in a moment.";
}

export async function createVad({ options, onStart, onConfirmed, onFalseAlarm, onEnd, onLevel, onFrame }) {
  const stream = await openMicrophone();
  const closeMic = () => stream.getTracks().forEach((t) => t.stop());

  try {
    const { MicVAD } = await loadLibrary();
    const mic = await MicVAD.new({
      ...options,
      model: "v6",        // hears more of quiet and short speech than v5, same cost
      baseAssetPath: ASSETS,
      onnxWASMBasePath: ASSETS,
      getStream: async () => stream,
      onSpeechStart: onStart,
      onSpeechRealStart: onConfirmed,
      onVADMisfire: onFalseAlarm,
      onSpeechEnd: onEnd,
      onFrameProcessed: (_probabilities, frame) => {
        onFrame?.(frame);
        onLevel?.(Math.min(1, rms(frame) * 8));
      },
    });
    return {
      track: stream.getAudioTracks()[0],
      setOptions: (update) => mic.setOptions(update),
      destroy: () => {
        closeMic();
        mic.destroy().catch((e) => console.warn("VAD cleanup:", e));
      },
    };
  } catch (e) {
    closeMic();
    throw e;
  }
}
