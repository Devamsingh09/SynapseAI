/**
 * Server voices (POST /voice/tts): fetching, tidying up and playing the audio.
 *
 * The voices add about 0.2 s of silence before and 0.8 s after every clip, and
 * 0.8 s between sentences. Pauses are shortened to a conversational length.
 */

import { API_BASE } from "./apiConfig";

const FRAME_SEC = 0.01;
const SILENCE_LEVEL = 0.012;      // relative to the loudest point of the clip
const SILENCE_MARGIN_SEC = 0.05;  // kept around speech so soft sounds aren't cut
const SENTENCE_PAUSE_SEC = 0.28;
const CLAUSE_PAUSE_SEC = 0.12;
const RESUME_REWIND_SEC = 0.25;   // after a pause, repeat the last moment
const FADE_SEC = 0.02;
const DUCKED_LEVEL = 0.12;        // volume while the user is talking

let context = null;

function audioContext() {
  if (!context) context = new AudioContext();
  if (context.state === "suspended") context.resume();
  return context;
}

// Lets the audio device sleep when nothing more will be spoken.
export function suspendAudio() {
  if (context?.state === "running") context.suspend();
}

/**
 * Which parts of the samples to keep, as [from, to] sample positions, plus the
 * length of silence to add at the end.
 */
export function planPauses(samples, sampleRate, endPauseSec) {
  const frame = Math.round(sampleRate * FRAME_SEC);
  const levels = [];
  let peak = 0;
  for (let i = 0; i < samples.length; i += frame) {
    let level = 0;
    for (let j = i; j < Math.min(i + frame, samples.length); j++) level = Math.max(level, Math.abs(samples[j]));
    levels.push(level);
    peak = Math.max(peak, level);
  }
  const loud = levels.map((level) => level > peak * SILENCE_LEVEL);
  const first = loud.indexOf(true);
  const last = loud.lastIndexOf(true);
  if (first < 0) return { keep: [], endSilence: 0 };

  const margin = Math.round(SILENCE_MARGIN_SEC * sampleRate);
  const longest = 2 * Math.round((SENTENCE_PAUSE_SEC * sampleRate) / 2);   // even, so it can be halved
  const keep = [];
  let from = Math.max(0, first * frame - margin);
  let quietFrom = -1;
  for (let i = first; i <= last; i++) {
    if (!loud[i]) {
      if (quietFrom < 0) quietFrom = i * frame;
    } else if (quietFrom >= 0) {
      const quietTo = i * frame;
      if (quietTo - quietFrom > longest) {
        keep.push([from, quietFrom + longest / 2]);
        from = quietTo - longest / 2;
      }
      quietFrom = -1;
    }
  }
  const speechEnd = Math.min(samples.length, (last + 1) * frame + margin);
  keep.push([from, speechEnd]);
  return { keep, endSilence: Math.max(0, Math.round((endPauseSec - SILENCE_MARGIN_SEC) * sampleRate)) };
}

// Returns the shortened clip and which parts of the original it kept.
function tidy(ctx, buffer, endPauseSec) {
  const samples = buffer.getChannelData(0);
  const { keep, endSilence } = planPauses(samples, buffer.sampleRate, endPauseSec);
  const length = keep.reduce((sum, [from, to]) => sum + (to - from), endSilence);
  if (!length) return { buffer, keep: [[0, buffer.length]] };
  const out = ctx.createBuffer(1, length, buffer.sampleRate);
  let position = 0;
  for (const [from, to] of keep) {
    out.copyToChannel(samples.subarray(from, to), 0, position);
    position += to - from;
  }
  return { buffer: out, keep };
}

/**
 * Where a moment of the shortened clip was in the original audio, in ms.
 * Word timings from the server refer to the original.
 */
export function originalMs(keep, sampleRate, seconds) {
  let position = Math.round(seconds * sampleRate);
  for (const [from, to] of keep) {
    if (position < to - from) return ((from + position) / sampleRate) * 1000;
    position -= to - from;
  }
  const last = keep[keep.length - 1];
  return last ? (last[1] / sampleRate) * 1000 : 0;
}

/** Decodes audio sent by the server, tidied like fetchSpeech: { buffer, keep }. */
export async function decodeSpeech(data, text) {
  const ctx = audioContext();
  const endPause = /[,;:]$/.test(text) ? CLAUSE_PAUSE_SEC : SENTENCE_PAUSE_SEC;
  return tidy(ctx, await ctx.decodeAudioData(data), endPause);
}

/** Fetches `text` as audio that is ready to play. Tries twice. */
export async function fetchSpeech(text, voice, signal) {
  const request = async () => {
    const res = await fetch(`${API_BASE}/voice/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, voice }),
      signal,
    });
    if (!res.ok) throw new Error(`TTS request failed (${res.status})`);
    return res.arrayBuffer();
  };
  const data = await request().catch((e) => {
    if (signal?.aborted) throw e;
    return request();
  });
  return (await decodeSpeech(data, text)).buffer;
}

/** Plays a clip. `done` resolves when it finishes or is stopped. */
export function playSpeech(buffer) {
  const ctx = audioContext();
  let source = null;
  let gain = null;
  let level = 1;
  let offset = 0;
  let startedAt = 0;
  let furthest = 0;             // seconds actually heard, ignoring the rewind after a pause
  let finished = false;         // ended or stopped for good: play() can't revive it
  let finish;
  const done = new Promise((resolve) => {
    finish = () => { finished = true; source = null; resolve(); };
  });

  function play() {
    if (source || finished) return;
    source = ctx.createBufferSource();
    gain = ctx.createGain();
    gain.gain.value = level;
    source.buffer = buffer;
    source.connect(gain).connect(ctx.destination);
    source.onended = () => { furthest = buffer.duration; finish(); };
    startedAt = ctx.currentTime - offset;
    source.start(0, offset);
  }

  function pause() {
    if (!source) return;
    furthest = Math.max(furthest, ctx.currentTime - startedAt);
    offset = Math.max(0, ctx.currentTime - startedAt - RESUME_REWIND_SEC);
    source.onended = null;
    gain.gain.setTargetAtTime(0, ctx.currentTime, FADE_SEC / 4);   // avoids a click
    source.stop(ctx.currentTime + FADE_SEC);
    source = null;
  }

  // Quiet but still going, so an "okay" from the user doesn't break the flow.
  function duck(on) {
    level = on ? DUCKED_LEVEL : 1;
    gain?.gain.setTargetAtTime(level, ctx.currentTime, on ? FADE_SEC : FADE_SEC * 3);
  }

  play();
  return {
    play,
    duck,
    pause,
    stop() { pause(); finish(); },
    get paused() { return !source; },
    /** Seconds of the clip heard so far. */
    get played() {
      const now = source ? ctx.currentTime - startedAt : 0;
      return Math.min(buffer.duration, Math.max(furthest, now));
    },
    done,
  };
}
