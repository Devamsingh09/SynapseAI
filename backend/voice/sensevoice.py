"""
SenseVoice-Small (FunAudioLLM / Alibaba DAMO Academy), official quantised ONNX
from ModelScope iic/SenseVoiceSmall-onnx, used under the FunASR Model Open
Source License Agreement v1.1 (attribution required; see voice/README.md).

The preprocessing follows the official funasr-onnx package (Kaldi fbank,
LFR m=7 n=6, CMVN from am.mvn). It is reimplemented here only to avoid that
package's dependencies (it pins numpy<=1.26 and pulls in librosa and jieba)
and to read the model's scores, which give a real confidence per label.

The first four output positions are the model's tags: language, emotion,
audio event, text normalisation. Speech recognition starts after them.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

EMOTIONS = ["HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED"]
EVENTS = ["Speech", "BGM", "Laughter", "Applause", "Cry", "Sneeze", "Breath", "Cough"]
LANGUAGES = ["zh", "en", "yue", "ja", "ko", "nospeech"]
AUTO_LANGUAGE = 0          # funasr-onnx lid_dict["auto"]
NO_TEXT_NORMALISATION = 15 # funasr-onnx textnorm_dict["woitn"]


@dataclass
class SenseVoiceResult:
    language: str
    emotion: str
    emotion_scores: dict = field(default_factory=dict)   # emotion -> probability (sums to 1)
    event: str = "Speech"
    event_scores: dict = field(default_factory=dict)
    text: str = ""


def _load_cmvn(path: str) -> np.ndarray:
    with open(path, encoding="utf-8") as f:
        lines = [line.split() for line in f if line.split()]
    means = scales = None
    for i, item in enumerate(lines[:-1]):
        nxt = lines[i + 1]
        if nxt[0] != "<LearnRateCoef>":
            continue
        if item[0] == "<AddShift>":
            means = nxt[3:-1]
        elif item[0] == "<Rescale>":
            scales = nxt[3:-1]
    if means is None or scales is None:
        raise ValueError(f"No <AddShift>/<Rescale> statistics in {path}")
    return np.array([means, scales], dtype=np.float64)


def _apply_lfr(feats: np.ndarray, m: int = 7, n: int = 6) -> np.ndarray:
    frames = feats.shape[0]
    out_frames = int(np.ceil(frames / n))
    left = (m - 1) // 2
    padded = np.vstack([np.tile(feats[0], (left, 1)), feats])
    total = frames + left
    out = []
    for i in range(out_frames):
        start = i * n
        if m <= total - start:
            out.append(padded[start:start + m].reshape(-1))
        else:  # last frame: repeat the final row
            frame = padded[start:].reshape(-1)
            missing = m - (total - start)
            out.append(np.concatenate([frame] + [padded[-1]] * missing))
    return np.vstack(out).astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class SenseVoice:
    def __init__(self, model_dir: str, threads: int = 1):
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        self._knf = knf
        with open(os.path.join(model_dir, "tokens.json"), encoding="utf-8") as f:
            self.tokens = json.load(f)
        index = {t: i for i, t in enumerate(self.tokens)}
        self.emotion_ids = [index[f"<|{e}|>"] for e in EMOTIONS]
        self.event_ids = [index[f"<|{e}|>"] for e in EVENTS]
        self.language_ids = [index[f"<|{l}|>"] for l in LANGUAGES]
        self.cmvn = _load_cmvn(os.path.join(model_dir, "am.mvn"))

        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.dither = 0.0           # deterministic results
        opts.frame_opts.window_type = "hamming"
        opts.frame_opts.frame_shift_ms = 10.0
        opts.frame_opts.frame_length_ms = 25.0
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = 80
        opts.energy_floor = 0
        self.fbank_opts = opts

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False       # returns memory after each run
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            os.path.join(model_dir, "model_quant.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_names = [i.name for i in self.session.get_inputs()]

    def features(self, audio: np.ndarray) -> np.ndarray:
        fbank = self._knf.OnlineFbank(self.fbank_opts)
        fbank.accept_waveform(16000, (audio.astype(np.float32) * 32768.0).tolist())
        fbank.input_finished()
        mat = np.array([fbank.get_frame(i) for i in range(fbank.num_frames_ready)], dtype=np.float32)
        if mat.size == 0:
            raise ValueError("audio too short")
        feats = _apply_lfr(mat)
        return ((feats + self.cmvn[0]) * self.cmvn[1]).astype(np.float32)

    def analyse(self, audio: np.ndarray) -> SenseVoiceResult:
        feats = self.features(audio)
        inputs = [
            feats[None],
            np.array([feats.shape[0]], dtype=np.int32),
            np.array([AUTO_LANGUAGE], dtype=np.int32),
            np.array([NO_TEXT_NORMALISATION], dtype=np.int32),
        ]
        logits, lengths = self.session.run(None, dict(zip(self.input_names, inputs)))[:2]
        x = logits[0, : int(lengths[0])]

        def pick(position, ids, names):
            probs = _softmax(x[position])[ids]
            probs = probs / probs.sum()
            scores = {name: float(p) for name, p in zip(names, probs)}
            return max(scores, key=scores.get), scores

        language, _ = pick(0, self.language_ids, LANGUAGES)
        emotion, emotion_scores = pick(1, self.emotion_ids, EMOTIONS)
        event, event_scores = pick(2, self.event_ids, EVENTS)

        ids = np.argmax(x[4:], axis=-1)
        keep = np.concatenate(([True], np.diff(ids) != 0)) & (ids != 0)
        pieces = [self.tokens[i] for i in ids[keep] if not self.tokens[i].startswith("<|")]
        text = "".join(pieces).replace("\u2581", " ").strip()
        return SenseVoiceResult(language, emotion, emotion_scores, event, event_scores, text)
