"""
End-of-turn detection with Pipecat Smart Turn v3.2 (BSD-2-Clause, CPU int8
ONNX). Preprocessing is the official inference.py: the last 8 seconds of the
turn, zero-padded at the start, Whisper log-mel features (chunk_length=8),
input "input_features", output = probability that the turn is complete.
"""
import os

import numpy as np

MODEL_FILE = "smart-turn-v3.2-cpu.onnx"


class SmartTurn:
    def __init__(self, models_dir: str, max_sec: float = 8.0, threads: int = 1):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        self.max_samples = int(max_sec * 16000)
        self.extractor = WhisperFeatureExtractor(chunk_length=int(max_sec))
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            os.path.join(models_dir, MODEL_FILE), sess_options=so, providers=["CPUExecutionProvider"]
        )

    def probability(self, audio: np.ndarray) -> float:
        audio = audio.astype(np.float32)
        if len(audio) > self.max_samples:
            audio = audio[-self.max_samples:]
        elif len(audio) < self.max_samples:
            audio = np.pad(audio, (self.max_samples - len(audio), 0))
        inputs = self.extractor(
            audio,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=self.max_samples,
            truncation=True,
            do_normalize=True,
        )
        features = np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), 0)
        return float(self.session.run(None, {"input_features": features})[0][0].item())
