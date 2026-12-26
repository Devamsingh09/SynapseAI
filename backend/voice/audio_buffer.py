"""Recent microphone audio, indexed by absolute sample number. Memory only."""
import numpy as np


class AudioBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = np.zeros(capacity, dtype=np.int16)
        self.end = 0            # absolute index after the newest sample

    def write(self, start: int, pcm: np.ndarray) -> None:
        n = len(pcm)
        if n == 0:
            return
        if start + n <= self.end - self.capacity:
            return                                   # older than everything kept
        if start > self.end:                         # frames were dropped: silence
            self._fill(self.end, np.zeros(min(start - self.end, self.capacity), np.int16))
        if n > self.capacity:
            start, pcm = start + n - self.capacity, pcm[-self.capacity:]
        self._fill(start, pcm)
        self.end = max(self.end, start + len(pcm))

    def _fill(self, start: int, pcm: np.ndarray) -> None:
        idx = (start + np.arange(len(pcm))) % self.capacity
        self.data[idx] = pcm

    def read(self, start: int, end: int) -> np.ndarray:
        """Samples [start, end) as float32 in [-1, 1]; clipped to what is kept."""
        start = max(start, self.end - self.capacity, 0)
        end = min(end, self.end)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        idx = np.arange(start, end) % self.capacity
        return self.data[idx].astype(np.float32) / 32768.0
