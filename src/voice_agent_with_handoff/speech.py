"""Speech recognition with faster-whisper and speech synthesis with Kokoro, both timed."""

from __future__ import annotations

import time

import numpy as np

KOKORO_REPO = "hexgrad/Kokoro-82M"
SR_TTS = 24000


class Recogniser:
    def __init__(self, name: str):
        from faster_whisper import WhisperModel

        self.name = name
        self.model = WhisperModel(name, device="cpu", compute_type="int8")

    def __call__(self, audio16k: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(audio16k, beam_size=1, language="en", vad_filter=False)
        text = " ".join(s.text.strip() for s in segments)
        return text, time.perf_counter() - t0


class Synthesiser:
    def __init__(self):
        from kokoro import KPipeline

        self.pipe = KPipeline(lang_code="a", repo_id=KOKORO_REPO)

    def __call__(self, text: str, voice: str) -> tuple[np.ndarray, float, float]:
        """Returns the audio, the seconds to the first sentence of audio, and the seconds for all of it."""
        t0 = time.perf_counter()
        first, chunks = None, []
        for _, _, audio in self.pipe(text, voice=voice, split_pattern=r"(?<=[.!?])\s+"):
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(audio.numpy())
        total = time.perf_counter() - t0
        audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        return audio, first or total, total
