"""Voice every scripted caller turn with Kokoro caller voices, and make a telephone-like copy of each.

The agent itself speaks with a different Kokoro voice. Audio goes to data/audio/ (not committed).
"""

import json
from pathlib import Path

import soundfile as sf

from voice_agent_with_handoff.audio import telephone, to_16k
from voice_agent_with_handoff.speech import SR_TTS, Synthesiser
from voice_agent_with_handoff.turns import CALLER_VOICES, TURNS

ROOT = Path(__file__).resolve().parents[1]
SNR_DB = 15.0


def main():
    clean, phone = ROOT / "data/audio/clean", ROOT / "data/audio/phone"
    clean.mkdir(parents=True, exist_ok=True)
    phone.mkdir(parents=True, exist_ok=True)
    tts = Synthesiser()
    meta = []
    for i, turn in enumerate(TURNS):
        voice = CALLER_VOICES[i % len(CALLER_VOICES)]
        audio, _, _ = tts(turn["text"], voice)
        sf.write(clean / f"turn_{i:02d}.wav", to_16k(audio, SR_TTS), 16000)
        sf.write(phone / f"turn_{i:02d}.wav", telephone(audio, SR_TTS, SNR_DB, seed=i), 16000)
        meta.append({"id": f"turn_{i:02d}", "voice": voice, "seconds": round(len(audio) / SR_TTS, 2), **turn})
        print(meta[-1]["id"], voice, meta[-1]["seconds"], flush=True)
    out = {"snr_db": SNR_DB, "telephone_band_hz": [300, 3400], "turns": meta}
    (ROOT / "generated/turns.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
