# Third-party notices

This repository's own code is under the MIT licence (see `LICENSE`). It uses the following third-party
libraries and models, which keep their own licences. Licences were read on each project page, package metadata
or model card on 9 December 2026.

## Models

| Name | Licence | Link | Use |
|---|---|---|---|
| Systran/faster-whisper-small.en | MIT | https://huggingface.co/Systran/faster-whisper-small.en | Speech recognition (CTranslate2 conversion of OpenAI Whisper small.en) |
| Systran/faster-whisper-base.en | MIT | https://huggingface.co/Systran/faster-whisper-base.en | Speech recognition (CTranslate2 conversion of OpenAI Whisper base.en) |
| OpenAI Whisper (original weights) | MIT on https://github.com/openai/whisper, Apache-2.0 on the Hugging Face model cards | https://github.com/openai/whisper | Origin of the two models above |
| hexgrad/Kokoro-82M | Apache-2.0 | https://huggingface.co/hexgrad/Kokoro-82M | Speech synthesis, for the agent's voice and for the caller voices |
| Qwen3-8B, 4-bit MLX conversion (mlx-community/Qwen3-8B-4bit) | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3-8B-4bit | The language model that decides and calls tools |
| Qwen/Qwen3-8B (original weights) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-8B | Base of the conversion above |
| spaCy en_core_web_sm 3.8.0 | MIT | https://github.com/explosion/spacy-models | Used by Kokoro's English text front end |

## Libraries

| Name | Licence | Link |
|---|---|---|
| faster-whisper | MIT | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | MIT | https://github.com/OpenNMT/CTranslate2 |
| Kokoro (inference library) | Apache-2.0 | https://github.com/hexgrad/kokoro |
| misaki | Apache-2.0 | https://github.com/hexgrad/misaki |
| spaCy | MIT | https://github.com/explosion/spaCy |
| MLX | MIT | https://github.com/ml-explore/mlx |
| mlx-lm | MIT | https://github.com/ml-explore/mlx-lm |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| SciPy | BSD-3-Clause | https://github.com/scipy/scipy |
| python-soundfile | BSD-3-Clause | https://github.com/bastibe/python-soundfile |
| HTTPX | BSD-3-Clause | https://github.com/encode/httpx |
| pytest | MIT | https://github.com/pytest-dev/pytest |
| Ruff | MIT | https://github.com/astral-sh/ruff |

## Note on GPL dependencies

Installing Kokoro also installs `phonemizer-fork` (GPL-3.0 or later) and `espeakng-loader`, which loads the
eSpeak NG speech engine (GPL-3.0), as a fallback for words its own dictionary does not know. This repository does
not include, copy or modify them. Check their terms before you ship a product built on this pipeline.

## Data

The 48 caller turns are written in `src/voice_agent_with_handoff/turns.py` and voiced by `scripts/make_calls.py`
with Kokoro voices. The clinic, its address and the booking references are invented.
