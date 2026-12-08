Status: placeholder. Nothing here has been run yet.

# Voice agent with handoff

A streaming phone agent for one narrow job (appointment changes): voice activity detection, streaming speech recognition, a language model with a few tools, streaming speech synthesis, barge-in handling and a handoff to a person with a summary.

The public description of this build is at https://www.coreferent.com/work/voice-agent-with-handoff. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Pipeline in Pipecat: transport (local audio first, telephony provider later), Silero VAD, faster-whisper, LLM with tools, Kokoro TTS.
- Barge-in: when VAD detects caller speech during playback, playback stops and the assistant message in the context is truncated to the words actually played.
- Tools: find_appointment, list_free_slots, move_appointment, cancel_appointment, transfer_to_person. Write tools require an explicit spoken confirmation captured in state.
- Handoff triggers: caller asks for a person, two consecutive failed understandings, a topic on the deny list (medical, legal, payment), tool error. The transfer carries a structured summary.
- Agent says at the start that it is automated.

## Planned stages

- [ ] Local audio pipeline end to end
- [ ] Tools over a fake appointment calendar
- [ ] Barge-in truncation with tests
- [ ] Handoff triggers and summary
- [ ] Scripted test calls (text-to-speech caller) and latency logging
- [ ] Telephony transport

## Datasets

| Name | Licence | Link |
|---|---|---|
| Scripted test calls written in this repository, voiced by text to speech | MIT, as part of this repository | (generated) |

## Models

| Name | Licence | Link |
|---|---|---|
| Systran/faster-whisper-large-v3 | MIT | https://huggingface.co/Systran/faster-whisper-large-v3 |
| hexgrad/Kokoro-82M | Apache-2.0 | https://huggingface.co/hexgrad/Kokoro-82M |
| Qwen/Qwen3-8B | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-8B |

## Libraries

| Name | Licence | Link |
|---|---|---|
| Pipecat | BSD-2-Clause | https://github.com/pipecat-ai/pipecat |
| faster-whisper | MIT | https://github.com/SYSTRAN/faster-whisper |
| Silero VAD | MIT | https://github.com/snakers4/silero-vad |
| Kokoro | Apache-2.0 | https://github.com/hexgrad/kokoro |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: response latency, from the end of caller speech to the first agent audio, median and 90th percentile.
- Metric 2: stop time after a barge-in, and whether the truncated context matches what was played.
- Metric 3: task success over the scripted calls (calendar end state checked by a program) and handoff correctness on the trigger set (every trigger call transferred, no non-trigger call transferred).
- Baseline: the same components in a turn-by-turn (non-streaming) loop.
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/voice_agent_with_handoff/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
