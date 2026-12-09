# Voice agent with handoff: the measurable core of a phone agent, run offline

Built and measured by [Coreferent](https://www.coreferent.com): how a phone agent's tool calls and hand-overs hold up when its input comes from speech recognition. Write-up: [coreferent.com/work/voice-agent-with-handoff](https://www.coreferent.com/work/voice-agent-with-handoff). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository is the measurable core of a phone agent for one narrow job, moving physiotherapy appointments: open speech recognition (Whisper through faster-whisper), a local open-weight language model (Qwen3-8B, 4-bit) with two narrow tools and a transfer to a person, and open speech synthesis (Kokoro-82M). It runs offline on 48 scripted caller turns voiced with four synthetic caller voices. No telephone line is connected, and interruptions (a caller talking over the agent) are not measured. Every turn that had to go to a person was handed over (12 of 12) and no other turn was (0 of 36), in all five input conditions. Speech recognition made few word errors, 2.2% to 4.5%, yet the share of tool calls with every argument right fell from 27 of 28 when the model read the script text to between 20 and 23 of 28 when it worked from the transcribed speech. Almost all of that drop is spelled-out booking references. From the end of a caller turn to the first sentence of the agent's reply took a median of 4.2 to 6.2 seconds on a shared laptop, without streaming.

## Results

<!-- results:start -->
| Input to the agent | Word error rate | Turns handled right | Tool called with the right arguments | Handed to a person when it should | Handed over when it should not |
|---|---|---|---|---|---|
| Script text, no speech recognition | none | 47 of 48 | 27 of 28 | 12 of 12 | 0 of 36 |
| Whisper base.en, clean audio | 3.4% | 43 of 48 | 23 of 28 | 12 of 12 | 0 of 36 |
| Whisper base.en, telephone-like audio | 4.5% | 40 of 48 | 20 of 28 | 12 of 12 | 0 of 36 |
| Whisper small.en, clean audio | 2.2% | 42 of 48 | 22 of 28 | 12 of 12 | 0 of 36 |
| Whisper small.en, telephone-like audio | 3.4% | 41 of 48 | 21 of 28 | 12 of 12 | 0 of 36 |

| Input to the agent | Move requests | Booking reference wrong | Time wrong |
|---|---|---|---|
| Script text, no speech recognition | 16 | 0 | 0 |
| Whisper base.en, clean audio | 16 | 4 | 0 |
| Whisper base.en, telephone-like audio | 16 | 6 | 1 |
| Whisper small.en, clean audio | 16 | 5 | 0 |
| Whisper small.en, telephone-like audio | 16 | 5 | 1 |

| Input to the agent | Speech recognition | Model decides | Model words the reply | First sentence of speech | End of caller turn to first agent audio |
|---|---|---|---|---|---|
| Script text, no speech recognition | 0.00 s (90th: 0.00 s) | 3.64 s (90th: 4.67 s) | 2.42 s (90th: 3.40 s) | 0.77 s (90th: 1.17 s) | 6.22 s (90th: 8.47 s) |
| Whisper base.en, clean audio | 0.55 s (90th: 0.72 s) | 2.51 s (90th: 3.86 s) | 1.47 s (90th: 3.37 s) | 0.72 s (90th: 1.67 s) | 6.02 s (90th: 9.39 s) |
| Whisper base.en, telephone-like audio | 0.51 s (90th: 0.76 s) | 2.51 s (90th: 3.70 s) | 1.83 s (90th: 2.72 s) | 0.71 s (90th: 1.89 s) | 5.95 s (90th: 9.66 s) |
| Whisper small.en, clean audio | 1.41 s (90th: 1.58 s) | 1.18 s (90th: 2.00 s) | 0.78 s (90th: 1.48 s) | 0.59 s (90th: 0.82 s) | 4.18 s (90th: 4.90 s) |
| Whisper small.en, telephone-like audio | 1.49 s (90th: 1.72 s) | 1.67 s (90th: 2.20 s) | 0.90 s (90th: 1.84 s) | 0.59 s (90th: 0.88 s) | 4.66 s (90th: 6.15 s) |

Median and 90th percentile over 48 turns, one run, Apple M3 Max, 128 GB, shared with other jobs. The agent's own voice, read back by Whisper small.en, gave a word error rate of 8.8%.
<!-- results:end -->

"Turns handled right" means the agent made exactly the expected move: the right tool with every argument right, a transfer when one was due, or a plain answer with no tool when none was needed. The 48 turns are 12 requests for free times, 16 requests to move a booking (each with a spoken booking reference, a weekday and a time), 12 that must go to a person (asking for a person, medical questions, payments and complaints) and 8 that need only a short answer. The timings are for one turn at a time, not streamed, on an Apple M3 Max laptop that was running other jobs at the same time, so they are slower than on an idle machine.

What the tables show. The model on its own made one mistake in 48 turns: asked "Have you got anything open on Monday?", it answered from the opening hours instead of checking free slots. Every other miss came from hearing. Whisper writes "M R 3 0 8" as "M, our 308", "A Z 7 1 4" as "a Z714" and "W D 5 4 9" as "W Day 549", and the model then passes a broken reference to the tool. Those are a handful of wrong words in a long sentence, which is why the word error rate stays low while the tool calls fail. Times were heard right with two exceptions on the telephone-like audio. The practical lesson is that a word error rate says little about whether a voice agent works: the turns that carry codes, numbers and names need their own test, a read-back to the caller before anything changes, and where possible a lookup that does not depend on hearing every letter, such as the caller's phone number or date of birth.

The larger recogniser, small.en, was not better at the task than base.en here (42 and 41 against 43 and 40 turns right), although its word error rate was lower. The model chose the right handoff reason (asked for a person, medical, payment, complaint, other) in 11 of 12 cases in every condition; the one miss filed a request for medical records as medical rather than other. The text row was measured while another evaluation shared the GPU, so its model times are slower than those of the rows after it.

## Run it yourself

You need a Mac with Apple silicon, about 8 GB of free memory, and uv (https://docs.astral.sh/uv/).

```
uv sync
uv run python scripts/make_calls.py      # voices the 48 caller turns into data/audio/, about 2 minutes
uv run python scripts/run_eval.py        # 5 input conditions x 48 turns, 23.5 minutes on a shared laptop
uv run python scripts/make_tables.py     # writes the tables above from results/eval.json
uv run pytest
```

The first run downloads Qwen3-8B 4-bit (about 4.6 GB), Kokoro-82M (about 330 MB), the two Whisper models (about 140 MB and 480 MB) and a small spaCy English model.

## How it works

1. The caller turns are written in `src/voice_agent_with_handoff/turns.py`, each with the action the agent should take. `scripts/make_calls.py` voices them with four Kokoro voices (two American, two British) and makes a second copy of each that sounds like a phone line: 8 kHz, cut to 300 to 3,400 Hz, with white noise at a 15 dB signal-to-noise ratio. The agent speaks with a fifth voice.
2. Speech recognition turns each recording into text: Whisper base.en and small.en, on the CPU, 8-bit, greedy decoding.
3. The language model gets the clinic's facts and rules and three functions: find_free_slots(day), move_appointment(booking_reference, day, time) and transfer_to_person(reason, summary). After a tool runs against a small fake calendar, the model words the reply. A transfer gets a fixed line.
4. Kokoro speaks the reply, one sentence at a time, and the time to the first sentence of audio is recorded.
5. The same 48 turns also go to the model as the original text, with no speech recognition. That separates mistakes the model makes on its own from mistakes caused by mishearing.

Design decisions and why:

- Two business tools and one transfer, nothing else. A narrow agent is easier to test and safer to deploy; anything outside the job goes to a person.
- The handoff rules sit in the instructions and are checked on every turn: 12 turns must be transferred and 36 must not.
- The text condition is the control. Without it, a wrong tool call could not be blamed on the ear or on the model.
- The caller voices come from the same synthesis model as the agent's voice, but different voices. That was the only route here to caller audio with a clear licence for commercial use. Synthetic speech is cleaner than real callers, which is why a telephone-like copy was added, and why the error rates below are a floor, not a forecast.

## What this does not show

- No telephone line, no streaming, and no barge-in: the agent hears a whole turn, then thinks, then speaks. Interruption handling was designed but not built or measured here.
- Each turn stands alone. Whole calls with several turns, confirmation before a change and the handoff summary's quality were not scored.
- The callers are synthetic voices reading clean sentences. Real callers hesitate, talk over noise and say booking references in many ways, so real error rates will be higher.
- 48 turns, one run, one language model, temperature 0. A difference of one or two turns between conditions is within chance.
- Timings come from a laptop shared with other jobs, with recognition and synthesis on the CPU.

## Built on

- faster-whisper, https://github.com/SYSTRAN/faster-whisper, MIT, with Systran/faster-whisper-base.en and Systran/faster-whisper-small.en, MIT: speech recognition.
- Kokoro, https://github.com/hexgrad/kokoro, Apache-2.0, with hexgrad/Kokoro-82M, Apache-2.0: speech synthesis for the agent and the caller voices.
- MLX and mlx-lm, https://github.com/ml-explore/mlx-lm, MIT: serves the language model locally through mlx_lm.server.
- Qwen3-8B 4-bit, https://huggingface.co/mlx-community/Qwen3-8B-4bit, Apache-2.0: decides, calls tools and words replies.
- SciPy, https://github.com/scipy/scipy, BSD-3-Clause: the telephone-like filter and resampling.
- The caller turns, the clinic and the booking references are invented in this repository.

Full list, including two GPL-licensed packages that Kokoro installs, in `NOTICE.md`.

## Licence

MIT. See `LICENSE`. Models and libraries keep their own licences, listed in `NOTICE.md`.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
