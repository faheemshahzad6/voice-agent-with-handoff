"""Write the results tables in README.md from results/eval.json."""

import json
import re
from pathlib import Path

from voice_agent_with_handoff.scoring import norm_ref, norm_time
from voice_agent_with_handoff.turns import MOVE

ROOT = Path(__file__).resolve().parents[1]


def label(cond: str) -> str:
    if cond == "text":
        return "Script text, no speech recognition"
    model, kind = cond.split(", ")
    return f"Whisper {model}, {'clean audio' if kind == 'clean' else 'telephone-like audio'}"


def move_misses(records: list[dict], cond: str) -> tuple[int, int, int]:
    """Of the move turns in one condition: how many had a wrong booking reference, and how many a wrong time."""
    moves = [r for r in records if r["condition"] == cond and r["expect"] == MOVE]
    ref = sum(r["tool"] == MOVE and norm_ref(r["args"].get("booking_reference", ""))
              != r["expect_args"]["booking_reference"] for r in moves)
    time = sum(r["tool"] == MOVE and norm_time(r["args"].get("time", "")) != r["expect_args"]["time"] for r in moves)
    return len(moves), ref, time


def tables(d: dict) -> str:
    s = d["summary"]
    rows = [("| Input to the agent | Word error rate | Turns handled right | Tool called with the right "
             "arguments | Handed to a person when it should | Handed over when it should not |"),
            "|---|---|---|---|---|---|"]
    for c, x in s.items():
        wer = "none" if c == "text" else f"{100 * x['wer']:.1f}%"
        rows.append(f"| {label(c)} | {wer} | {x['all_right']} of {x['turns']} | {x['tool_call_right']} of "
                    f"{x['tool_turns']} | {x['transferred_when_needed']} of {x['transfer_turns']} | "
                    f"{x['transferred_wrongly']} of {x['other_turns']} |")
    rows += ["", "| Input to the agent | Move requests | Booking reference wrong | Time wrong |", "|---|---|---|---|"]
    for c in s:
        n, ref, time = move_misses(d["records"], c)
        rows.append(f"| {label(c)} | {n} | {ref} | {time} |")
    rows += ["", ("| Input to the agent | Speech recognition | Model decides | Model words the reply | "
                  "First sentence of speech | End of caller turn to first agent audio |"),
             "|---|---|---|---|---|---|"]
    for c, x in s.items():
        cells = [f"{x[k]['median']:.2f} s (90th: {x[k]['p90']:.2f} s)"
                 for k in ("asr_s", "llm_decide_s", "llm_reply_s", "tts_first_s", "first_audio_s")]
        rows.append(f"| {label(c)} | " + " | ".join(cells) + " |")
    m = d["meta"]
    rows += ["", (f"Median and 90th percentile over {m['turns']} turns, one run, {m['hardware']}. The agent's own "
                  f"voice, read back by Whisper small.en, gave a word error rate of "
                  f"{100 * m['agent_voice_wer_small_en']:.1f}%.")]
    return "\n".join(rows)


def main():
    d = json.loads((ROOT / "results/eval.json").read_text())
    t = tables(d)
    readme = (ROOT / "README.md").read_text()
    readme = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                    f"<!-- results:start -->\n{t}\n<!-- results:end -->", readme, flags=re.DOTALL)
    (ROOT / "README.md").write_text(readme)
    print(t)


if __name__ == "__main__":
    main()
