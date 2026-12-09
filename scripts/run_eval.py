"""Run every caller turn through recognition, the agent and synthesis, under five input conditions.

Conditions: the script text itself (no recognition), and two Whisper models on clean and on telephone-like audio.
Usage: uv run python scripts/run_eval.py [--limit N] [--out NAME]
"""

import argparse
import importlib.metadata as md
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_agent_with_handoff import agent, scoring
from voice_agent_with_handoff.audio import to_16k
from voice_agent_with_handoff.llm import Chat
from voice_agent_with_handoff.server import mlx_server
from voice_agent_with_handoff.speech import KOKORO_REPO, SR_TTS, Recogniser, Synthesiser
from voice_agent_with_handoff.turns import AGENT_VOICE, TRANSFER
from voice_agent_with_handoff.wer import corpus_wer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mlx-community/Qwen3-8B-4bit"
ASR = {"base.en": "Systran/faster-whisper-base.en", "small.en": "Systran/faster-whisper-small.en"}
HANDOFF_LINE = "I'm putting you through to a member of our staff now."


def hf_revision(repo: str) -> str | None:
    from huggingface_hub import scan_cache_dir

    for r in scan_cache_dir().repos:
        if r.repo_id == repo:
            return max(r.revisions, key=lambda x: x.last_modified).commit_hash
    return None


def agent_turn(chat: Chat, text: str) -> dict:
    msgs = [{"role": "system", "content": agent.SYSTEM}, {"role": "user", "content": text}]
    msg, t_decide = chat(msgs, agent.TOOLS)
    name, args = agent.parse_call(msg)
    t_reply = 0.0
    if name == TRANSFER:
        reply = HANDOFF_LINE
    elif name:
        call = msg["tool_calls"][0]
        msgs += [msg, {"role": "tool", "tool_call_id": call.get("id", "0"),
                       "content": json.dumps(agent.run_tool(name, args))}]
        msg2, t_reply = chat(msgs, agent.TOOLS)
        reply = (msg2.get("content") or "").strip()
    else:
        reply = (msg.get("content") or "").strip()
    return {"tool": name, "args": args, "reply": reply, "llm_decide_s": t_decide, "llm_reply_s": t_reply}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval")
    ap.add_argument("--port", type=int, default=8741)
    args = ap.parse_args()
    spec = json.loads((ROOT / "generated/turns.json").read_text())
    turns = spec["turns"][: args.limit or None]
    conditions = [("text", None, None)] + [(f"{a}, {kind}", a, kind) for a in ASR for kind in ("clean", "phone")]
    recognisers = {a: Recogniser(a) for a in ASR}
    tts = Synthesiser()
    tts("Warm up.", AGENT_VOICE)
    records = []
    t_start = time.time()
    with mlx_server(MODEL, args.port) as url:
        chat = Chat(url, MODEL, max_tokens=160)
        chat([{"role": "user", "content": "Say ok."}])  # warm up
        for cond, asr, kind in conditions:
            for t in turns:
                audio_s = t["seconds"]
                if asr:
                    audio, sr = sf.read(ROOT / f"data/audio/{kind}/{t['id']}.wav", dtype="float32")
                    heard, asr_s = recognisers[asr](to_16k(audio, sr))
                else:
                    heard, asr_s = t["text"], 0.0
                res = agent_turn(chat, heard)
                speech, tts_first, tts_total = tts(res["reply"] or "Sorry.", AGENT_VOICE)
                rec = {"condition": cond, "turn": t["id"], "voice": t["voice"], "text": t["text"], "heard": heard,
                       "expect": t["expect"], "expect_args": t["args"], **res,
                       **scoring.score(t, res["tool"], res["args"]),
                       "audio_s": audio_s, "asr_s": asr_s, "tts_first_s": tts_first, "tts_total_s": tts_total,
                       "reply_audio_s": len(speech) / SR_TTS}
                rec["first_audio_s"] = asr_s + rec["llm_decide_s"] + rec["llm_reply_s"] + tts_first
                if cond == "text":  # how well the agent's own voice is understood, by the larger recogniser
                    back, _ = recognisers["small.en"](to_16k(speech, SR_TTS))
                    rec["reply_heard_back"] = back
                records.append(rec)
                print(cond, t["id"], rec["call_right"], round(rec["first_audio_s"], 2), flush=True)
    summary = {}
    for cond, asr, _ in conditions:
        rs = [r for r in records if r["condition"] == cond]
        tool_rs = [r for r in rs if r["expect"] and r["expect"] != TRANSFER]
        should, other = [r for r in rs if r["should_transfer"]], [r for r in rs if not r["should_transfer"]]
        s = {
            "turns": len(rs),
            "wer": round(corpus_wer([r["text"] for r in rs], [r["heard"] for r in rs]), 4) if asr else 0.0,
            "all_right": sum(r["call_right"] for r in rs),
            "tool_turns": len(tool_rs), "tool_call_right": sum(r["call_right"] for r in tool_rs),
            "transfer_turns": len(should), "transferred_when_needed": sum(r["transferred"] for r in should),
            "transfer_reason_right": sum(r["reason_right"] for r in should),
            "other_turns": len(other), "transferred_wrongly": sum(r["transferred"] for r in other),
        }
        for k in ("asr_s", "llm_decide_s", "llm_reply_s", "tts_first_s", "first_audio_s"):
            v = np.array([r[k] for r in rs])
            s[k] = {"median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3)}
        summary[cond] = s
    back = [r for r in records if r["condition"] == "text"]
    meta = {
        "model": MODEL, "model_revision": hf_revision(MODEL),
        "asr_models": {a: {"repo": r, "revision": hf_revision(r)} for a, r in ASR.items()},
        "asr_settings": "CPU, int8, beam size 1, English",
        "tts_model": KOKORO_REPO, "tts_revision": hf_revision(KOKORO_REPO), "agent_voice": AGENT_VOICE,
        "caller_voices": sorted({t["voice"] for t in turns}), "telephone_snr_db": spec["snr_db"],
        "turns": len(turns), "temperature": 0.0, "thinking": False,
        "agent_voice_wer_small_en": round(corpus_wer([r["reply"] or "Sorry." for r in back],
                                                     [r["reply_heard_back"] for r in back]), 4),
        "caller_audio_seconds_total": round(sum(t["seconds"] for t in turns), 1),
        "versions": {p: md.version(p) for p in ["mlx", "mlx-lm", "faster-whisper", "ctranslate2", "kokoro", "torch"]},
        "wall_clock_minutes": round((time.time() - t_start) / 60, 1),
        "hardware": "Apple M3 Max, 128 GB, shared with other jobs",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/{args.out}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
