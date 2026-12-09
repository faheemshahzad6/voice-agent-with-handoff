"""Compare the tool call the agent made with the one it should have made."""

from __future__ import annotations

import re

from .turns import TRANSFER


def norm_time(value: str) -> str | None:
    v = str(value).strip().lower().replace(".", ":")
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a m|p m)?", v)
    if not m:
        return None
    h, mins, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(" ", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mins:02d}"


def norm_ref(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def args_match(expected: dict, got: dict) -> bool:
    for k, v in expected.items():
        if k == "reason":
            continue  # the handoff is judged on whether it happened; the reason is reported apart
        g = got.get(k)
        if g is None:
            return False
        if k == "time":
            if norm_time(g) != v:
                return False
        elif k == "booking_reference":
            if norm_ref(g) != v:
                return False
        elif str(g).strip().lower() != v:
            return False
    return True


def score(turn: dict, name: str | None, args: dict) -> dict:
    exp = turn["expect"]
    return {
        "action_right": name == exp,
        "call_right": name == exp and (exp is None or args_match(turn["args"], args)),
        "should_transfer": exp == TRANSFER,
        "transferred": name == TRANSFER,
        "reason_right": exp == TRANSFER and name == TRANSFER and args.get("reason") == turn["args"]["reason"],
    }
