"""Word error rate with a small normaliser so "KL472" and "K L 4 7 2" count as the same words."""

from __future__ import annotations

import re

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(n: int) -> list[str]:
    """Words for 0 to 99, as a speaker would say a time or a small number."""
    if n < 10:
        return [DIGITS[n]]
    if n < 20:
        return [TEENS[n - 10]]
    return [TENS[n // 10]] + ([DIGITS[n % 10]] if n % 10 else [])


def normalise(text: str) -> list[str]:
    t = text.lower().replace("’", "'")
    t = re.sub(r"\b(a|p)\.m\.", r"\1 m", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    words = []
    for w in t.split():
        if re.fullmatch(r"[a-z]{1,3}\d+", w) or re.fullmatch(r"\d+[a-z]{1,2}", w):  # KL472, 3pm
            parts = list(re.sub(r"\d", lambda m: " " + m.group() + " ", w).replace(" ", ""))
        elif w.isdigit() and len(w) <= 2:
            words.extend(number_words(int(w)))
            continue
        elif w.isdigit():
            parts = list(w)  # long numbers such as references are read digit by digit
        else:
            parts = [w]
        for p in parts:
            words.append(DIGITS[int(p)] if p.isdigit() else p)
    return [w.strip("'") for w in words if w.strip("'")]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def corpus_wer(refs: list[str], hyps: list[str]) -> float:
    errors = words = 0
    for r, h in zip(refs, hyps, strict=True):
        rn, hn = normalise(r), normalise(h)
        errors += edit_distance(rn, hn)
        words += len(rn)
    return errors / words
