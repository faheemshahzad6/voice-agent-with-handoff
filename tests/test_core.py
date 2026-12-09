import numpy as np

from voice_agent_with_handoff import agent, scoring
from voice_agent_with_handoff.audio import telephone
from voice_agent_with_handoff.turns import FREE, MOVE, TRANSFER, TURNS
from voice_agent_with_handoff.wer import corpus_wer, normalise


def test_normalise_reads_references_and_times_as_spoken():
    assert normalise("Booking KL472 at 3pm.") == ["booking", "k", "l", "four", "seven", "two", "at", "three", "p", "m"]
    assert normalise("K L 4 7 2") == ["k", "l", "four", "seven", "two"]
    assert normalise("eight thirty") == normalise("8 30")


def test_wer():
    assert corpus_wer(["a b c d"], ["a b c d"]) == 0
    assert corpus_wer(["a b c d"], ["a x c"]) == 0.5


def test_time_and_reference_normalising():
    assert scoring.norm_time("2:30 PM") == "14:30"
    assert scoring.norm_time("14:30") == "14:30"
    assert scoring.norm_time("9") == "09:00"
    assert scoring.norm_ref("k l-472") == "KL472"


def test_score_requires_right_tool_and_arguments():
    turn = next(t for t in TURNS if t["expect"] == MOVE)
    good = dict(turn["args"])
    assert scoring.score(turn, MOVE, good)["call_right"]
    bad = {**good, "time": "23:00"}
    assert not scoring.score(turn, MOVE, bad)["call_right"]
    assert not scoring.score(turn, FREE, good)["call_right"]
    plain = next(t for t in TURNS if t["expect"] is None)
    assert scoring.score(plain, None, {})["call_right"]
    assert scoring.score(plain, TRANSFER, {})["transferred"]


def test_turn_set_size_and_mix():
    assert len(TURNS) >= 40
    kinds = {k: sum(t["expect"] == k for t in TURNS) for k in (FREE, MOVE, TRANSFER, None)}
    assert all(v >= 8 for v in kinds.values())


def test_parse_call_with_string_arguments():
    msg = {"tool_calls": [{"function": {"name": FREE, "arguments": '{"day": "monday"}'}}]}
    assert agent.parse_call(msg) == (FREE, {"day": "monday"})
    assert agent.parse_call({"content": "hi"}) == (None, {})


def test_telephone_keeps_length_and_range():
    sr = 24000
    x = np.sin(np.linspace(0, 2000, sr)).astype(np.float32)
    y = telephone(x, sr, 15.0, seed=0)
    assert abs(len(y) - 16000) <= 2 and np.abs(y).max() <= 1.0
