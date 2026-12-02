"""D95: a judge batch that runs out of GPU memory is halved and retried, keeping the item order."""

import pytest
import torch

from hbench.judging.judges import HFJudge, JudgeOut


def _judge(limit):
    j = HFJudge.__new__(HFJudge)  # no model: only the batching logic is exercised
    j.name = "fake"
    calls = []

    def chunk(items):
        calls.append(len(items))
        if len(items) > limit:
            raise torch.cuda.OutOfMemoryError("fake")
        return [JudgeOut(raw=str(i)) for i in items]

    j._judge_chunk = chunk
    return j, calls


def test_oom_batch_is_split_in_order():
    j, calls = _judge(limit=3)
    j.cfg = type("C", (), {"batch_size": 8})()
    out = j.judge(list(range(10)), attempt=0)
    assert [o.raw for o in out] == [str(i) for i in range(10)]
    assert max(c for c in calls if c <= 3) <= 3 and calls[0] == 8


def test_oom_on_single_item_raises():
    j, _ = _judge(limit=0)
    j.cfg = type("C", (), {"batch_size": 4})()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        j.judge([1, 2], attempt=0)
