"""A run that was killed while writing must still resume from its log."""

from pathlib import Path

import pytest

from agon.backends import Completion, Request
from agon.runner import CallLog


def _request(seed: int) -> Request:
    return Request("m", "Claim: é", 8, 0.0, seed)


@pytest.mark.parametrize("cut", [1, 20, 60])
def test_half_written_last_line_is_dropped(tmp_path: Path, cut: int) -> None:
    path = tmp_path / "calls.jsonl"
    log = CallLog(path)
    for seed in (1, 2):
        log.put(_request(seed), Completion("é ANSWER: TRUE", 1, 3, False))
    path.write_bytes(path.read_bytes().rstrip(b"\r\n")[:-cut])

    resumed = CallLog(path)
    assert resumed.get(_request(1)) is not None
    assert resumed.get(_request(2)) is None
    resumed.put(_request(2), Completion("again", 1, 1, False))
    assert CallLog(path).get(_request(2)) == Completion("again", 1, 1, False)


def test_complete_record_without_newline_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    CallLog(path).put(_request(1), Completion("kept", 1, 1, False))
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))
    log = CallLog(path)
    assert log.get(_request(1)) is not None
    log.put(_request(2), Completion("next", 1, 1, False))
    assert len(CallLog(path).cache) == 2
