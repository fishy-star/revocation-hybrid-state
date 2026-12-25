import pytest

from revoke.data import kept_revocations


def _data(*flags):
    return {"revocations": [{"id": f"R{i}", "fails_in_context": f} for i, f in enumerate(flags)]}


def test_kept_revocations_excludes_failures():
    assert [r["id"] for r in kept_revocations(_data(True, False, False, True))] == ["R1", "R2"]


def test_kept_revocations_refuses_unscreened():
    with pytest.raises(AssertionError):
        kept_revocations(_data(True, None, False))
