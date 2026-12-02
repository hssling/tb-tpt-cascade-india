import shutil

import pytest

import run_all


def test_gate_accepts_plan_and_crlf_copy(tmp_path):
    p = tmp_path / "plan.md"
    p.write_bytes(run_all.PLAN.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert run_all.check_plan(p) == run_all.check_plan(run_all.PLAN)


def test_gate_refuses_changed_plan(tmp_path):
    p = tmp_path / "plan.md"
    shutil.copy(run_all.PLAN, p)
    p.write_bytes(p.read_bytes() + b"\nedit\n")
    with pytest.raises(SystemExit, match="does not match"):
        run_all.check_plan(p)


def test_amendment_gate(tmp_path):
    a = tmp_path / "ANALYSIS_PLAN_AMENDMENT_1.md"
    shutil.copy(run_all.ROOT / "ANALYSIS_PLAN_AMENDMENT_1.md", a)
    shutil.copy(run_all.ROOT / "ANALYSIS_PLAN_AMENDMENT_1.sha256", tmp_path / "ANALYSIS_PLAN_AMENDMENT_1.sha256")
    assert len(run_all.check_amendments(tmp_path)) == 1
    a.write_bytes(a.read_bytes() + b"\nedit\n")
    with pytest.raises(SystemExit, match="does not match"):
        run_all.check_amendments(tmp_path)
    (tmp_path / "ANALYSIS_PLAN_AMENDMENT_1.sha256").unlink()
    with pytest.raises(SystemExit, match="no fingerprint"):
        run_all.check_amendments(tmp_path)
