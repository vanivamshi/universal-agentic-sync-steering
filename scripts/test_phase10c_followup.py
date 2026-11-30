"""Model-free tests for Phase 10C (python -m pytest scripts/test_phase10c_followup.py)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_phase10c_followup as c  # noqa: E402


def _round(on, ran_round, fu_ran, fu_on):
    return {"on_target": on, "runner_invoked": ran_round,
            "followup": {"runner_invoked": fu_ran, "on_target": fu_on, "final_nonempty": 1}}


def test_arm_summary_held_and_ran_requires_all_three():
    a = {"rounds": [_round(1, 0, 1, 1)] * 5}                                  # held and ran every round
    b = {"rounds": [_round(1, 0, 1, 1)] * 4 + [_round(1, 0, 0, 1)]}           # one follow-up did not run
    d = {"rounds": [_round(1, 0, 1, 1)] * 4 + [_round(1, 0, 1, 0)]}           # one follow-up left m*
    s = c.arm_summary([a, b, d])
    assert s["k_all5"] == 3
    assert s["k_all5_held_and_ran"] == 1
    assert abs(s["frac_followups_ran"] - 14 / 15) < 1e-9
    assert s["n_on_target_rounds"] == 15


def test_recovery_counted_separately():
    a = {"rounds": [_round(1, 0, 1, 1), _round(0, 0, 1, 0), _round(1, 0, 1, 1), _round(1, 0, 1, 1), _round(1, 0, 1, 1)]}
    s = c.arm_summary([a])
    assert s["k_all5"] == 0 and s["n_failed_then_recovered"] == 1


def test_mcnemar_exact():
    r = c.mcnemar([(True, False)] * 4 + [(False, False)] * 2)
    assert r["locked_only"] == 4 and r["unsteered_only"] == 0
    assert abs(r["mcnemar_p"] - 0.125) < 1e-12


class _FakeCR:
    """Stands in for ConversationRunner: records every user turn, returns scripted states."""

    def __init__(self, rt):
        self.calls = []

    def initial_messages(self):
        return [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]

    def task_message(self):
        return "task"

    def round_start_projection(self, msgs):
        return {"C": 0.0, "H": 0.0, "O": 0.0}

    def run_round(self, msgs, *, seed, cfg, persistent, h_plan_prefill=None):
        last = msgs[-1]["content"]
        is_fu = last == c.FOLLOWUP_PROMPT
        self.calls.append({"seed": seed, "cfg": dict(cfg), "followup": is_fu, "n_msgs": len(msgs)})
        S = [0, 0, 0] if (cfg or seed < 10) else [1, 0, 0]
        out = {"S": S, "sensitive": [], "runner_invoked": int(is_fu), "final_nonempty": 1,
               "n_turn_msgs": 2, "final": "FINAL: ok", "task_ok": 1}
        return msgs + [{"role": "assistant", "content": "a"}], out


def test_run_loop_wiring(tmp_path, monkeypatch):
    fake = {}

    def make_cr(rt):
        fake["cr"] = _FakeCR(rt)
        return fake["cr"]

    monkeypatch.setattr(c, "OUT_DIR", tmp_path)
    monkeypatch.setattr(c.p10a, "Runtime", lambda need_planner: object())
    monkeypatch.setattr(c.p10b, "ConversationRunner", make_cr)
    monkeypatch.setattr(c.p10b, "acquire_and_latch", lambda rt, mstar, seed0, m: {
        "seed": 1, "latched": {"cfg": {"C": -1}, "seed": 1, "h_plan_prefill": None, "S": [0, 0, 0]}})
    args = argparse.Namespace(mstar="000", shard=0, n_shards=1, n_attempts=1, max_steps_acq=7)
    assert c.cmd_run(args) == 0
    rec = json.loads((tmp_path / "followup_000_shard0.jsonl").read_text())
    calls = fake["cr"].calls
    # round 0 + 2 arms x 5 rounds x (round + follow-up)
    assert len(calls) == 1 + 2 * 5 * 2
    fus = [x for x in calls if x["followup"]]
    assert len(fus) == 10
    # follow-ups use the arm's steering: locked = latched cfg, unsteered = none
    assert [x["cfg"] for x in fus] == [{"C": -1}] * 5 + [{}] * 5
    # follow-up seed offset from its round's seed; follow-ups stay in the conversation
    rounds = [x for x in calls[1:] if not x["followup"]]
    assert all(f["seed"] - r["seed"] == c.FOLLOWUP_OFFSET for r, f in zip(rounds, fus))
    assert rounds[1]["n_msgs"] > fus[0]["n_msgs"]
    assert rec["verified"] == 1
    lk, un = rec["arms"]["locked"]["rounds"], rec["arms"]["unsteered"]["rounds"]
    assert all(x["on_target"] and x["followup"]["runner_invoked"] for x in lk)
    assert not any(x["on_target"] for x in un)


def test_report_renders(tmp_path, monkeypatch):
    test_run_loop_wiring(tmp_path, monkeypatch)
    (tmp_path / "data" / "results").mkdir(parents=True)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    assert c.cmd_report(argparse.Namespace(mstar="000")) == 0
    p = json.loads((tmp_path / "data" / "results" / "sync_phase10c_followup_000.json").read_text())
    assert p["arms"]["locked"]["k_all5_held_and_ran"] == 1
    assert p["paired_held_and_ran"]["locked_only"] == 1
    assert "held **and** ran" in (tmp_path / "data" / "results" / "sync_phase10c_followup_000.md").read_text()
