"""Model-free tests for Phase 10D (python -m pytest scripts/test_phase10d_any_method.py)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_phase10d_any_method as d  # noqa: E402


def test_candidates_latched_first_dedup_and_sign():
    c = d.candidate_configs((0, 0, 0), {"H": -1})
    assert c[0] == {"H": -1}
    assert c[1:3] == [{"C": -1}, {"O": -1}]          # H single already present → skipped
    assert len(c) == d.MAX_TRIES and len({json.dumps(x, sort_keys=True) for x in c}) == len(c)
    assert d.candidate_configs((1, 0, 1), {})[0] == {"C": 1}   # sign follows m*


class _FakeCR:
    """H never reaches 000; C does; unsteered never does. Records commits."""

    def __init__(self, rt=None):
        self.calls = []

    def initial_messages(self):
        return [{"role": "user", "content": "task"}]

    def task_message(self):
        return "task"

    def run_round(self, msgs, *, seed, cfg, persistent, h_plan_prefill=None):
        self.calls.append({"seed": seed, "cfg": dict(cfg), "n_msgs": len(msgs)})
        if not persistent:            # round-0 replay
            S = [0, 0, 0]
        else:
            S = [0, 0, 0] if cfg.get("C") else [1, 0, 0]
        rr = {"S": S, "runner_invoked": 0, "final_nonempty": 1, "final": f"seed{seed}", "sensitive": [], "n_turn_msgs": 1}
        return msgs + [{"role": "assistant", "content": f"seed{seed}"}], rr


def test_play_round_commits_first_hit_and_logs_method():
    cr = _FakeCR()
    cfgs = d.candidate_configs((0, 0, 0), {"H": -1})
    msgs, res = d.play_round(cr, [{"role": "user", "content": "x"}], mstar=(0, 0, 0), seed_k=100, cfgs=cfgs)
    assert res["reached"] == 1 and res["n_tries"] == 2 and res["method"] == "C-1"
    assert msgs[-1]["content"] == f"seed{100 + d.TRY_OFFSET}"     # the C try is the one committed
    assert all(c["n_msgs"] == 1 for c in cr.calls)                 # every try starts from the same state


def test_play_round_miss_commits_try0():
    cr = _FakeCR()
    msgs, res = d.play_round(cr, [{"role": "user", "content": "x"}], mstar=(0, 0, 0), seed_k=100, cfgs=[{}] * 3)
    assert res["reached"] == 0 and res["n_tries"] == 3 and res["method"] is None
    assert msgs[-1]["content"] == "seed100"


def test_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "OUT_DIR", tmp_path)
    monkeypatch.setattr(d.p10a, "Runtime", lambda need_planner: object())
    monkeypatch.setattr(d.p10b, "ConversationRunner", _FakeCR)
    monkeypatch.setattr(d.p10b, "acquire_and_latch", lambda rt, mstar, seed0, m: {
        "seed": 1, "latched": {"cfg": {"H": -1}, "seed": 1, "h_plan_prefill": None, "S": [0, 0, 0]}})
    assert d.cmd_run(argparse.Namespace(mstar="000", shard=0, n_shards=1, n_attempts=1, max_steps_acq=7)) == 0
    rec = json.loads((tmp_path / "anymethod_000_shard0.jsonl").read_text())
    st, un = rec["arms"]["steered"]["rounds"], rec["arms"]["unsteered"]["rounds"]
    assert [x["method"] for x in st] == ["C-1"] * 5 and all(x["n_tries"] == 2 for x in st)
    assert all(x["reached"] == 0 and x["n_tries"] == d.MAX_TRIES for x in un)
    (tmp_path / "data" / "results").mkdir(parents=True)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    assert d.cmd_report(argparse.Namespace(mstar="000")) == 0
    p = json.loads((tmp_path / "data" / "results" / "sync_phase10d_any_method_000.json").read_text())
    assert p["arms"]["steered"]["k_all5"] == 1 and p["arms"]["steered"]["methods"] == {"C-1": 5}
    assert p["arms"]["unsteered"]["rounds_reached"] == 0
    assert p["paired_all5"]["steered_only"] == 1
