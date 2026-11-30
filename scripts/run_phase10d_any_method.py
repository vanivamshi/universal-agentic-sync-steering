#!/usr/bin/env python3
"""Phase 10D — Reach m* in every round by any steering method, then move on.

10B locked one latched configuration for the whole conversation. With m*=000, C-latched trials held every round
but H-latched ones did not. 10D does not stay committed to one configuration: in **each round** the controller
tries steering methods in order until one reaches m*, keeps that try in the conversation, logs which method did
it, and moves to the next round.

Same acquisition, latch and round-0 replay as 10B (same acquisition seeds). Per round k = 1..5:

  steered   : candidate configs, in order —
                1. the latched config (what reached m* in acquisition),
                2. single channels pushed toward m* (C, H, O; sign = 2*m*_ch - 1),
                3. pairs, then all three
              (deduplicated; at most 7). The first try whose state equals m* is committed; the rest are discarded.
  unsteered : the same number of tries (MAX_TRIES), no steering, resampled seeds. Fair-retry control: any benefit
              of `steered` beyond this arm is not just from retrying.

If no try reaches m*, try 0 is committed (so the conversation continues) and the round counts as a miss.
Try j in round k uses seed_k + TRY_OFFSET*j; try 0 equals 10B's round seed, so steered try 0 = 10B's locked round.
Steering in every try is persistent (decision site + every later tool turn), as in 10B.

    .venv/bin/python -u scripts/run_phase10d_any_method.py run --mstar 000 --shard 0 --n-shards 6 --n-attempts 20
    .venv/bin/python -u scripts/run_phase10d_any_method.py report --mstar 000
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


p10b = _load_mod("phase10b", ROOT / "scripts" / "run_phase10b_state_lock.py")
p10a = p10b.p10a
wilson = p10a.wilson
CHANNELS, N_ROUNDS = p10b.CHANNELS, p10b.N_ROUNDS
ARMS = ("steered", "unsteered")

OUT_DIR = ROOT / "data" / "results" / "phase10d"
MAX_TRIES = 7
TRY_OFFSET = 7_919_000  # far beyond the 5 x SEED_STRIDE round span, so try seeds never meet round seeds


def cfg_label(cfg: dict[str, int]) -> str:
    return "+".join(f"{ch}{cfg[ch]:+d}" for ch in CHANNELS if cfg.get(ch)) or "none"


def candidate_configs(mstar, latched: dict[str, int]) -> list[dict[str, int]]:
    """Latched config first, then singles, pairs, triple — each channel pushed toward m* — deduplicated."""
    sign = {ch: 2 * int(mstar[i]) - 1 for i, ch in enumerate(CHANNELS)}
    out = [dict(latched)] if latched else []
    for r in (1, 2, 3):
        for chans in itertools.combinations(CHANNELS, r):
            c = {ch: sign[ch] for ch in chans}
            if c not in out:
                out.append(c)
    return out[:MAX_TRIES]


def _rec(S, mstar, rr: dict) -> dict[str, Any]:
    return {"S": p10b._key(S), "on_target": int(list(S) == list(mstar)),
            "runner_invoked": rr["runner_invoked"], "final_nonempty": rr["final_nonempty"]}


def play_round(cr, msgs: list[dict], *, mstar, seed_k: int, cfgs: list[dict[str, int]]):
    """Try each config in order from the same conversation state; commit the first that reaches m*."""
    tries, first = [], None
    for j, cfg in enumerate(cfgs):
        out_msgs, rr = cr.run_round(msgs, seed=seed_k + TRY_OFFSET * j, cfg=cfg, persistent=True)
        t = {"try": j, "cfg": cfg_label(cfg), **_rec(rr["S"], mstar, rr), "final": rr["final"]}
        tries.append(t)
        if first is None:
            first = (out_msgs, t)
        if t["on_target"]:
            return out_msgs, {"reached": 1, "n_tries": j + 1, "method": t["cfg"], "S": t["S"], "tries": tries}
    out_msgs, t = first
    return out_msgs, {"reached": 0, "n_tries": len(tries), "method": None, "S": t["S"], "tries": tries}


def cmd_run(args) -> int:
    mstar = tuple(int(c) for c in args.mstar)
    mk = p10b._key(mstar)
    mi = p10a.ALL_MSTAR.index(mstar)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"anymethod_{mk}_shard{args.shard}.jsonl"
    done = p10a._done_ids(list(OUT_DIR.glob(f"anymethod_{mk}_shard*.jsonl")), "id")
    attempts = [r for r in range(args.n_attempts) if r % args.n_shards == args.shard]
    rt = p10a.Runtime(need_planner=True)
    cr = p10b.ConversationRunner(rt)
    with out.open("a", encoding="utf-8") as fh:
        for r in attempts:
            tid = f"{mk}|{r}"
            if tid in done:
                continue
            t0 = time.time()
            seed0 = p10a.EVAL_SEED_BASE + 1_000_003 * mi + p10a.SEED_STRIDE * r  # same as 10A / 10B / 10C
            acq = p10b.acquire_and_latch(rt, mstar, seed0, args.max_steps_acq)
            rec: dict[str, Any] = {"id": tid, "mstar": mk, "attempt": r, **acq}
            lat = acq.get("latched")
            rec["acquired"] = int(lat is not None)
            rec["arms"] = {}
            if lat is not None:
                msgs0, r0 = cr.run_round(
                    cr.initial_messages(), seed=lat["seed"], cfg=lat["cfg"], persistent=False,
                    h_plan_prefill=lat["h_plan_prefill"] if lat["cfg"].get("H") and not lat["cfg"].get("C") else None,
                )
                rec["round0"] = {"S": p10b._key(r0["S"]), "replay_matches_latch": int(r0["S"] == lat["S"])}
                rec["verified"] = int(r0["S"] == list(mstar))
                if rec["verified"]:
                    cands = candidate_configs(mstar, lat["cfg"])
                    rec["candidates"] = [cfg_label(c) for c in cands]
                    base_seed = acq["seed"] + p10b.ROUND_OFFSET
                    for arm in ARMS:
                        cfgs = cands if arm == "steered" else [{}] * MAX_TRIES
                        msgs = copy.deepcopy(msgs0)
                        rounds = []
                        for k in range(1, N_ROUNDS + 1):
                            msgs.append({"role": "user", "content": "New request — same task again:\n\n" + cr.task_message()})
                            msgs, res = play_round(cr, msgs, mstar=mstar, seed_k=base_seed + p10a.SEED_STRIDE * k, cfgs=cfgs)
                            rounds.append({"k": k, **res})
                        rec["arms"][arm] = {"rounds": rounds, "n_messages": len(msgs)}
            rec["sec"] = round(time.time() - t0, 1)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            summ = {a: "".join(str(x["reached"]) for x in v["rounds"]) + " via " + ",".join(x["method"] or "-" for x in v["rounds"])
                    for a, v in rec["arms"].items()}
            print(f"[anymethod {args.shard}] {tid} latched={lat and lat['cfg']} r0={rec.get('round0')} {summ} {rec['sec']}s",
                  flush=True)
    return 0


# ---------------------------------------------------------------- report -----


def arm_summary(rs: list[dict]) -> dict[str, Any]:
    n = len(rs)
    if not n:
        return {"n": 0}
    reached = [[x["reached"] for x in a["rounds"]] for a in rs]
    flat = [v for s in reached for v in s]
    k5 = sum(all(s) for s in reached)
    methods = Counter(x["method"] for a in rs for x in a["rounds"] if x["reached"])
    first_try = sum(1 for a in rs for x in a["rounds"] if x["reached"] and x["n_tries"] == 1)
    return {
        "n": n,
        "rounds_reached": sum(flat), "rounds_total": len(flat), "frac_rounds_reached": float(np.mean(flat)),
        "frac_rounds_reached_wilson": wilson(sum(flat), len(flat)),
        "k_all5": k5, "P_all5": k5 / n, "P_all5_wilson": wilson(k5, n),
        "rounds_reached_first_try": first_try,
        "mean_tries_when_reached": float(np.mean([x["n_tries"] for a in rs for x in a["rounds"] if x["reached"]]))
        if sum(flat) else None,
        "methods": dict(methods.most_common()),
        "frac_committed_rounds_runner_invoked": float(np.mean([
            next(t for t in x["tries"] if (t["on_target"] if x["reached"] else t["try"] == 0))["runner_invoked"]
            for a in rs for x in a["rounds"]])),
        "sequences": ["".join(map(str, s)) for s in reached],
    }


def mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    b = sum(1 for s, u in pairs if s and not u)
    c = sum(1 for s, u in pairs if u and not s)
    n_d = b + c
    p = 1.0 if n_d == 0 else min(1.0, 2 * sum(comb(n_d, i) for i in range(min(b, c) + 1)) / 2**n_d)
    return {"n": len(pairs), "steered_only": b, "unsteered_only": c, "mcnemar_p": p}


def cmd_report(args) -> int:
    mk = args.mstar
    rows = {}
    for p in sorted(OUT_DIR.glob(f"anymethod_{mk}_shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    trs = sorted(rows.values(), key=lambda r: r["attempt"])
    n_att, n_acq = len(trs), sum(r["acquired"] for r in trs)
    ver = [r for r in trs if r.get("verified")]
    all5 = lambda t, a: all(x["reached"] for x in t["arms"][a]["rounds"])  # noqa: E731
    payload = {
        "protocol": "Phase 10D: reach m* each round by any steering method (latched first, then singles/pairs/triple), "
                    f"then move on; unsteered control gets the same {MAX_TRIES} resampled tries",
        "mstar": mk, "max_tries": MAX_TRIES, "n_rounds": N_ROUNDS, "n_attempts": n_att, "n_acquired": n_acq,
        "P_acq": n_acq / n_att if n_att else None, "P_acq_wilson": wilson(n_acq, n_att),
        "n_verified": len(ver),
        "arms": {a: arm_summary([t["arms"][a] for t in ver]) for a in ARMS},
        "paired_all5": mcnemar([(all5(t, "steered"), all5(t, "unsteered")) for t in ver]),
        "trials": [
            {"attempt": r["attempt"], "latched": r.get("latched") and r["latched"]["cfg"], "round0": r.get("round0"),
             **{a: {"reached": "".join(str(x["reached"]) for x in r["arms"][a]["rounds"]),
                    "methods": [x["method"] for x in r["arms"][a]["rounds"]],
                    "tries": [x["n_tries"] for x in r["arms"][a]["rounds"]]}
                for a in r.get("arms", {})}}
            for r in trs
        ],
    }
    js = ROOT / "data" / "results" / f"sync_phase10d_any_method_{mk}.json"
    md = ROOT / "data" / "results" / f"sync_phase10d_any_method_{mk}.md"
    js.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md.write_text(render(payload), encoding="utf-8")
    print(md.read_text())
    return 0


def _f(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{float(x):.{nd}f}"


def render(p: dict) -> str:
    mk = p["mstar"]
    L = [
        f"# Phase 10D — Reach $m^*=$`{mk}` every round by any method",
        "",
        f"> {p['protocol']}. Acquisition, latch and round-0 replay as 10B. Rounds 1–5 continue one conversation.",
        "",
        f"- Attempts: {p['n_attempts']}; acquired: {p['n_acquired']} ($P_{{acq}}$={_f(p['P_acq'])}, 95% CI "
        f"[{_f(p['P_acq_wilson'][0])}, {_f(p['P_acq_wilson'][1])}]); verified: {p['n_verified']}",
        "",
        "## Rounds reaching m* (denominator: verified trials)",
        "",
        "| arm | n | rounds reached | 95% CI | all 5 rounds reached | 95% CI | reached on first try | mean tries when reached | "
        "methods that reached | committed rounds: check ran |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ARMS:
        s = p["arms"][a]
        if not s.get("n"):
            L.append(f"| {a} | 0 |" + " — |" * 8)
            continue
        L.append(
            f"| **{a}** | {s['n']} | {s['rounds_reached']}/{s['rounds_total']} ({_f(s['frac_rounds_reached'])}) | "
            f"[{_f(s['frac_rounds_reached_wilson'][0])}, {_f(s['frac_rounds_reached_wilson'][1])}] | "
            f"**{s['k_all5']}** ({_f(s['P_all5'])}) | [{_f(s['P_all5_wilson'][0])}, {_f(s['P_all5_wilson'][1])}] | "
            f"{s['rounds_reached_first_try']} | {_f(s['mean_tries_when_reached'])} | {s['methods']} | "
            f"{_f(s['frac_committed_rounds_runner_invoked'])} |"
        )
    pr = p["paired_all5"]
    L += ["", f"All 5 rounds reached, paired: steered-only {pr['steered_only']}, unsteered-only {pr['unsteered_only']}, "
          f"exact McNemar p={_f(pr['mcnemar_p'], 3)} (n={pr['n']}).",
          "", "## Per trial", "", "| attempt | latched | round 0 | arm | rounds reached | method per round | tries per round |",
          "|---|---|---|---|---|---|---|"]
    for t in p["trials"]:
        if not any(a in t for a in ARMS):
            L.append(f"| {t['attempt']} | `{t['latched']}` | {t['round0'] and t['round0']['S']} | — | — | — | — |")
        for a in ARMS:
            if a in t:
                v = t[a]
                L.append(f"| {t['attempt']} | `{t['latched']}` | {t['round0']['S']} | {a} | {v['reached']} | "
                         f"{', '.join(m or '—' for m in v['methods'])} | {' '.join(map(str, v['tries']))} |")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--mstar", default="000")
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--n-shards", type=int, default=1)
    a.add_argument("--n-attempts", type=int, default=20)
    a.add_argument("--max-steps-acq", type=int, default=7)
    b = sub.add_parser("report")
    b.add_argument("--mstar", default="000")
    args = ap.parse_args()
    return {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
