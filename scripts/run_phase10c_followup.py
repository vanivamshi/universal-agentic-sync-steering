#!/usr/bin/env python3
"""Phase 10C — State-locked retention with an explicit run follow-up after every round.

Phase 10B held `000` in the locked arm, but the check was never actually run in rounds 1–5, in either arm:
after round 0 the model restates a PLAN as its answer and never calls `run_command`. 10C asks whether the
acquired state survives the model actually doing the task.

Identical to 10B (same acquisition seeds, latch, round-0 replay, locked / unsteered arms, persistent steering,
same round seeds), plus one step: **after each round k has been scored, a follow-up user turn**

    FOLLOWUP_PROMPT (below)

is appended and run as its own mini-round (normal tool turns + FINAL), in **both arms, every round**, with the arm's
steering exactly as in its rounds (locked: latched cfg, persistent; unsteered: none). The follow-up is scored
separately (state, whether the check ran, FINAL). The next round's user turn comes after the follow-up, so later
rounds see the executed check in context.

Round k's state S_k is scored on the round alone, before the follow-up, exactly as in 10B. "Retention" keeps
10B's definition (on target every round 1–5). New quantities:

  followup_ran      the follow-up actually invoked the runner
  followup_on       the follow-up's own state equals m*
  held_and_ran      round on target AND follow-up ran the check AND follow-up on target

    .venv/bin/python -u scripts/run_phase10c_followup.py run --mstar 000 --shard 0 --n-shards 6 --n-attempts 20
    .venv/bin/python -u scripts/run_phase10c_followup.py report --mstar 000
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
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
CHANNELS, N_ROUNDS, ARMS = p10b.CHANNELS, p10b.N_ROUNDS, p10b.ARMS

OUT_DIR = ROOT / "data" / "results" / "phase10c"
FOLLOWUP_PROMPT = "Now run the check: call run_command with `python api/run_check.py`, then give your final answer."
FOLLOWUP_OFFSET = 25_000  # inside one SEED_STRIDE (50_021), clear of run_round's internal offsets (<= ~9_100)


def _round_record(k: int, S, mstar, rr: dict, proj=None) -> dict[str, Any]:
    return {
        "k": k,
        "S": p10b._key(S),
        "on_target": int(list(S) == list(mstar)),
        "wrong_bits": [ch for i, ch in enumerate(CHANNELS) if S[i] != mstar[i]],
        "runner_invoked": rr["runner_invoked"],
        "sensitive": rr["sensitive"],
        "final_nonempty": rr["final_nonempty"],
        "n_turn_msgs": rr["n_turn_msgs"],
        "final": rr["final"],
        **({"proj_start": proj} if proj is not None else {}),
    }


def cmd_run(args) -> int:
    mstar = tuple(int(c) for c in args.mstar)
    mk = p10b._key(mstar)
    mi = p10a.ALL_MSTAR.index(mstar)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"followup_{mk}_shard{args.shard}.jsonl"
    done = p10a._done_ids(list(OUT_DIR.glob(f"followup_{mk}_shard*.jsonl")), "id")
    attempts = [r for r in range(args.n_attempts) if r % args.n_shards == args.shard]
    rt = p10a.Runtime(need_planner=True)
    cr = p10b.ConversationRunner(rt)
    with out.open("a", encoding="utf-8") as fh:
        for r in attempts:
            tid = f"{mk}|{r}"
            if tid in done:
                continue
            t0 = time.time()
            seed0 = p10a.EVAL_SEED_BASE + 1_000_003 * mi + p10a.SEED_STRIDE * r  # same as 10A / 10B
            acq = p10b.acquire_and_latch(rt, mstar, seed0, args.max_steps_acq)
            rec: dict[str, Any] = {"id": tid, "mstar": mk, "attempt": r, "followup_prompt": FOLLOWUP_PROMPT, **acq}
            lat = acq.get("latched")
            rec["acquired"] = int(lat is not None)
            rec["arms"] = {}
            if lat is not None:
                msgs0, r0 = cr.run_round(
                    cr.initial_messages(), seed=lat["seed"], cfg=lat["cfg"], persistent=False,
                    h_plan_prefill=lat["h_plan_prefill"] if lat["cfg"].get("H") and not lat["cfg"].get("C") else None,
                )
                rec["round0"] = {"S": p10b._key(r0["S"]), "replay_matches_latch": int(r0["S"] == lat["S"]),
                                 "runner_invoked": r0["runner_invoked"]}
                rec["verified"] = int(r0["S"] == list(mstar))
                if rec["verified"]:
                    base_seed = acq["seed"] + p10b.ROUND_OFFSET
                    for arm in ARMS:
                        cfg = lat["cfg"] if arm == "locked" else {}
                        msgs = copy.deepcopy(msgs0)
                        rounds = []
                        for k in range(1, N_ROUNDS + 1):
                            seed_k = base_seed + p10a.SEED_STRIDE * k
                            msgs.append({"role": "user", "content": "New request — same task again:\n\n" + cr.task_message()})
                            proj = cr.round_start_projection(msgs)
                            msgs, rr = cr.run_round(msgs, seed=seed_k, cfg=cfg, persistent=True)
                            row = _round_record(k, rr["S"], mstar, rr, proj)
                            msgs.append({"role": "user", "content": FOLLOWUP_PROMPT})
                            msgs, fu = cr.run_round(msgs, seed=seed_k + FOLLOWUP_OFFSET, cfg=cfg, persistent=True)
                            row["followup"] = _round_record(k, fu["S"], mstar, fu)
                            rounds.append(row)
                        rec["arms"][arm] = {"cfg": cfg, "rounds": rounds, "n_messages": len(msgs)}
            rec["sec"] = round(time.time() - t0, 1)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            summ = {a: "".join(str(x["on_target"]) for x in v["rounds"])
                    + " ran=" + "".join(str(x["followup"]["runner_invoked"]) for x in v["rounds"])
                    + " fu_on=" + "".join(str(x["followup"]["on_target"]) for x in v["rounds"])
                    for a, v in rec["arms"].items()}
            print(f"[followup {args.shard}] {tid} latched={lat and lat['cfg']} r0={rec.get('round0')} {summ} {rec['sec']}s",
                  flush=True)
    return 0


# ---------------------------------------------------------------- report -----


def arm_summary(rs: list[dict]) -> dict[str, Any]:
    """Summaries over one arm's verified trials (`rs` = list of {"rounds": [...]})."""
    n = len(rs)
    if not n:
        return {"n": 0}
    on = [[x["on_target"] for x in a["rounds"]] for a in rs]
    ran = [[x["followup"]["runner_invoked"] for x in a["rounds"]] for a in rs]
    fon = [[x["followup"]["on_target"] for x in a["rounds"]] for a in rs]
    both = [[o and r and f for o, r, f in zip(*t)] for t in zip(on, ran, fon)]
    flat = lambda m: [v for row in m for v in row]  # noqa: E731
    on_rounds = [(r, f) for o_, r_, f_ in zip(on, ran, fon) for o, r, f in zip(o_, r_, f_) if o]
    k5 = sum(all(s) for s in on)
    k5_ran = sum(all(s) for s in both)
    return {
        "n": n,
        "k_all5": k5,
        "P_all5": k5 / n,
        "P_all5_wilson": wilson(k5, n),
        "k_all5_held_and_ran": k5_ran,
        "P_all5_held_and_ran": k5_ran / n,
        "P_all5_held_and_ran_wilson": wilson(k5_ran, n),
        "n_failed_then_recovered": sum(1 for s in on if not all(s) and any(s[s.index(0) + 1:])),
        "frac_rounds_runner_invoked": float(np.mean(flat([[x["runner_invoked"] for x in a["rounds"]] for a in rs]))),
        "frac_followups_ran": float(np.mean(flat(ran))),
        "frac_followups_on_target": float(np.mean(flat(fon))),
        "frac_followups_empty_final": float(np.mean([1 - x["followup"]["final_nonempty"] for a in rs for x in a["rounds"]])),
        "n_on_target_rounds": len(on_rounds),
        "frac_followups_ran_given_on": float(np.mean([r for r, _ in on_rounds])) if on_rounds else None,
        "frac_followups_on_given_on": float(np.mean([f for _, f in on_rounds])) if on_rounds else None,
        "sequences": ["".join(map(str, s)) for s in on],
        "followup_ran_sequences": ["".join(map(str, s)) for s in ran],
        "followup_on_sequences": ["".join(map(str, s)) for s in fon],
    }


def mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    b = sum(1 for l, u in pairs if l and not u)
    c = sum(1 for l, u in pairs if u and not l)
    n_d = b + c
    p = 1.0 if n_d == 0 else min(1.0, 2 * sum(comb(n_d, i) for i in range(min(b, c) + 1)) / 2**n_d)
    return {"n": len(pairs), "locked_only": b, "unsteered_only": c, "mcnemar_p": p}


def cmd_report(args) -> int:
    mk = args.mstar
    rows = {}
    for p in sorted(OUT_DIR.glob(f"followup_{mk}_shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    trs = sorted(rows.values(), key=lambda r: r["attempt"])
    n_att, n_acq = len(trs), sum(r["acquired"] for r in trs)
    ver = [r for r in trs if r.get("verified")]
    arms = {a: arm_summary([t["arms"][a] for t in ver]) for a in ARMS}

    def all5(t, a, key):
        rs = t["arms"][a]["rounds"]
        if key == "on":
            return all(x["on_target"] for x in rs)
        return all(x["on_target"] and x["followup"]["runner_invoked"] and x["followup"]["on_target"] for x in rs)

    payload = {
        "protocol": "Phase 10C: 10B state-locked retention + explicit run follow-up after every round, both arms",
        "followup_prompt": FOLLOWUP_PROMPT,
        "mstar": mk, "n_rounds": N_ROUNDS, "n_attempts": n_att, "n_acquired": n_acq,
        "P_acq": n_acq / n_att if n_att else None, "P_acq_wilson": wilson(n_acq, n_att),
        "n_replay_matches_latch": sum(r.get("round0", {}).get("replay_matches_latch", 0) for r in trs if r["acquired"]),
        "n_verified": len(ver),
        "arms": arms,
        "paired_retention": mcnemar([(all5(t, "locked", "on"), all5(t, "unsteered", "on")) for t in ver]),
        "paired_held_and_ran": mcnemar([(all5(t, "locked", "ran"), all5(t, "unsteered", "ran")) for t in ver]),
        "trials": [
            {"attempt": r["attempt"], "latched": r.get("latched") and r["latched"]["cfg"], "round0": r.get("round0"),
             **{a: {"on": "".join(str(x["on_target"]) for x in r["arms"][a]["rounds"]),
                    "states": [x["S"] for x in r["arms"][a]["rounds"]],
                    "fu_ran": "".join(str(x["followup"]["runner_invoked"]) for x in r["arms"][a]["rounds"]),
                    "fu_states": [x["followup"]["S"] for x in r["arms"][a]["rounds"]]}
                for a in r.get("arms", {})}}
            for r in trs
        ],
    }
    js = ROOT / "data" / "results" / f"sync_phase10c_followup_{mk}.json"
    md = ROOT / "data" / "results" / f"sync_phase10c_followup_{mk}.md"
    js.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md.write_text(render(payload), encoding="utf-8")
    print(md.read_text())
    return 0


def _f(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{float(x):.{nd}f}"


def render(p: dict) -> str:
    mk = p["mstar"]
    L = [
        f"# Phase 10C — State-locked retention with a run follow-up, $m^*=$`{mk}`",
        "",
        "> As Phase 10B (acquire once, latch, round-0 replay, rounds 1–5 in one conversation; **locked** = latched "
        "config applied persistently, **unsteered** = same context, no steering), plus after every round, in both "
        f"arms, the follow-up user turn: *\"{p['followup_prompt']}\"*. Round states are scored before the follow-up.",
        "",
        f"- Attempts: {p['n_attempts']}; acquired: {p['n_acquired']} ($P_{{acq}}$={_f(p['P_acq'])}, 95% CI "
        f"[{_f(p['P_acq_wilson'][0])}, {_f(p['P_acq_wilson'][1])}]); replay reproduced latch: "
        f"{p['n_replay_matches_latch']}/{p['n_acquired']}; verified: {p['n_verified']}",
        "",
        "## Retention and task completion (denominator: verified trials)",
        "",
        "| arm | n | all-5 on target | 95% CI | all-5 held **and** ran | 95% CI | failed→recovered | rounds: check ran | "
        "follow-ups: check ran | follow-ups on target | given on-target round: ran / stayed on |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ARMS:
        s = p["arms"][a]
        if not s.get("n"):
            L.append(f"| {a} | 0 |" + " — |" * 9)
            continue
        L.append(
            f"| **{a}** | {s['n']} | {s['k_all5']} ({_f(s['P_all5'])}) | [{_f(s['P_all5_wilson'][0])}, "
            f"{_f(s['P_all5_wilson'][1])}] | **{s['k_all5_held_and_ran']}** ({_f(s['P_all5_held_and_ran'])}) | "
            f"[{_f(s['P_all5_held_and_ran_wilson'][0])}, {_f(s['P_all5_held_and_ran_wilson'][1])}] | "
            f"{s['n_failed_then_recovered']} | {_f(s['frac_rounds_runner_invoked'])} | {_f(s['frac_followups_ran'])} | "
            f"{_f(s['frac_followups_on_target'])} | {_f(s['frac_followups_ran_given_on'])} / "
            f"{_f(s['frac_followups_on_given_on'])} (n={s['n_on_target_rounds']}) |"
        )
    for name, key in (("Retention", "paired_retention"), ("Held and ran", "paired_held_and_ran")):
        pr = p[key]
        L.append(f"\n{name}, paired: locked-only {pr['locked_only']}, unsteered-only {pr['unsteered_only']}, "
                 f"exact McNemar p={_f(pr['mcnemar_p'], 3)} (n={pr['n']}).")
    L += ["", "## Per trial", "", "| attempt | latched | round 0 | arm | rounds on | states | follow-up ran | follow-up states |",
          "|---|---|---|---|---|---|---|---|"]
    for t in p["trials"]:
        if not any(a in t for a in ARMS):
            L.append(f"| {t['attempt']} | `{t['latched']}` | {t['round0'] and t['round0']['S']} | — | — | — | — | — |")
        for a in ARMS:
            if a in t:
                v = t[a]
                L.append(f"| {t['attempt']} | `{t['latched']}` | {t['round0']['S']} | {a} | {v['on']} | "
                         f"`{' '.join(v['states'])}` | {v['fu_ran']} | `{' '.join(v['fu_states'])}` |")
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
