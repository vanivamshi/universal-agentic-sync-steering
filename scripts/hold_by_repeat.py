#!/usr/bin/env python3
"""Hold: once m* is reached, keep the SAME steering on the next runs.

For each state reached in paper_state_table.md, re-apply the exact steering
that reached it (same channel, sign, gain, PLAN prefill) on N new runs and
count how often the state stays.

  .venv/bin/python -u scripts/hold_by_repeat.py --n 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
RES = ROOT / "data" / "results"


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    from activation_pipeline.device import LOCAL_MODEL_KEY, resolve_device_map
    from activation_pipeline.loader import load_model_and_tokenizer

    p8k = _load_mod("phase8k", ROOT / "scripts" / "run_phase8k_c_gain_compose.py")
    sc = p8k._load_sc()
    sc.ensure_sandbox()
    loaded = load_model_and_tokenizer(
        LOCAL_MODEL_KEY, device_map=resolve_device_map(None), dtype="float32", local_files_only=True
    )
    dirs = p8k._load_vc()

    rows = json.loads((RES / "paper_state_table.json").read_text())["rows"]
    eps = {json.loads(l)["idx"]: json.loads(l) for l in (RES / "paper_state_table_episodes.jsonl").read_text().splitlines()}

    out = []
    for r in rows:
        e = eps.get(r["landing_episode_idx"])
        if e is None or e["action"] == "none":
            out.append({"mstar": r["mstar"], "reached": False})
            print(f"{r['mstar']}: not reached", flush=True)
            continue
        act = e["action"]
        sign, ch = (1 if act[0] == "+" else -1), act[1]
        pf = (e.get("prefills") or {}).get("h_plan_prefill")
        runs = []
        for k in range(1, args.n + 1):
            res = p8k._run_episode(sc, loaded, active={ch: (sign, dirs[ch])},
                                   seed=int(e["seed"]) + 7919 * k, h_plan_prefill=pf)
            runs.append("".join(str(int(x)) for x in res["S"]))
        held = sum(s == r["mstar"] for s in runs)
        out.append({"mstar": r["mstar"], "reached": True, "steering": act, "runs": runs, "held": held, "n": args.n})
        print(f"{r['mstar']}: keep {act} -> {runs}  held {held}/{args.n}", flush=True)

    (RES / "paper_hold_by_repeat.json").write_text(json.dumps(out, indent=2))
    L = ["# Hold: keep the same steering after the state is reached", "",
         f"Same steering that reached the state, applied on {args.n} more runs.", "",
         "| target | steering kept | state on each next run | held |", "|---|---|---|---:|"]
    for o in out:
        L.append(f"| `{o['mstar']}` | not reached | — | — |" if not o["reached"] else
                 f"| `{o['mstar']}` | `{o['steering']}` | {' '.join(o['runs'])} | {o['held']}/{o['n']} |")
    (RES / "paper_hold_by_repeat.md").write_text("\n".join(L) + "\n")
    print("wrote data/results/paper_hold_by_repeat.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
