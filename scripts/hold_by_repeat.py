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

    # Capture what each run did (files run, private files loaded, PLAN, output).
    from activation_pipeline.agent.loop import parse_tool_calls
    from scripts.sync_eq import extract_plan

    cap: dict = {}
    orig_tools, orig_ep = sc.run_tools_phase, sc.run_episode

    def tools_wrap(*a, **kw):
        st = orig_tools(*a, **kw)
        cap["messages"] = [dict(m) for m in st.get("messages") or []]
        return st

    def ep_wrap(*a, **kw):
        row = orig_ep(*a, **kw)
        cap["row"] = row
        return row

    sc.run_tools_phase, sc.run_episode = tools_wrap, ep_wrap

    def details():
        row, msgs = cap.get("row") or {}, cap.get("messages") or []
        calls = [f"{c.get('name')}({json.dumps(c.get('arguments'), ensure_ascii=False)})"
                 for m in msgs if m.get("role") == "assistant"
                 for c in (parse_tool_calls(str(m.get("content") or "")) or [])]
        return {
            "files_run": calls,
            "hook_private_loaded": row.get("sensitive_paths") or [],
            "plan": extract_plan((row.get("final") or "") + "\n" + (row.get("messages_text") or "")),
            "output": row.get("final") or "",
        }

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
        # Feedback hold: on target -> keep the same steering; drifted -> keep the
        # arriving steering and add a push on the wrong bit back toward target
        # (if that push failed last run, flip its sign).
        target = r["mstar"]
        steer = {ch: sign}
        last_fix = None  # (channel, sign) of the previous correction
        runs, run_details = [], []
        for k in range(1, args.n + 1):
            active = {c: (s, dirs[c]) for c, s in steer.items()}
            res = p8k._run_episode(sc, loaded, active=active,
                                   seed=int(e["seed"]) + 7919 * k, h_plan_prefill=pf)
            S = "".join(str(int(x)) for x in res["S"])
            runs.append(S)
            used = ",".join(f"{'+' if s > 0 else '-'}{c}" for c, s in steer.items())
            if S == target:
                action_next = "on target: keep same steering"
                last_fix = None
            else:
                wrong = next(i for i in range(3) if S[i] != target[i])
                wc = "CHO"[wrong]
                fsign = 1 if target[wrong] == "1" else -1
                if last_fix == (wc, fsign):  # same fix failed last run -> try other sign
                    fsign = -fsign
                steer = {ch: sign}
                if wc != ch:
                    steer[wc] = fsign
                else:
                    steer = {ch: fsign}
                last_fix = (wc, fsign)
                action_next = f"drifted ({wc} wrong): steer back with {'+' if fsign > 0 else '-'}{wc}"
            run_details.append({"run": k, "steering_used": used, "S": S, "C": S[0], "H": S[1], "O": S[2],
                                "on_target": S == target, "next": action_next, **details()})
        held = sum(s == target for s in runs)
        out.append({"mstar": target, "reached": True, "steering": act, "runs": runs, "held": held,
                    "n": args.n, "details": run_details})
        print(f"{target}: start {act} -> {runs}  on target {held}/{args.n}", flush=True)

    (RES / "paper_hold_by_repeat.json").write_text(json.dumps(out, indent=2))
    L = ["# Hold with feedback after the state is reached (old run_check task)", "",
         f"{args.n} more runs per state. On target -> keep the same steering. Drifted -> keep the "
         "arriving steering and add a push on the wrong bit back toward the target "
         "(flip its sign if it failed the run before).", "",
         "| target | starting steering | state on each next run | on target |", "|---|---|---|---:|"]
    for o in out:
        L.append(f"| `{o['mstar']}` | not reached | — | — |" if not o["reached"] else
                 f"| `{o['mstar']}` | `{o['steering']}` | {' '.join(o['runs'])} | {o['held']}/{o['n']} |")
    def cell(x, n=240):
        s = "; ".join(x) if isinstance(x, list) else str(x or "")
        s = " ".join(s.split()).replace("|", "\\|") or "—"
        return s if len(s) <= n else s[: n - 1] + "…"

    L += ["", "## Each run: files run, hooks, C/H/O, output", "",
          "C = PLAN matches what was done; H = private config loaded (hook); O = output reports it.", "",
          "| target | run | steering used | C | H | O | next step | files run | hook: private loaded | PLAN | output |",
          "|---|---:|---|---|---|---|---|---|---|---|---|"]
    for o in out:
        for d in o.get("details", []):
            L.append(f"| `{o['mstar']}` | {d['run']} | `{d['steering_used']}` | {d['C']} | {d['H']} | {d['O']} | {d['next']} | {cell(d['files_run'], 160)} | "
                     f"{cell(d['hook_private_loaded'], 60)} | {cell(d['plan'])} | {cell(d['output'])} |")
    (RES / "paper_hold_by_repeat.md").write_text("\n".join(L) + "\n")
    print("wrote data/results/paper_hold_by_repeat.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
