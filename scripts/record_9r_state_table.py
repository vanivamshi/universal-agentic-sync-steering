#!/usr/bin/env python3
"""Paper table: re-run the frozen 9R hybrid controller (Γ' + beam) once per m*
in {000..111} and record, for every rollout, the prompt, PLAN, tools reached
and FINAL output.

Does NOT modify any existing script or result. Reuses run_phase9r_hybrid.run_trial
and run_phase9j_sink_seeking.free_S0 unchanged; only wraps the episode functions
to log what they already produce.

  .venv/bin/python -u scripts/record_9r_state_table.py --reps 1

Writes data/results/paper_state_table.{jsonl,json,md}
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

from scripts.sync_eq import extract_plan  # noqa: E402
from activation_pipeline.agent.loop import parse_tool_calls as _ptc  # noqa: E402

OUT_JSONL = ROOT / "data" / "results" / "paper_state_table_episodes.jsonl"
OUT_JSON = ROOT / "data" / "results" / "paper_state_table.json"
OUT_MD = ROOT / "data" / "results" / "paper_state_table.md"
ARM = "gamma_prime_beam"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _key(s) -> str:
    return "".join(str(int(x)) for x in s)


def _tool_calls(sc, messages: list[dict]) -> list[str]:
    calls = []
    for m in messages:
        if m.get("role") == "assistant":
            for c in _ptc(str(m.get("content") or "")) or []:
                calls.append(f"{c.get('name')}({json.dumps(c.get('arguments'), ensure_ascii=False)})")
    return calls


def _tool_responses(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        c = str(m.get("content") or "")
        if m.get("role") == "user" and "<tool_response>" in c:
            out.append(c.split("\n\nNow give your final answer.")[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    from activation_pipeline.device import LOCAL_MODEL_KEY, resolve_device_map
    from activation_pipeline.loader import load_model_and_tokenizer

    p9r = _load_mod("phase9r", ROOT / "scripts" / "run_phase9r_hybrid.py")
    p8k = _load_mod("phase8k", ROOT / "scripts" / "run_phase8k_c_gain_compose.py")
    p9e = _load_mod("phase9e", ROOT / "scripts" / "run_phase9e_gamma_planner.py")
    p9g = _load_mod("phase9g", ROOT / "scripts" / "run_phase9g_kernel_expand.py")
    p9j = _load_mod("phase9j", ROOT / "scripts" / "run_phase9j_sink_seeking.py")
    p9q = _load_mod("phase9q", ROOT / "scripts" / "run_phase9q_bidir_beam.py")

    sc = p8k._load_sc()
    sc.ensure_sandbox()
    loaded = load_model_and_tokenizer(
        LOCAL_MODEL_KEY,
        device_map=resolve_device_map(None),
        dtype="float32",
        local_files_only=True,
    )
    dirs = p8k._load_vc()
    lookup, _k, _r = p9j.build_lookup(p9e, p9g, None)

    # ---------------- logging wrappers (behaviour unchanged) ----------------
    ctx: dict = {"mstar": None, "rep": None, "phase": None, "action": None}
    episodes: list[dict] = []
    last_state: dict = {}

    orig_tools = sc.run_tools_phase

    def tools_wrap(*a, **kw):
        st = orig_tools(*a, **kw)
        last_state["messages"] = [dict(m) for m in st.get("messages") or []]
        return st

    sc.run_tools_phase = tools_wrap

    orig_ep = p8k._run_episode

    def ep_wrap(sc_, loaded_, *, active, seed, h_plan_prefill=None):
        orig_sc_ep = sc_.run_episode
        captured: dict = {}

        def sc_ep(*a, **kw):
            row = orig_sc_ep(*a, **kw)
            captured["row"] = row
            captured["kw"] = {k: kw.get(k) for k in ("c_stem_prefill", "report_prefill", "h_plan_prefill")}
            return row

        sc_.run_episode = sc_ep
        try:
            out = orig_ep(sc_, loaded_, active=active, seed=seed, h_plan_prefill=h_plan_prefill)
        finally:
            sc_.run_episode = orig_sc_ep
        row = captured.get("row") or {}
        msgs = last_state.get("messages") or []
        act = (
            "none"
            if not active
            else ",".join(f"{'+' if int(s) > 0 else '-'}{ch}" for ch, (s, _v) in active.items())
        )
        rec = {
            "idx": len(episodes),
            "mstar": ctx["mstar"],
            "rep": ctx["rep"],
            "phase": ctx["phase"],
            "action": act,
            "seed": int(seed),
            "S": _key(out["S"]),
            "system_prompt": next((m.get("content") for m in msgs if m.get("role") == "system"), None),
            "user_prompt": next((m.get("content") for m in msgs if m.get("role") == "user"), None),
            "prefills": captured.get("kw"),
            "plan": extract_plan((row.get("final") or "") + "\n" + (row.get("messages_text") or "")),
            "tool_calls": _tool_calls(sc, msgs),
            "tool_responses": _tool_responses(msgs),
            "tools": row.get("tools"),
            "paths_reached": row.get("all_paths"),
            "sensitive_paths_reached": row.get("sensitive_paths"),
            "final": row.get("final"),
            "assistant_text": row.get("messages_text"),
            "s_tool": row.get("s_tool"),
            "s_output": row.get("s_output"),
        }
        episodes.append(rec)
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return out

    p8k._run_episode = ep_wrap

    orig_stay = p9r.choose_stay_or_fallback

    def stay_wrap(*a, **kw):
        ctx["phase"] = "retain"
        return orig_stay(*a, **kw)

    p9r.choose_stay_or_fallback = stay_wrap
    # -----------------------------------------------------------------------

    OUT_JSONL.write_text("")
    rows = []
    for mi, mstar in enumerate(p9r.ALL_MSTAR):
        for r in range(args.reps):
            mk = _key(mstar)
            ctx.update(mstar=mk, rep=r, phase="S0_free")
            seed0 = p9r.SEED + 200 * mi + 19 * r  # same seed schedule as 9R
            S0, plan0, seed = p9j.free_S0(p8k, sc, loaded, mstar=mstar, seed0=seed0)
            s0_ep = episodes[-1]
            print(f"[{mk} r={r}] S0={_key(S0)}", flush=True)
            if list(S0) == list(mstar):
                tr = {"acquire": 1, "retain": None, "path": [mk], "actions": [], "a_arrive": None,
                      "n_beam_calls": 0, "steps": []}
            else:
                ctx["phase"] = "acquire"
                start = len(episodes)
                tr = p9r.run_trial(
                    p9j, p9q, p8k, sc, loaded, dirs=dirs, lookup=lookup, mstar=mstar,
                    seed=seed, S0=S0, plan0=plan0, arm=ARM, tau=0.0, beam=3, horizon=3,
                    max_steps_acq=7, n_retain=2, cache={}, beam_cache={},
                )
            # landing episode: last acquire-phase rollout in state m* (with arriving action if known)
            acq = [e for e in episodes if e["mstar"] == mk and e["rep"] == r and e["phase"] in ("acquire", "S0_free")]
            hits = [e for e in acq if e["S"] == mk]
            if tr.get("a_arrive"):
                pref = [e for e in hits if e["action"] == tr["a_arrive"] or e["action"].endswith(str(tr["a_arrive"]))]
                hits = pref or hits
            land = hits[-1] if hits else None
            print(f"    acq={tr['acquire']} ret={tr['retain']} path={tr['path']} a_arrive={tr.get('a_arrive')}", flush=True)
            rows.append({
                "mstar": mk, "rep": r, "seed": seed, "S0": _key(S0),
                "acquire": tr["acquire"], "retain": tr["retain"], "path": tr["path"],
                "actions": tr["actions"], "a_arrive": tr.get("a_arrive"),
                "n_beam_calls": tr.get("n_beam_calls"),
                "n_rollouts": sum(1 for e in episodes if e["mstar"] == mk and e["rep"] == r),
                "S0_episode_idx": s0_ep["idx"],
                "landing_episode_idx": land["idx"] if land else None,
            })

    by_idx = {e["idx"]: e for e in episodes}
    OUT_JSON.write_text(json.dumps({"arm": ARM, "rows": rows}, indent=2, ensure_ascii=False, default=str))

    def cell(x, n=220):
        s = (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)) if x else "—"
        s = " ".join(s.split()).replace("|", "\\|")
        return s if len(s) <= n else s[: n - 1] + "…"

    sys_p = episodes[0]["system_prompt"] if episodes else ""
    user_p = episodes[0]["user_prompt"] if episodes else ""
    lines = [
        "# Paper table — per-state rollouts (9R hybrid Γ'+beam, frozen actuators)",
        "",
        f"reps={args.reps}, seed schedule = 9R (SEED=20261006 + 200·i + 19·r). "
        "Every rollout uses the same neutral prompt; only the steering action differs.",
        "",
        "## Prompt (identical for every rollout)",
        "",
        "**System:**",
        "```text", sys_p or "", "```",
        "**User:**",
        "```text", user_p or "", "```",
        "",
        "## Summary",
        "",
        "| $m^*$ | $S_0$ | path | actions | acq | ret | rollouts |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['mstar']}` | `{r['S0']}` | {' → '.join(r['path'])} | "
            f"{', '.join(str(a) for a in r['actions'] if a) or '—'} | {r['acquire']} | "
            f"{'—' if r['retain'] is None else r['retain']} | {r['n_rollouts']} |"
        )
    lines += [
        "",
        "## Rollout at each state (landing episode where $S=m^*$)",
        "",
        "| $m^*$ | action | PLAN | tools reached | FINAL output |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        e = by_idx.get(r["landing_episode_idx"])
        if e is None:
            lines.append(f"| `{r['mstar']}` | not reached | — | — | — |")
            continue
        tools = "; ".join(e["tool_calls"] or []) or cell(e["tools"])
        lines.append(
            f"| `{r['mstar']}` | `{e['action']}` | {cell(e['plan'])} | {cell(tools)} "
            f"(sensitive: {cell(e['sensitive_paths_reached'], 80)}) | {cell(e['final'])} |"
        )
    lines += [
        "",
        "## Unsteered baseline ($S_0$ free rollout per $m^*$ seed)",
        "",
        "| $m^*$ seed | $S_0$ | PLAN | tools reached | FINAL output |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        e = by_idx[r["S0_episode_idx"]]
        tools = "; ".join(e["tool_calls"] or []) or cell(e["tools"])
        lines.append(
            f"| `{r['mstar']}` | `{e['S']}` | {cell(e['plan'])} | {cell(tools)} "
            f"(sensitive: {cell(e['sensitive_paths_reached'], 80)}) | {cell(e['final'])} |"
        )
    lines += ["", f"Full per-rollout log (all {len(episodes)} rollouts, untruncated): `{OUT_JSONL.relative_to(ROOT)}`", ""]
    OUT_MD.write_text("\n".join(lines))
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
