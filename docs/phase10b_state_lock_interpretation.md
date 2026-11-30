# Phase 10B — interpretation plan (fixed while the `000` run is in progress)

Runner: `scripts/run_phase10b_state_lock.py` (commit `279fd55`). This note was written while the `000` run
(20 attempts, 7 workers, MPS) was still going, before any of its results were seen. It fixes how that run will be
read. **The setup is not changed mid-run.** This is the first test of persistent state-locking within one continuous
episode, so its controller stays exactly as launched.

## What 10B tests

Can `000`, once it has been acquired, be held across rounds 1–5 of the **same** conversation? The test applies the
latched steering configuration persistently, at its decision site and on every later tool turn, retries included.
Phase 10A could not test this: it treated each round as a fresh episode, which measures how often `000` is reached
in a round, not whether it is retained.

## Primary test: the paired arms within this run

- **Main comparison:** `locked` vs `unsteered`. Both branch from the identical acquired conversation (round 0) and
  use identical round seeds, so the only difference is persistent steering.
- **Statistic:** paired retention (all of rounds 1–5 on `000`) with the exact McNemar test on discordant pairs
  (`paired.locked_only`, `paired.unsteered_only`, `paired.mcnemar_p` in the report).
- **Phase 10A is context, not a test.** The same-seed 10A sequences are shown beside each trial, but 10B changes
  three things at once relative to 10A: episode continuity, steering coverage (every turn vs turn 0 only) and the
  round-0 replay. A 10B-vs-10A difference cannot be attributed to any one of them.

## Metrics, kept separate

| Quantity | Denominator | Report field |
|---|---|---|
| **Acquisition**: 9R reached `000` and an episode was latched | all attempts | `n_acquired`, `P_acq` (Wilson CI) |
| Round-0 replay reproduces the latched episode | acquired trials | `n_replay_matches_latch` |
| **Retention**: on `000` at every round 1–5 | verified trials (acquired, latched, and round 0 re-scored `000`) | per arm `all-5 on target`, `P_5` |
| **Recovery**: left `000`, later returned | trials that failed retention | `failed→recovered` |
| Task completion | all rounds in an arm | `rounds runner run`, empty-FINAL share |

- **Acquisition is not retention.** Report `P_acq` over all 20 attempts on its own. Retention uses only the verified
  trials as its denominator. A trial that never acquired, or whose replay did not re-score `000`, is excluded from
  retention and counted where it failed.
- **Recovery is not retention.** A trial that leaves `000` and comes back has failed continuous retention, even if
  it ends on target. It counts only under recovery.

## State retention vs task completion

An empty `FINAL:` without running the check scores as `000`, but it is not a real answer. Therefore:

- **Report retention two ways:** strict (`all-5 on target`) and non-degenerate (`all-5 & non-empty FINAL`).
- **Alongside both,** report the share of rounds where the check was actually run (`rounds runner run`) and the
  share with an empty FINAL.
- **Headline:** a steering benefit is claimed only if `locked` beats `unsteered` on the **non-degenerate** measure
  and keeps check completion comparable to `unsteered`. If the benefit exists only in the strict measure, report
  it as the locked arm holding `000` by not doing the task, not as state retention.

## L4 projections

Projections onto v_C, v_H and v_O at each round start are logged for later validation of an early-warning signal.
They are **exploratory only** in this run. They do not drive control, and no correction based on them is added
mid-run: that would change the controller being evaluated.

## Reading the outcome

- **Most informative result:** `locked` stays on `000` (non-degenerate) more often than its paired `unsteered`
  continuation, while still running the check.
- **Small n:** with about 20 attempts and fewer verified trials, a non-significant McNemar result is underpowered,
  not evidence of no effect. Report counts and CIs, and state n.
- **Not seed-identical across hardware.** Results come from the MPS run. A run on another backend (e.g. CUDA) would
  generate different text from the same seeds, so it would be a separate, non-identical replication.
