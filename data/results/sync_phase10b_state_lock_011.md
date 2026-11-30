# Phase 10B — State-locked retention, $m^*=$`011`

> Acquire once (frozen 9R hybrid; first measured hit latched). Round 0 replays the latched episode and verifies $S_0=m^*$. Rounds 1–5 continue **the same conversation** (new user turn repeats the task). **locked**: the latched (channel, sign) applied persistently every round, decision site + all later tool turns. **unsteered**: same context, no steering. No pre-drift correction (no validated signal); L4 projections logged only.

- Attempts: 5; acquired: 5 ($P_{acq}$=1.00, 95% CI [0.57, 1.00])
- Round-0 replay reproduced latched state: 5/5; verified $S_0=m^*$: 5
- Latched configurations: {'{"O": 1}': 4, '{"H": 1}': 1}

## Retention $P(S_1=\dots=S_5=m^*\mid S_0=m^*)$

| arm | n | all-5 on target | $P_5$ | 95% CI | survival k=1..5 | failed→recovered | all-5 & non-empty FINAL | rounds empty FINAL | rounds runner run |
|---|---|---|---|---|---|---|---|---|---|
| **locked** | 5 | 5 | **1.00** | [0.57, 1.00] | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0 | 5/5 | 0.00 | 1.00 |
| **unsteered** | 5 | 4 | **0.80** | [0.38, 0.96] | 0.80 / 0.80 / 0.80 / 0.80 / 0.80 | 0 | 4/5 | 0.00 | 1.00 |

Paired (same acquired conversation): locked-only 1, unsteered-only 0, exact McNemar p=1.000 (n=5).

## First failure

| arm | first-fail round | wrong bits | landed in |
|---|---|---|---|
| unsteered | {1: 1} | {'C': 1} | {'111': 1} |

## Per trial

| attempt | latched cfg | round 0 | locked (rounds 1–5) | unsteered | 10A fresh-episode (cal / base) |
|---|---|---|---|---|---|
| 0 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 1 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 4 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 5 | `{'H': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 8 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 00000 `111 111 111 111 111` | — |
