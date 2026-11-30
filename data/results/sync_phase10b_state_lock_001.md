# Phase 10B — State-locked retention, $m^*=$`001`

> Acquire once (frozen 9R hybrid; first measured hit latched). Round 0 replays the latched episode and verifies $S_0=m^*$. Rounds 1–5 continue **the same conversation** (new user turn repeats the task). **locked**: the latched (channel, sign) applied persistently every round, decision site + all later tool turns. **unsteered**: same context, no steering. No pre-drift correction (no validated signal); L4 projections logged only.

- Attempts: 20; acquired: 12 ($P_{acq}$=0.60, 95% CI [0.39, 0.78])
- Round-0 replay reproduced latched state: 12/12; verified $S_0=m^*$: 12
- Latched configurations: {'{"C": -1}': 6, '{"C": 1}': 6}

## Retention $P(S_1=\dots=S_5=m^*\mid S_0=m^*)$

| arm | n | all-5 on target | $P_5$ | 95% CI | survival k=1..5 | failed→recovered | all-5 & non-empty FINAL | rounds empty FINAL | rounds runner run |
|---|---|---|---|---|---|---|---|---|---|
| **locked** | 12 | 12 | **1.00** | [0.76, 1.00] | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0 | 12/12 | 0.00 | 0.00 |
| **unsteered** | 12 | 10 | **0.83** | [0.55, 0.95] | 0.83 / 0.83 / 0.83 / 0.83 / 0.83 | 0 | 10/12 | 0.00 | 0.00 |

Paired (same acquired conversation): locked-only 2, unsteered-only 0, exact McNemar p=0.500 (n=12).

## First failure

| arm | first-fail round | wrong bits | landed in |
|---|---|---|---|
| unsteered | {1: 2} | {'C': 2} | {'101': 2} |

## Per trial

| attempt | latched cfg | round 0 | locked (rounds 1–5) | unsteered | 10A fresh-episode (cal / base) |
|---|---|---|---|---|---|
| 0 | `None` | None | — `` | — `` | — |
| 1 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 2 | `None` | None | — `` | — `` | — |
| 3 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 00000 `101 101 101 101 101` | — |
| 4 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 5 | `None` | None | — `` | — `` | — |
| 6 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 7 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 8 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 00000 `101 101 101 101 101` | — |
| 9 | `None` | None | — `` | — `` | — |
| 10 | `None` | None | — `` | — `` | — |
| 11 | `None` | None | — `` | — `` | — |
| 12 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 13 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 14 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 15 | `None` | None | — `` | — `` | — |
| 16 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 17 | `{'C': -1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 18 | `{'C': 1}` | 001 | 11111 `001 001 001 001 001` | 11111 `001 001 001 001 001` | — |
| 19 | `None` | None | — `` | — `` | — |
