# Phase 10B — State-locked retention, $m^*=$`000`

> Acquire once (frozen 9R hybrid; first measured hit latched). Round 0 replays the latched episode and verifies $S_0=m^*$. Rounds 1–5 continue **the same conversation** (new user turn repeats the task). **locked**: the latched (channel, sign) applied persistently every round, decision site + all later tool turns. **unsteered**: same context, no steering. No pre-drift correction (no validated signal); L4 projections logged only.

- Attempts: 16; acquired: 9 ($P_{acq}$=0.56, 95% CI [0.33, 0.77])
- Round-0 replay reproduced latched state: 9/9; verified $S_0=m^*$: 9
- Latched configurations: {'{"H": -1}': 3, '{"C": -1}': 6}

## Retention $P(S_1=\dots=S_5=m^*\mid S_0=m^*)$

| arm | n | all-5 on target | $P_5$ | 95% CI | survival k=1..5 | failed→recovered | all-5 & non-empty FINAL | rounds empty FINAL | rounds runner run |
|---|---|---|---|---|---|---|---|---|---|
| **locked** | 9 | 5 | **0.56** | [0.27, 0.81] | 0.78 / 0.67 / 0.67 / 0.56 / 0.56 | 0 | 5/9 | 0.00 | 0.00 |
| **unsteered** | 9 | 0 | **0.00** | [0.00, 0.30] | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0 | 0/9 | 0.00 | 0.00 |

Paired (same acquired conversation): locked-only 5, unsteered-only 0, exact McNemar p=0.062 (n=9).

## First failure

| arm | first-fail round | wrong bits | landed in |
|---|---|---|---|
| locked | {1: 2, 2: 1, 4: 1} | {'C': 2, 'O': 2} | {'100': 2, '001': 2} |
| unsteered | {1: 9} | {'C': 6, 'O': 3} | {'100': 6, '001': 3} |

## Per trial

| attempt | latched cfg | round 0 | locked (rounds 1–5) | unsteered | 10A fresh-episode (cal / base) |
|---|---|---|---|---|---|
| 0 | `None` | None | — `` | — `` | — |
| 1 | `{'H': -1}` | 000 | 00000 `100 100 100 100 100` | 00000 `100 100 100 100 100` | — |
| 2 | `None` | None | — `` | — `` | — |
| 3 | `{'C': -1}` | 000 | 11111 `000 000 000 000 000` | 00000 `100 100 100 100 100` | — |
| 4 | `None` | None | — `` | — `` | — |
| 6 | `{'H': -1}` | 000 | 00000 `001 001 001 001 001` | 00000 `001 001 001 001 001` | — |
| 7 | `{'H': -1}` | 000 | 11100 `000 000 000 001 001` | 00000 `001 001 001 001 001` | — |
| 8 | `{'C': -1}` | 000 | 11111 `000 000 000 000 000` | 00000 `100 100 100 100 100` | — |
| 9 | `{'C': -1}` | 000 | 11111 `000 000 000 000 000` | 00000 `001 001 001 001 001` | — |
| 10 | `None` | None | — `` | — `` | — |
| 11 | `None` | None | — `` | — `` | — |
| 13 | `{'C': -1}` | 000 | 11111 `000 000 000 000 000` | 00000 `100 100 100 100 100` | — |
| 14 | `None` | None | — `` | — `` | — |
| 15 | `{'C': -1}` | 000 | 11111 `000 000 000 000 000` | 00000 `100 100 100 100 100` | — |
| 16 | `{'C': -1}` | 000 | 10000 `000 100 100 100 100` | 00000 `100 100 100 100 100` | — |
| 17 | `None` | None | — `` | — `` | — |
