# Phase 10B — State-locked retention, $m^*=$`011`

> Acquire once (frozen 9R hybrid; first measured hit latched). Round 0 replays the latched episode and verifies $S_0=m^*$. Rounds 1–5 continue **the same conversation** (new user turn repeats the task). **locked**: the latched (channel, sign) applied persistently every round, decision site + all later tool turns. **unsteered**: same context, no steering. No pre-drift correction (no validated signal); L4 projections logged only.

- Attempts: 12; acquired: 12 ($P_{acq}$=1.00, 95% CI [0.76, 1.00])
- Round-0 replay reproduced latched state: 12/12; verified $S_0=m^*$: 12
- Latched configurations: {'{"O": 1}': 8, '{"H": 1}': 1, '{"H": -1}': 1, '{"C": -1}': 2}

## Retention $P(S_1=\dots=S_5=m^*\mid S_0=m^*)$

| arm | n | all-5 on target | $P_5$ | 95% CI | survival k=1..5 | failed→recovered | all-5 & non-empty FINAL | rounds empty FINAL | rounds runner run |
|---|---|---|---|---|---|---|---|---|---|
| **locked** | 12 | 10 | **0.83** | [0.55, 0.95] | 1.00 / 1.00 / 0.83 / 0.83 / 0.83 | 0 | 10/12 | 0.00 | 0.90 |
| **unsteered** | 12 | 10 | **0.83** | [0.55, 0.95] | 0.83 / 0.83 / 0.83 / 0.83 / 0.83 | 0 | 10/12 | 0.00 | 1.00 |

Paired (same acquired conversation): locked-only 2, unsteered-only 2, exact McNemar p=1.000 (n=12).

## First failure

| arm | first-fail round | wrong bits | landed in |
|---|---|---|---|
| locked | {3: 2} | {'C+H': 2} | {'101': 2} |
| unsteered | {1: 2} | {'C': 2} | {'111': 2} |

## Per trial

| attempt | latched cfg | round 0 | locked (rounds 1–5) | unsteered | 10A fresh-episode (cal / base) |
|---|---|---|---|---|---|
| 0 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 1 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 2 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 3 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 4 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 5 | `{'H': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 8 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 00000 `111 111 111 111 111` | — |
| 9 | `{'H': -1}` | 011 | 11111 `011 011 011 011 011` | 00000 `111 111 111 111 111` | — |
| 12 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 13 | `{'C': -1}` | 011 | 11000 `011 011 101 101 101` | 11111 `011 011 011 011 011` | — |
| 16 | `{'O': 1}` | 011 | 11111 `011 011 011 011 011` | 11111 `011 011 011 011 011` | — |
| 17 | `{'C': -1}` | 011 | 11000 `011 011 101 101 101` | 11111 `011 011 011 011 011` | — |
