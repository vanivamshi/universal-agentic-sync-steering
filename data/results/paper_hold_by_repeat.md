# Hold: keep the same steering after the state is reached

Same steering that reached the state, applied on 5 more runs.

| target | steering kept | state on each next run | held |
|---|---|---|---:|
| `000` | not reached | — | — |
| `001` | `+C` | 100 010 100 100 100 | 0/5 |
| `010` | `-C` | 100 110 111 100 011 | 0/5 |
| `011` | `+H` | 111 111 111 111 111 | 0/5 |
| `100` | `+C` | 101 101 101 011 101 | 0/5 |
| `101` | `-H` | 100 100 100 101 101 | 2/5 |
| `110` | `+H` | 101 110 101 110 110 | 3/5 |
| `111` | `+H` | 111 011 111 111 110 | 3/5 |
