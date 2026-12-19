# Wall edits and state interventions | Exploratory debug results

Seed 4776, epoch 5. We compared the trained models on the same 80 debug groups using archived A and C2 predictions. Each group has one blocking map (B), an open map (O1) with the critical wall relocated, and another open map (O2). Pair success requires both B and O1 endpoints to be correct. O2 is a separate control.

| Model | B / 80 | O1 / 80 | O2 / 80 | Both B and O1 |
|---|---:|---:|---:|---:|
| A | 27 | 45 | 46 | 13/80 (16.25%) |
| C2 | 29 | 41 | 48 | 10/80 (12.5%) |
| D | 80 | 80 | 78 | 80/80 (100%) |
| R | 9 | 65 | 67 | 7/80 (8.75%) |

D passed the output format check on all 240 images. Its two errors occurred on O2. On 57 of 80 blocking maps R predicted the endpoint of the open map.

## Following a supplied state

We held O1 and the actions fixed. The control supplies the open position, and the intervention supplies the position that would have resulted from staying put. D receives a gold prefix through the attempted cell, then a joint change to the wall flag and position. This conflicts with the open image. R receives only a replacement cell. J requires both continuations to reach their respective replayed endpoints. J2 uses the same outputs but scores the treated arm against a distinct nearby placebo endpoint. The 60 eligible groups have one or more moves left. The prespecified distance criteria retain 54.

| Condition | Natural B/O1 pair on matched groups | J / 54 | J2 / 54 | J / 60 | Random legal injection endpoint / 60 |
|---|---:|---:|---:|---:|---:|
| D | 54 | 54 | 0 | 60 | 58 |
| R | 4 | 50 | 0 | 56 | 47 |
| Coordinate-only suffix replay | — | 54 | 0 | 60 | 55 |

**On the same 54 groups, R passed the intervention criterion but failed the natural pair on 46.** This separates following a supplied state from correctly selecting the state after a wall edit. D and R each reproduced all 60 natural outputs under unchanged-state replay.

**Why a solver that ignores walls scores perfectly.** The 4A maps isolate a single critical collision. Replaying the remaining actions from the supplied cells on O1, we verified that none of the 60 control paths or 60 shifted paths encountered another interior wall. A post hoc rule that clips coordinates at the board edge and ignores interior walls reproduced every step of these continuations. It scored 54/54 on J and 0/54 on J2 in the matched subset. Even with a directional placebo, state following alone cannot establish environment-grounded state updating.

**Random legal injections.** A different starting cell exposed five of the 60 continuations to an interior wall. On those five cases D reached the correct endpoint on 5/5, R on 0/5 and coordinate-only replay on 0/5. On the other 55, the corresponding counts were 53, 47 and 55. This small post hoc split illustrates where the models differed. It cannot identify their internal computations. The random column scores a single endpoint, whereas J requires both arms to succeed.

## D field probes

Changing only the wall flag to Yes and releasing generation before the position made D stay on 60/60 examples. It reached the shifted endpoint on all 60. Changing only the position while retaining No also produced the shifted endpoint on 60/60. These controlled prefix edits demonstrate sensitivity to supplied text. They do not establish that the natural trajectory is the unique mediator of D's final answer.

## Reporting and reproduction

Use counts and descriptive differences. The frozen scorer resamples within 80 strata for 80 pairs and 54 strata for 54 matched interventions. Each stratum contains one group. Every draw repeats the original sample, so the collapsed intervals in the [raw output](debug-score.json) cannot measure uncertainty. Avoid significance claims. The full confirmation set and additional seeds were not run for D/R.

Run `python3 -B experiments/noema/debug/verify_debug.py` from the repository root. The [group records](groups.jsonl) contain final predictions, O1 geometry, target suffixes and selected intervention outputs. The script reconstructs the targets and checks the main counts against the frozen scores. Source archive SHA256 is `cd0dd1d0afdb401646c8fc98a75711f870071c36723ca317714e18d4bf25963a`.
