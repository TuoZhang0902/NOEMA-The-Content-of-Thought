"""Estimate the secondary change in overall final-answer accuracy across views."""
import json
from pathlib import Path
import numpy as np

def endpoints(label):
    raw = (Path("results") / label / "predictions.jsonl").read_text().splitlines()
    data = {}
    for line in raw:
        row = json.loads(line)
        key = row["family_id"], row["variant"]
        if key in data:
            raise ValueError("Repeated view")
        data[key] = (row["collision_step"], row["answer"] == row["gold"][-1])
    return data

one, two = endpoints("C1"), endpoints("C2")
assert one.keys() == two.keys() and len(one) == 1600
ids = sorted(set(k[0] for k in one))
assert len(ids) == 800
steps, delta = [], []
for family in ids:
    obs = [[run[family, view] for view in ("control","blocked")] for run in (one,two)]
    assert len(set(t for group in obs for t, _ in group)) == 1
    steps.append(obs[0][0][0])
    a, b = [sum(value for _,value in group) for group in obs]
    delta.append((b - a) * 50.)
steps, delta = np.array(steps), np.array(delta)
rng = np.random.default_rng(47761216)
draws = []
for t in range(1,5):
    vals = delta[steps==t]
    assert len(vals)==200
    draws.append(rng.multinomial(200, np.full(200, 1/200), size=10000) @ vals / 200)
print(json.dumps(dict(C1_correct=sum(v for t,v in one.values()), C2_correct=sum(v for t,v in two.values()),
                      views=len(one), C2_minus_C1_pp=float(delta.mean()),
                      ci95_pp=np.percentile(np.mean(draws,axis=0), [2.5,97.5]).tolist(),
                      method="Secondary pooled final accuracy. Paired stratified bootstrap, 10000 draws, seed 47761216."), indent=2))
