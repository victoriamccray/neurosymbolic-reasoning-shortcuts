"""Driving sweep: 4 supervision weights x 5 seeds. Writes results/driving_sweep.csv.

    python experiments/run_driving.py
"""
import sys, time
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from driving import *

SEEDS = [0, 1, 2, 3, 4]
WEIGHTS = [0.0, 0.2, 0.5, 1.0]
rows = []
t = time.time()
for weight in WEIGHTS:
    for seed in SEEDS:
        train = make_confounded_driving_data(500, seed=100 + seed)
        id_test = make_confounded_driving_data(2000, seed=200 + seed)
        ood_test = make_independent_driving_data(2000, seed=300 + seed)
        enc = train_driving_model(*train, concept_supervision_weight=weight, seed=seed)
        for split, data in [("train", train), ("id_test", id_test), ("ood_test", ood_test)]:
            r = evaluate_driving_model(*enc, *data)
            rows.append({"weight": weight, "seed": seed, "split": split, **r})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
agg = df.groupby(["weight", "split"]).agg(["mean", "std"]).drop(columns="seed")
print(agg.round(3).to_string())
out = __file__.rsplit("/", 2)[0] + "/results/driving_sweep.csv"
df.round(4).to_csv(out, index=False)
print("time", time.time() - t)
