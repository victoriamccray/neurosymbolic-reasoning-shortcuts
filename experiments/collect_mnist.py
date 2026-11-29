"""Collects the JSON files written by run_mnist.py into results/mnist_runs.csv
(final metrics per run) and results/mnist_curves.csv (per-epoch curves).

    python experiments/collect_mnist.py <directory with run_mnist.py outputs>
"""
import glob, json, pathlib, sys
import pandas as pd

out = pathlib.Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)
runs, curves = [], []
for path in sorted(glob.glob(f"{sys.argv[1]}/*.json")):
    d = json.load(open(path))
    meta = {"architecture": d["arch"], "n_train": d["n_train"], "seed": d["seed"]}
    curves += [{**meta, **point} for point in d["curve"]]
    runs.append({**meta, "epochs": d["epochs"], "minutes_1_cpu_thread": round(d["seconds"] / 60, 1), **d["curve"][-1]})
pd.DataFrame(runs).drop(columns="epoch").round(4).to_csv(out / "mnist_runs.csv", index=False)
pd.DataFrame(curves).round(4).to_csv(out / "mnist_curves.csv", index=False)
print(pd.DataFrame(runs).groupby(["n_train", "architecture"])[
    ["train_task_accuracy", "test_task_accuracy", "train_concept_f1", "test_concept_f1"]].agg(["mean", "std"]).round(3))
