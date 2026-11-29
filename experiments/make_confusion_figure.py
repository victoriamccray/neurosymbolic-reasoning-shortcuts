"""Regenerates slides/assets/entangled_confusion.png from a run_mnist.py JSON
(held-out confusion of the entangled encoder).

    python experiments/make_confusion_figure.py entangled_1200_0.json
"""
import json, sys, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = json.load(open(sys.argv[1]))
confusion = np.array(run["test_confusion"])
rows = confusion / confusion.sum(axis=1, keepdims=True)
figure, axis = plt.subplots(figsize=(6.5, 6))
image = axis.imshow(rows, cmap="Blues", vmin=0, vmax=1)
for t in range(10):
    for p in range(10):
        axis.text(p, t, f"{rows[t, p]:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if rows[t, p] > 0.5 else "#333")
axis.set_xlabel("Predicted digit", fontsize=12)
axis.set_ylabel("True digit", fontsize=12)
axis.set_title(f"Entangled encoder, HELD-OUT pairs ({run['n_train']:,} training pairs)\n"
               "(fraction of each true digit's images, by predicted digit)", fontsize=10)
axis.set_xticks(range(10)); axis.set_yticks(range(10))
figure.colorbar(image, ax=axis, label="fraction of row")
out = pathlib.Path(__file__).resolve().parent.parent / "slides/assets/entangled_confusion.png"
figure.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
