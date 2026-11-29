# Cell sources for reasoning_shortcuts.ipynb. Executed by build_notebook.py,
# which provides md(), code() and module_body().

md(r"""
# Right Answer, Wrong Reason: Reasoning Shortcuts in Neurosymbolic Learning

Neurosymbolic (NeSy) models split a task into two halves:

- a **neural** half, the *encoder*, that predicts **concepts** from raw input,
- a **symbolic** half that combines those concepts with a fixed, known rule to produce the final label.

A **concept** here is an intermediate, human-interpretable variable that the encoder predicts and the rule consumes: "this image shows the digit 3", "a pedestrian is present", "the light is red". Only the final label is supervised during training. The concepts are **latent**: nobody ever tells the model "this is a 3." This notebook is about what goes wrong when the label is the only signal.

**Central takeaway:** *a model can learn the right rule over concepts with unintended semantics.*

## A precise definition

Following Marconato, Teso, Vergari and Passerini (2023, NeurIPS, [arXiv:2305.19951](https://arxiv.org/abs/2305.19951)), a **reasoning shortcut (RS)** is a learned concept distribution that

1. attains **maximal or near maximal likelihood on the training objective**, and
2. **does not match the ground-truth concept distribution**.

Both conditions matter, and this notebook checks both. A model with low concept quality that has *not* reached its best achievable task performance is not evidence of a reasoning shortcut. It may be undertrained, or it may have **memorised its training set without generalising**. Section 2 shows how easy it is to confuse those cases, including in an earlier version of this notebook.

## Roadmap: slides to notebook

| Notebook section | Factor (Marconato et al., 2023) | Deck section |
|---|---|---|
| 1. Exhaustive three-concept XOR | Prior knowledge `K` | 2 · Structure |
| 2. MNIST-Addition, entangled vs disentangled, with held-out evaluation | Concept extractor architecture | 3 · Inspect |
| 3. Undertraining vs shortcut; Add + Multiply (cited, not reproduced) | Prior knowledge `K`, via multi-task learning | 4 · Constrain |
| (not isolated experimentally) | Learning objective: discussed from the literature in Section 3 | |
| 4. Driving scenario (transfer exercise) | Data structure and support | 5 · Transfer |
| 5. Evaluation checklist | all four | 6 · Measure |
| 6. Limitations and extensions | | |

Each experimental section opens with a **prediction checkpoint**: write down what you expect before running the cell.

## Running this notebook

Tested with Python 3.13, torch 2.15, torchvision 0.29, numpy 2.5, scikit-learn, pandas and matplotlib on a 4-core CPU with no GPU (see `requirements.txt`). Expected runtimes on that machine:

| Part | `FAST_MODE = True` | `FAST_MODE = False` |
|---|---|---|
| Section 1 (XOR) | under 1 s | under 1 s |
| Section 2 (MNIST, live runs) | about 2 min (1 seed, 40 epochs) | about 8 to 10 min (3 seeds, 100 epochs) |
| Section 4 (driving, 5 seeds x 4 weights) | about 10 s | about 20 s |

The larger-data MNIST runs and the 5-seed tables quoted in the text took longer than a class period, so their results are saved under `results/` and loaded as **static results**; `experiments/` contains the scripts that regenerate them. MNIST downloads automatically on first run (about 12 MB).
""")

code(r"""
FAST_MODE = False  # set to True for a lightweight run: 1 seed and 40 epochs in Section 2 (about 2 minutes)

import itertools
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import datasets

print(f"python {sys.version.split()[0]} | torch {torch.__version__} | torchvision {torchvision.__version__} | "
      f"numpy {np.__version__} | scikit-learn {sklearn.__version__} | pandas {pd.__version__}")

# Every experiment below sets its own seeds, so reruns reproduce the same numbers on the same machine.
torch.manual_seed(0)
np.random.seed(0)


def mean_std(frame, by, columns):
    # Formats each metric as 'mean ± std' across seeds.
    grouped = frame.groupby(by)[columns]
    means, stds = grouped.mean(), grouped.std(ddof=1).fillna(0)
    return means.round(3).astype(str) + " ± " + stds.round(3).astype(str)
""")

# ---------------------------------------------------------------- Section 1
md(r"""
## 1. Prior knowledge: Exclusive OR (XOR) over three binary concepts

Before any images or networks, we can show the underdetermination problem outright, with eight rows of a table.

Three binary concepts `G1, G2, G3` and a label `Y = G1 XOR G2 XOR G3`. The label is 1 when an odd number of concepts are on. There are only eight possible inputs and we show *all eight*: the data has **exhaustive concept support**, meaning every combination of concept values occurs. Marconato et al. state the consequence directly: *"it is impossible to pin down the ground-truth distribution even if all possible combinations of inputs are observed."*

Two terms we will use:

- A **concept assignment** is the set of concept values for one input, for example `(G1, G2, G3) = (0, 1, 1)`.
- A **concept mapping** is a rule for how an encoder reports concepts *for every input*: a function from the true concept values to the reported ones. The intended mapping is the identity. "Report `G1` and `G2` inverted, `G3` as is" is another mapping.

A mapping is **label optimal** if pushing every input through it and then through the rule reproduces every label. The question for this section: how many label-optimal mappings does XOR admit?

**Prediction checkpoint.** Consider mappings that invert some subset of the three concepts. Which subsets preserve every label?
""")

code(r"""
# The exhaustive ground-truth table: all 8 inputs, correctly labelled.
xor_table = pd.DataFrame(list(itertools.product((0, 1), repeat=3)), columns=["g1", "g2", "g3"])
xor_table["label"] = xor_table.g1 ^ xor_table.g2 ^ xor_table.g3
xor_table
""")

code(r"""
# Enumerate EVERY bit-flip mapping (all 8 subsets of concepts to invert) and check
# whether it reproduces the label on all 8 rows.
rows = []
for k in range(4):
    for flipped in itertools.combinations(["g1", "g2", "g3"], k):
        mapped = xor_table.copy()
        for concept in flipped:
            mapped[concept] = 1 - mapped[concept]
        preserves = ((mapped.g1 ^ mapped.g2 ^ mapped.g3) == xor_table.label).all()
        rows.append({"mapping": "identity" if not flipped else "flip " + " and ".join(flipped),
                     "concepts flipped": k, "preserves XOR on all 8 rows": bool(preserves)})
mappings = pd.DataFrame(rows)
mappings
""")

md(r"""
Exactly **four** of the eight bit-flip mappings are label optimal: the identity and the three pairwise flips. Every mapping that flips an odd number of concepts changes the parity and fails.

| Mapping | G1 | G2 | G3 | Preserves XOR? |
|---|---|---|---|---|
| Identity | | | | yes |
| Flip 1 and 2 | flip | flip | | yes |
| Flip 1 and 3 | flip | | flip | yes |
| Flip 2 and 3 | | flip | flip | yes |
| Flip all three | flip | flip | flip | no |

Each pairwise flip is wrong about two concepts on *every* row, yet the training objective scores it exactly as well as the intended mapping, with exhaustive data. This is factor 1, **prior knowledge**: the rule itself does not carry enough information to identify the concepts, and more data cannot change that. (We restricted attention to bit flips; mappings in general are any function from the 8 assignments to the 8 assignments, and rsbench's `count-rss` counts those at realistic sizes.)
""")

# ---------------------------------------------------------------- Section 2
md(r"""
## 2. Architecture: MNIST-Addition, entangled vs disentangled

Two MNIST digit images go in, the encoder predicts a digit for each (the concepts), and a fixed rule adds them to give the sum (the label). Only the sum is supervised.

The question here is about **architecture**: does it matter whether the encoder looks at the two images *separately* or *jointly*?

- A **disentangled** encoder applies the same small CNN to each image on its own. Its answer for an image cannot depend on what it was paired with.
- An **entangled** encoder stacks both images into one input to a shared trunk, with two output heads. Its answer for image 1 can depend on image 2.

Marconato et al. report that disentanglement alone drives reasoning-shortcut frequency close to zero under full data support.

### What changed from the earlier version of this notebook

The earlier version scored task accuracy and concept F1 **on the same 2,000 pairs it trained on**. A reviewer showed that on held-out pairs the entangled encoder's task accuracy drops sharply. A network that has memorised 2,000 training pairs can score near-perfect training accuracy without learning anything that transfers, so the earlier result could not separate a reasoning shortcut from ordinary overfitting. This version

- draws **training pairs from MNIST's training images** and **test pairs from MNIST's separate test images**,
- reports **training and held-out metrics separately**, as **learning curves** over epochs,
- uses **several seeds** and reports mean ± standard deviation,
- adds **larger training sets** (30,000 and 120,000 pairs), and
- applies an explicit **ceiling criterion** (below) before calling anything a shortcut.
""")

code(r"""
mnist_train = datasets.MNIST(root="./data", train=True, download=True)
mnist_test = datasets.MNIST(root="./data", train=False, download=True)
""")

code(module_body("mnist_addition.py") + r"""

train_images, train_labels = mnist_tensors(mnist_train)
test_images, test_labels = mnist_tensors(mnist_test)
# Held-out evaluation set: 20 pairs of each of the 100 digit combinations, built from TEST images only.
test_pairs = build_exhaustive_pairs(test_labels, replicas_per_combo=20, seed=1000)
print(f"held-out test pairs: {len(test_pairs)} (images never seen in training)")
""")


md(r"""
### An explicit ceiling criterion

Condition 1 of the definition says the model is (near) optimal on the training objective. Training accuracy alone cannot tell us that in a useful way, because a network can reach 100% on its training pairs by memorising them. We therefore require all three of the following before calling a low concept score a reasoning shortcut:

1. **Fit:** training task accuracy is at least 0.99.
2. **Plateau:** the median held-out task accuracy over the last 5 epochs is within **0.01** (one percentage point) of the median over the 5 epochs before.
3. **Ceiling:** the plateaued held-out task accuracy is within 0.02 of a **reference ceiling**: what a model with grounded concepts reaches on the same data. We use the disentangled encoder trained on the same pairs, whose concept F1 we can verify directly.

A model that passes 1 and 2 but fails 3 is *not* demonstrating a reasoning shortcut by this standard: its low concept quality is confounded with poor generalisation.

**How the plateau test was chosen, and what it does not show.**

- *The criterion was revised after we looked at the learning curves.* Our first version required the held-out accuracy to vary by less than 0.01 (max minus min) over the last 10 epochs. Two curves failed it for reasons that were not training progress. One static run (disentangled, 2,000 pairs, seed 2) has a transient Adam loss spike at epochs 94 to 97 that recovers by epoch 98. On a 2,000-pair test set, held-out accuracy also jitters by about ±0.005 from epoch to epoch. Because the threshold was set after seeing the held-out curves, it is an **exploratory** working rule, not a pre-registered test: the same held-out pairs informed the criterion and are used to report results. Confirmatory work should choose such criteria on a separate validation set and evaluate once on an untouched test set.
- *Why medians rather than means:* a median over 5 epochs ignores a one- or two-epoch spike, while a mean is pulled by it. With the median rule every run in `results/` passes, and the largest drift is 0.0085.
- *Why 5-epoch windows:* the 120,000-pair runs train for only 20 epochs, so a 10-epoch window would compare against the first epochs of training.
- *A plateau is local evidence only.* It indicates that held-out accuracy has recently stabilized under the current training configuration. It does **not** show that the model has reached a global optimum of the training objective; a different optimiser, schedule or initialisation might do better.
""")

code(r"""
def ceiling_check(curve, reference_test_accuracy, window=5, fit=0.99, plateau_tol=0.01, ceiling_tol=0.02):
    curve = pd.DataFrame(curve).sort_values("epoch")
    last = curve.iloc[-1]
    held_out = curve.test_task_accuracy.to_numpy()
    drift = abs(np.median(held_out[-window:]) - np.median(held_out[-2 * window:-window]))
    checks = {
        "fit (train acc >= 0.99)": last.train_task_accuracy >= fit,
        "plateau (median moved < 0.01)": drift < plateau_tol,
        "ceiling (within 0.02 of reference)": last.test_task_accuracy >= reference_test_accuracy - ceiling_tol,
    }
    checks["condition 1 established"] = all(checks.values())
    return checks
""")

md(r"""
### Live run: 2,000 training pairs

Training set: all 100 digit combinations, 20 pairs each, from MNIST's *training* images (the same size as the earlier version of this notebook). Every epoch we log task accuracy and concept F1 on the training pairs and on the 2,000 held-out pairs.

**Prediction checkpoint.** For each encoder, will held-out task accuracy match training task accuracy? Will held-out concept F1 match training concept F1?
""")

code(r"""
LIVE_SEEDS = [0] if FAST_MODE else [0, 1, 2]
LIVE_EPOCHS = 40 if FAST_MODE else 100
torch.set_num_threads(max(1, torch.get_num_threads()))

live_runs, live_curves, live_encoders = [], [], {}
for architecture, encoder_cls in [("disentangled", DisentangledEncoder), ("entangled", EntangledEncoder)]:
    for seed in LIVE_SEEDS:
        train_pairs = build_exhaustive_pairs(train_labels, replicas_per_combo=20, seed=seed)
        start = time.time()

        def log(point, architecture=architecture, seed=seed):
            if point["epoch"] % 10 == 0:
                print(f"  {architecture:12s} seed {seed} epoch {point['epoch']:3d} | loss {point['train_loss']:.3f} | "
                      f"task acc train {point['train_task_accuracy']:.3f} held-out {point['test_task_accuracy']:.3f} | "
                      f"concept F1 train {point['train_concept_f1']:.3f} held-out {point['test_concept_f1']:.3f}")

        encoder, curve = train_addition_model(encoder_cls, train_images, train_labels, train_pairs,
                                               test_images, test_labels, test_pairs,
                                               epochs=LIVE_EPOCHS, seed=seed, log=log)
        print(f"{architecture} seed {seed} done in {time.time() - start:.0f} s")
        live_encoders[(architecture, seed)] = encoder
        live_curves += [{"architecture": architecture, "seed": seed, **point} for point in curve]
        live_runs.append({"architecture": architecture, "seed": seed, **curve[-1]})

live_runs = pd.DataFrame(live_runs)
live_curves = pd.DataFrame(live_curves)
mean_std(live_runs, "architecture",
         ["train_task_accuracy", "test_task_accuracy", "train_concept_f1", "test_concept_f1"])
""")

code(r"""
figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
colors = {"disentangled": "tab:blue", "entangled": "tab:red"}
for (architecture, seed), run in live_curves.groupby(["architecture", "seed"]):
    for axis, metric in zip(axes, ["task_accuracy", "concept_f1"]):
        axis.plot(run.epoch, run[f"train_{metric}"], color=colors[architecture], alpha=0.5, linestyle="--",
                  label=f"{architecture}, train" if seed == LIVE_SEEDS[0] else None)
        axis.plot(run.epoch, run[f"test_{metric}"], color=colors[architecture],
                  label=f"{architecture}, held-out" if seed == LIVE_SEEDS[0] else None)
axes[0].set(title="Task accuracy (sum correct)", xlabel="epoch", ylim=(0, 1.02))
axes[1].set(title="Concept F1 (digit identities)", xlabel="epoch", ylim=(0, 1.02))
axes[0].legend(fontsize=8)
figure.suptitle("Learning curves, 2,000 training pairs (dashed: training pairs; solid: held-out pairs)")
figure.tight_layout()
plt.show()

reference = live_runs[live_runs.architecture == "disentangled"].test_task_accuracy.mean()
pd.DataFrame({f"{a} seed {s}": ceiling_check(live_curves[(live_curves.architecture == a) & (live_curves.seed == s)].to_dict("records"), reference)
              for a, s in live_encoders})
""")

md(r"""
**Reading it.** Both encoders fit their 2,000 training pairs perfectly. They separate on held-out pairs:

- **Disentangled:** held-out task accuracy about 0.94 and held-out concept F1 about 0.97. The concepts are grounded and they transfer.
- **Entangled:** held-out task accuracy only about 0.65, and held-out concept F1 about 0.47. Both curves plateau early and stay there.

So **held-out task accuracy does flag the entangled model**. The earlier version of this notebook missed this because it scored the training pairs. On the training pairs alone the entangled model does look like a textbook shortcut: perfect task accuracy, concept F1 about 0.54. But it fails the ceiling criterion: its held-out accuracy is about 0.3 below the reference. Its low concept score is mixed up with memorisation, and this run alone cannot tell the two apart.
""")

md(r"""
### Static results: does more data close the gap?

If the entangled encoder's problem were only memorisation, more training pairs should fix its concepts along with its task accuracy. We trained it on 15 and 60 times as many pairs. These runs take too long for class, so we load their saved results (`results/mnist_runs.csv`, produced by `experiments/run_mnist.py`).

**Training configurations differ by size**, to keep compute manageable: 2,000 pairs for 100 epochs (5 seeds), 30,000 pairs for 30 epochs (3 seeds), and 120,000 pairs for 20 epochs (3 seeds, entangled only; the disentangled 30,000-pair run serves as the reference ceiling). Larger sets take more optimiser steps per epoch, and every run passes the plateau test, but the 120,000-pair runs do not have their own disentangled reference and are still trained for the fewest epochs.
""")

code(r"""
static_runs = pd.read_csv("results/mnist_runs.csv")
static_curves = pd.read_csv("results/mnist_curves.csv")
static_table = mean_std(static_runs, ["n_train", "architecture"],
                        ["epochs", "train_task_accuracy", "test_task_accuracy", "train_concept_f1", "test_concept_f1"])
static_table["seeds"] = static_runs.groupby(["n_train", "architecture"]).seed.count()
static_table
""")

code(r"""
figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for (n_train, architecture), group in static_curves.groupby(["n_train", "architecture"]):
    mean_curve = group.groupby("epoch")[["test_task_accuracy", "test_concept_f1"]].mean()
    style = {2000: ":", 30000: "--", 120000: "-"}[n_train]
    for axis, metric in zip(axes, ["test_task_accuracy", "test_concept_f1"]):
        axis.plot(mean_curve.index, mean_curve[metric], style, color=colors[architecture],
                  label=f"{architecture}, {n_train:,} pairs")
axes[0].set(title="Held-out task accuracy", xlabel="epoch", ylim=(0.4, 1.0))
axes[1].set(title="Held-out concept F1", xlabel="epoch", ylim=(0.4, 1.0))
axes[1].legend(fontsize=8)
figure.suptitle("Static results: mean over seeds, held-out pairs only")
figure.tight_layout()
plt.show()
""")

md(r"""
**Reading it.** Held-out results, mean over seeds (5 seeds at 2,000 pairs, 3 seeds otherwise):

| Training pairs | Encoder | Held-out task acc. | Held-out concept F1 |
|---|---|---|---|
| 2,000 | disentangled | 0.944 | 0.972 |
| 2,000 | entangled | 0.648 | 0.473 |
| 30,000 | disentangled (reference ceiling) | 0.978 | 0.989 |
| 30,000 | entangled | 0.853 | 0.520 |
| 120,000 | entangled | 0.904 | 0.531 |

As the training set grows 60-fold, the entangled encoder's held-out **task accuracy climbs** from 0.65 to 0.90, closing most of the gap to the 0.98 reference. Its held-out **concept F1 barely moves**, from 0.47 to 0.53. The disentangled encoder's concepts are near-perfect at every size.

A defensible interpretation:

1. **Persistent semantic misalignment.** More data substantially improves the entangled encoder's held-out task accuracy (0.853 at 30,000 pairs, 0.904 at 120,000), while its concept F1 stays near 0.52. If the concept deficit were only memorisation, more data should have repaired the concepts along with the label; it did not.
2. **The task-performance ceiling is not yet established.** The larger entangled runs fail *two* parts of the criterion. Their mean **training** task accuracy is 0.972 (30,000 pairs) and 0.952 (120,000 pairs), below the 0.99 fit threshold, and their held-out task accuracy remains below the disentangled reference (0.853 versus 0.978 at 30,000 pairs; 0.904 at 120,000, still about 0.07 short). These results demonstrate persistent semantic misalignment but do not yet establish that the entangled encoder has reached the task-performance ceiling, and so do not by themselves establish a reasoning shortcut in the strict two-condition sense.

This is the general lesson of the section: state the mechanism you claim, then run the test that could contradict it, and report what the test actually shows.
""")

md(r"""
### Reading the entangled encoder's concepts

The confusion matrix below is computed on **held-out** pairs from the live run. One row per true digit; each row sums to 1 and shows how that digit's images were distributed over the encoder's answers.
""")

code(r"""
def held_out_confusion(encoder):
    return evaluate(encoder, test_images, test_labels, test_pairs)["concept_confusion"]


figure, axes = plt.subplots(1, 2, figsize=(12, 5.4))
for axis, architecture in zip(axes, ["disentangled", "entangled"]):
    confusion = held_out_confusion(live_encoders[(architecture, LIVE_SEEDS[0])])
    rows = confusion / confusion.sum(axis=1, keepdims=True)
    image = axis.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for t in range(10):
        for p in range(10):
            axis.text(p, t, f"{rows[t, p]:.2f}", ha="center", va="center", fontsize=7,
                      color="white" if rows[t, p] > 0.5 else "#333")
    axis.set(xlabel="predicted digit", ylabel="true digit", xticks=range(10), yticks=range(10),
             title=f"{architecture}: held-out concept confusion")
figure.colorbar(image, ax=axes, label="fraction of row", shrink=0.8)
plt.show()
""")

md(r"""
The disentangled matrix is a bright diagonal. The entangled matrix has a diagonal of roughly one half, with the remainder spread thinly over the other digits rather than concentrated on one or two confusions. There is no stable alternative digit mapping to point to: an entangled head's answer for an image depends on which image it was paired with, so averaged over many pairings the errors look close to uniform.
""")

# ---------------------------------------------------------------- Section 3
md(r"""
## 3. Undertraining, memorisation, and a second rule

Low concept quality alongside below-ceiling task performance is ambiguous. It fits a reasoning shortcut, but it equally fits a network that has not converged, or one that memorised its training pairs. The check is always the same: confirm that **held-out** task performance has reached its ceiling and stopped improving before reading anything into a low concept score.

### Multi-task learning: addition and multiplication (cited, not reproduced)

Marconato et al. report a mitigation experiment on MNIST-AddMul under **restricted data support** (only some digit-pair combinations are observed):

| Setup | Concept F1 |
|---|---|
| Addition supervision alone | about 0% |
| Addition **and** multiplication supervision | about 99.8% |

Why would a second task help? Knowing only the **sum** of two digits leaves several pairs (`3+6`, `4+5`, `2+7`, ...). Knowing the **sum and the product** pins the unordered pair down: `d1` and `d2` are the roots of `x^2 - (sum)x + (product) = 0`. The second relationship removes concept mappings that the first left open.

**Which factor is this?** Marconato et al. (2023) place multi-task learning under **knowledge-based mitigation** (Section 5.1): training on both tasks amounts to the logical conjunction of the two tasks' prior knowledge (their Proposition 4, under assumptions A1 and A2). So this example belongs to **prior knowledge `K`**, like the XOR section.

**The learning objective factor** is part of the theory but is not isolated by any experiment here. Marconato et al. (2023, §5.3) discuss objective-based mitigation, such as reconstruction penalties; this notebook covers it through the literature and do not isolate it experimentally.

**We cite this result rather than reproduce it.** Our attempts at the addition-only arm under restricted support never reached ceiling task accuracy, so a local number would have failed condition 1 and shown an optimisation failure rather than a shortcut. Reproducing it end to end is listed in Section 6.
""")

# ---------------------------------------------------------------- Section 4
md(r"""
## 4. A driving scenario (transfer exercise)

Sections 1 and 2 were controlled demonstrations. This section is a **transfer exercise**: does the intuition still bite in a small, safety-flavoured perception setting? It is a simulator built for teaching, so read its numbers as properties of this simulator, not of driving in general.

Two concepts, `pedestrian_present` and `light_is_red`, are each observed through a noisy 2-dimensional sensor reading. The rule is **STOP if either concept is true** (an `OR`). Only the STOP/GO decision is labelled.

In training the two concepts are **confounded**: they are the same event, so every scene is either (no pedestrian, green) → GO or (pedestrian, red) → STOP. The light sensor is also much noisier (noise 1.2 vs 0.3).

Each encoder is a separate small network; **the two encoders share no parameters**.

**Prediction checkpoint.** After training on the confounded data with no concept supervision, what will the light encoder predict on a scene with a red light and no pedestrian?
""")

code(module_body("driving.py"))

code(r"""
DRIVING_SEEDS = [0, 1, 2, 3, 4]


def driving_run(weight, seed):
    # Fresh data and a fresh initialisation per seed. Three evaluation sets:
    #   train    : the confounded training scenes
    #   id_test  : NEW confounded scenes (held-out, same distribution as training)
    #   ood_test : scenes with pedestrian and light sampled INDEPENDENTLY, so all four
    #              concept combinations appear, including GO scenes
    train = make_confounded_driving_data(500, seed=100 + seed)
    id_test = make_confounded_driving_data(2000, seed=200 + seed)
    ood_test = make_independent_driving_data(2000, seed=300 + seed)
    encoders = train_driving_model(*train, concept_supervision_weight=weight, seed=seed)
    return [{"weight": weight, "seed": seed, "split": split, **evaluate_driving_model(*encoders, *data)}
            for split, data in [("train", train), ("id_test", id_test), ("ood_test", ood_test)]]


start = time.time()
no_supervision = pd.DataFrame([row for seed in DRIVING_SEEDS for row in driving_run(0.0, seed)])
print(f"5 seeds trained in {time.time() - start:.1f} s")
mean_std(no_supervision, "split", ["task_accuracy", "pedestrian_f1", "light_f1", "mean_p_red"])
""")

md(r"""
**Reading it.** Held-out in-distribution task accuracy is about 0.99, the ceiling the pedestrian sensor noise permits, and it holds on new confounded scenes, not only the training ones. Pedestrian F1 is about 0.99. Light F1 is **0.000** on every seed.

The light encoder has **not** stayed at its random initialisation. Its mean predicted probability of a red light is below 0.001: it has *learned*, confidently, that the light is never red. The mechanism:

- On **GO** scenes (no pedestrian, green), `P(GO) = P(no pedestrian) x P(not red)`, so the loss actively pushes the light encoder toward "not red".
- On **STOP** scenes, the pedestrian encoder already makes `P(STOP)` close to 1, so the `OR` passes almost no gradient back to the light encoder.

The only consistent pressure on the light encoder says "not red", so it converges to a **degenerate concept representation**: a constant, confident, wrong answer. That is a misaligned concept, not an untrained one.
""")

md(r"""
### The shift test, cell by cell

An earlier version of this notebook tested on scenes where the two concepts were forced to *disagree*. Under the `OR` rule both disagreement cells are STOP scenes, so that test set contained **no GO scenes at all**, and a model that always says STOP would have scored 100%. The test below samples the two concepts **independently**, so all four combinations appear, and reports accuracy in each cell separately.
""")

code(r"""
cell_columns = [c for c in no_supervision.columns if c.startswith("acc[")]
ood = no_supervision[no_supervision.split == "ood_test"]
summary = mean_std(ood, "weight", ["task_accuracy"] + cell_columns).T
summary.columns = ["no supervision (5 seeds)"]
summary
""")

md(r"""
Three cells are fine (about 0.99). The fourth, **red light with no pedestrian**, is at about **0.02**: the model drives through red lights, because it never learned what one is. Overall shift accuracy is about 0.74, and the four-cell breakdown shows exactly where the quarter of errors sits. In-distribution accuracy gave no hint of this.
""")

md(r"""
### Mitigation: concept supervision, and what it costs

Adding a loss on the true concept labels gives the light encoder a direct training signal that does not pass through the `OR`. (Marconato et al., 2023, §5.2, class concept supervision as a **data-based** mitigation.) We sweep its weight λ over 0, 0.2, 0.5 and 1.0, with 5 seeds each.

**Prediction checkpoint.** As λ rises, what happens to (a) light F1, (b) shift accuracy, (c) in-distribution accuracy?
""")

code(r"""
start = time.time()
sweep = pd.DataFrame([row for weight in [0.0, 0.2, 0.5, 1.0] for seed in DRIVING_SEEDS
                      for row in driving_run(weight, seed)])
print(f"20 runs in {time.time() - start:.1f} s")

id_view = mean_std(sweep[sweep.split == "id_test"], "weight", ["task_accuracy", "light_f1"])
ood_view = mean_std(sweep[sweep.split == "ood_test"], "weight",
                    ["task_accuracy", "acc[no pedestrian, green]", "acc[no pedestrian, red]"])
table = pd.concat({"in-distribution (held-out)": id_view, "shift test (independent concepts)": ood_view}, axis=1)
table
""")

code(r"""
agg = sweep.groupby(["weight", "split"]).agg(["mean", "std"])
figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for split, label, style in [("id_test", "in-distribution (held-out)", "o-"), ("ood_test", "shift test, all scenes", "s-")]:
    a = agg.xs(split, level="split")
    axes[0].errorbar(a.index, a[("task_accuracy", "mean")], a[("task_accuracy", "std")], fmt=style, capsize=3, label=label)
a = agg.xs("ood_test", level="split")
axes[0].errorbar(a.index, a[("acc[no pedestrian, green]", "mean")], a[("acc[no pedestrian, green]", "std")],
                 fmt="^--", capsize=3, label="shift test, GO scenes only")
axes[0].set(xlabel="concept supervision weight λ", ylabel="task accuracy", ylim=(0.6, 1.01), title="Task accuracy")
axes[0].legend(fontsize=8)
a = agg.xs("id_test", level="split")
axes[1].errorbar(a.index, a[("light_f1", "mean")], a[("light_f1", "std")], fmt="o-", capsize=3, label="light F1")
axes[1].errorbar(a.index, a[("pedestrian_f1", "mean")], a[("pedestrian_f1", "std")], fmt="s-", capsize=3, label="pedestrian F1")
axes[1].set(xlabel="concept supervision weight λ", ylabel="F1 (held-out)", ylim=(-0.03, 1.03), title="Concept quality")
axes[1].legend(fontsize=8)
figure.suptitle("Driving: concept supervision sweep (mean ± std over 5 seeds)")
figure.tight_layout()
plt.show()
""")

md(r"""
**Reading it.** As λ rises, light F1 climbs from 0 to about 0.6 and overall shift accuracy rises from about 0.74 to about 0.84, mostly because red-light-only scenes go from about 0.02 to about 0.5. In-distribution accuracy falls from about 0.99 to about 0.93, and **GO scenes** get worse in both test sets.

**Why there is a trade-off here.** It is *not* that the two losses compete for shared capacity: the encoders share no parameters. The mechanism is specific to this simulator:

1. The light sensor is noisy. Even a perfectly trained light encoder can only be right about 70% of the time (with noise 1.2, the best achievable accuracy is roughly Φ(√2 / 2.4) ≈ 0.72).
2. Supervision makes the light encoder actually *predict* red sometimes, so it now produces **false red-light predictions** on some green-light scenes.
3. The `OR` rule turns any red-light prediction into STOP.
4. So GO scenes become **false STOPs**.

The counts confirm it: at λ = 1, almost all held-out in-distribution errors are false STOPs on GO scenes (next cell). The unsupervised model avoided these errors only by never predicting red at all, which is exactly what fails on the shift test.

So this trade-off comes from **sensor uncertainty combined with a symbolic OR**, not from concept supervision in general. With a cleaner light sensor the cost would shrink. Whether the exchange is worth it depends on how often deployment breaks the confound, which is a fact about the world rather than about the model.
""")

code(r"""
errors = sweep[sweep.split == "id_test"].groupby("weight")[["num_errors", "false_stop_errors"]].sum()
errors["share of errors that are false STOPs"] = (errors.false_stop_errors / errors.num_errors).round(3)
errors.rename(columns={"num_errors": "errors (5 seeds x 2000 scenes)", "false_stop_errors": "false STOPs on GO scenes"})
""")

md(r"""
### Try it yourself

The slider trains one model at a chosen λ and prints the per-cell breakdown. Try λ = 0 and λ = 1 first, then something in between, and check every number, not just one.

**Limitation.** We have not run a matched conventional (non-symbolic) model on the same data, so we cannot yet say how much of the shift-test failure is specific to the symbolic `OR` rather than to the confound itself. Section 6 lists this control.
""")

code(r"""
try:
    import ipywidgets as widgets

    def run_driving_mitigation_experiment(concept_supervision_weight=0.0, seed=0):
        results = pd.DataFrame(driving_run(concept_supervision_weight, seed)).set_index("split")
        display(results[["task_accuracy", "pedestrian_f1", "light_f1", "mean_p_red"] + cell_columns].round(3).T)

    widgets.interact_manual(
        run_driving_mitigation_experiment,
        concept_supervision_weight=widgets.FloatSlider(min=0.0, max=1.0, step=0.1, value=0.0, description="λ"),
        seed=widgets.IntSlider(min=0, max=4, value=0, description="seed"),
    )
except ImportError:
    print("ipywidgets is not installed; call driving_run(weight, seed) directly instead.")
""")

# ---------------------------------------------------------------- Section 5
md(r"""
## 5. Evaluation checklist

"Did the model work?" is several separate questions. Before trusting a NeSy model's concepts, check:

- [ ] **Is task performance evaluated on held-out data?** Training accuracy cannot separate a shortcut from memorisation (Section 2).
- [ ] **Has held-out task accuracy reached its ceiling and stopped improving?** If not, you may be looking at undertraining or overfitting, not a reasoning shortcut (Sections 2 and 3).
- [ ] **Does the rule, the architecture or the data structurally permit an alternative concept mapping?** XOR does (Section 1); the same rule and data can be shortcut-prone or not depending on architecture (Section 2).
- [ ] **Is "constraint satisfaction" informative, or guaranteed by construction?** When the rule is applied directly to the network's own beliefs, it always holds. It is a plumbing check, not a validation.
- [ ] **Is concept F1 reported per concept?** Averaging a healthy concept with a collapsed one hides the collapse (Section 4).
- [ ] **Does the shift test contain every concept combination, scored per cell?** A shift set with only one label can be passed by a constant predictor (Section 4).
- [ ] **Are results reported over several seeds, with spread?** Shortcuts are alternative optima; one run can mislead.
- [ ] **If a mitigation improved concept quality, did anything else get worse, and why?** Name the mechanism and test it (Section 4).

Calling a shortcut's concepts "meaningless" overstates the case. They are better described as **misaligned with the semantics we intended**, often confidently and consistently so.
""")

# ---------------------------------------------------------------- Section 6
md(r"""
## 6. Limitations and extensions

What this notebook does **not** establish, stated so a reader does not have to infer it:

- **Add + Multiply is cited, not reproduced** (Section 3). Reproducing the restricted-support MNIST-AddMul result end to end is the most valuable missing experiment.
- **The learning objective factor is not isolated experimentally.** Objective-based mitigations such as reconstruction penalties (Marconato et al., 2023, §5.3) are discussed, not run.
- **No matched conventional control for driving.** A non-symbolic classifier trained on the same confounded data would show how much of the shift-test failure is specific to the symbolic rule.
- **The driving trade-off is simulator-specific.** It depends on the light-sensor noise level we chose.
- **Small models and datasets.** Everything runs on a laptop CPU. The phenomena are documented at scale in rsbench (Bortolotti et al., 2024).

Natural extensions: repeat the experiments with **DeepProbLog**, one of the NeSy architectures studied directly by Marconato et al., in place of the hand-written `symbolic_sum_distribution` and `symbolic_or_distribution`; and run rsbench's `count-rss` on the XOR and addition rules.
""")
