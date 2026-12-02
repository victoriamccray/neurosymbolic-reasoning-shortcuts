# Neurosymbolic Reasoning Shortcuts

Educational materials for exploring reasoning shortcuts and concept
grounding in neurosymbolic learning.

## Interactive lesson

**Right Answer, Wrong Reason: Reasoning Shortcuts in Neurosymbolic Learning**

If a model gets the right answer, how do we know it learned the
concepts we intended?

A *reasoning shortcut* is a learned concept distribution that attains maximal
or near maximal likelihood on the training objective while diverging from
ground truth concept semantics. Both conditions are required: a low concept
score on its own is equally consistent with an undertrained model, which is an
ordinary engineering failure with an ordinary fix. Telling those apart is what
these materials teach.

## Learning goals

Learners will:

- explain reasoning shortcuts in neurosymbolic learning
- distinguish task performance from concept quality
- evaluate learned concept grounding
- investigate why additional data may not eliminate reasoning shortcuts
- experiment with mitigation strategies such as concept supervision
  and multi-task learning
- examine implications for out-of-distribution generalization

## Materials

### Interactive lesson

`slides/deck.html` is a 25 slide reveal.js deck in eight sections: Puzzle,
Structure, Inspect, Constrain, Transfer, Measure, Position, Challenge. It
opens on Clever Hans as a cross-domain hook and closes on a learner challenge.
Three backup slides follow for questions: the BDD-OIA driving corpus, related
frameworks, and an efficiency note.

`slides/spotlight_talk.html` is an 18 slide version of the same deck for the
15 minute spotlight talk, with two or three slides for each worked example,
ending on the learner challenge with funding acknowledgements, followed by a
references slide. Press `S` for speaker notes; a printable copy is in
`slides/spotlight_talk_notes.md`.

It is a single self-contained file. Every stylesheet, script and image is
inlined, so it needs no other file, no build step and no network access. Open
it from anywhere, including straight out of a ZIP archive.

```
# macOS / Linux
open slides/deck.html

# Windows
start slides/deck.html
```

Press `S` for speaker notes and `Esc` for the slide overview.

### Notebook

`reasoning_shortcuts.ipynb` is a hands-on notebook for creating, detecting and
mitigating reasoning shortcuts. Every diagnostic in the deck is runnable here
end to end, and the notebook opens with a roadmap mapping its sections to the
deck's.

```
pip install -r requirements.txt
jupyter notebook reasoning_shortcuts.ipynb
```

Tested with Python 3.13, torch 2.15 and torchvision 0.29 on a 4-core CPU with
no GPU. A full run takes about 10 minutes; set `FAST_MODE = True` in the first
code cell for a lightweight run of about 2 minutes (one seed, fewer epochs).
Training cells print progress every 10 epochs. MNIST downloads automatically on
first run via `torchvision.datasets`, so the `data/` directory is not tracked.

### Static results and experiment scripts

The multi-seed and larger-data runs take longer than a class period, so their
outputs are saved under `results/` and the notebook loads them:

| File | Contents | Produced by |
| --- | --- | --- |
| `results/mnist_runs.csv` | final train and held-out metrics per run | `experiments/run_mnist.py`, `experiments/collect_mnist.py` |
| `results/mnist_curves.csv` | per-epoch learning curves | same |
| `results/driving_sweep.csv` | supervision sweep, 4 weights x 5 seeds | `experiments/run_driving.py` |

`experiments/driving.py` and `experiments/mnist_addition.py` hold the model
and evaluation code. `experiments/build_notebook.py` inlines that same code into
the notebook, so the notebook and the static results cannot drift apart.

### Case study

An autonomous driving example connecting the phenomenon to real world
perception, presented as an application and transfer exercise rather than a
fourth controlled demonstration.

## What the materials cover

The lesson examines the four factors that Marconato et al. (2023) identify as
governing whether a reasoning shortcut exists, using interactive experiments
and literature-based examples. Following the paper's Section 5, multi-task
learning (Add and Multiply) counts as prior knowledge and concept supervision
as a data-based mitigation; the learning objective is covered from the
literature rather than isolated experimentally.

| Factor | Worked example | Diagnostic |
| --- | --- | --- |
| Prior knowledge `K` | XOR over three binary concepts, exhaustive | enumerate the label optimal mappings of the rule |
| Concept extractor architecture | MNIST-Addition | swap encoder with data and rule held fixed, check the held-out ceiling, read the confusion matrix |
| Prior knowledge `K`, via multi-task learning (Marconato et al., 2023, §5.1) | Add and Multiply (cited, not reproduced) | add a second rule over the same concepts |
| Learning objective | discussed from the literature (e.g. reconstruction penalties, Marconato et al., 2023, §5.3), not isolated experimentally | n/a |
| Data structure and support | driving scenario | per concept F1 plus a shift test containing all four concept combinations, scored per cell |

Headline results (held-out data, mean ± sd over seeds):

- **XOR:** four label optimal bit-flip mappings, so the rule alone cannot
  identify the concepts.
- **MNIST-Addition:** the disentangled encoder reaches held-out concept F1
  0.97 to 0.99. The entangled encoder's held-out task accuracy rises from 0.65
  to 0.90 as training pairs grow from 2,000 to 120,000, while its held-out
  concept F1 stays at 0.47 to 0.53. This demonstrates persistent semantic
  misalignment, but entangled accuracy stays below the grounded reference
  (0.90 vs 0.98), so it does not yet establish that the entangled encoder has
  reached the task-performance ceiling.
- **Driving:** in-distribution accuracy is 0.991 while light F1 is 0.000. The
  light encoder learns a constant "never red", and on a shift test with all four
  concept combinations, red-light-only scenes score 0.02 (0.743 overall).
  Concept supervision raises overall shift accuracy to 0.837 and lowers GO-scene
  accuracy from 0.991 to 0.873. Nearly all the new errors are false STOPs: the
  noisy light sensor produces false reds, and the `OR` rule turns each one into
  STOP.

High training task accuracy coexists with poor concept quality in these
examples, but it is not at ceiling everywhere: the entangled encoder's mean
training accuracy is 0.972 at 30,000 pairs and 0.952 at 120,000, below the
0.99 fit threshold. Held-out task accuracy flags the MNIST case, and only the
per-cell shift test exposes the driving case.

## Revisions after review

- MNIST metrics are now computed on held-out pairs built from MNIST's separate
  test images, reported next to training metrics, with learning curves, larger
  training sets, 3 to 5 seeds, and an explicit ceiling criterion. The earlier
  claim that task accuracy flagged none of the shortcuts has been withdrawn.
- The driving light encoder is now described as a learned, degenerate concept
  ("never red"), not as weights near their random initialisation.
- The supervision trade-off is now attributed to sensor noise combined with
  the symbolic `OR`, not to shared capacity (the encoders share no parameters).
- The old shift test held only STOP scenes. It is replaced by an independently
  sampled test containing all four concept combinations, scored per cell.
- The MNIST ceiling criterion is explicit: training accuracy ≥ 0.99, a plateau
  (median held-out accuracy over the last 5 epochs within 0.01 of the 5 before),
  and held-out accuracy within 0.02 of a grounded reference. The plateau test
  was revised after inspecting the held-out learning curves (it originally used
  a 10-epoch max-minus-min range), so it is exploratory; confirmatory work
  should tune such criteria on a separate validation set and report a held-out
  test set once. A plateau does not establish global optimality.
  Training configurations differ by size: 2,000 pairs for 100 epochs (5 seeds),
  30,000 for 30 epochs and 120,000 for 20 epochs (3 seeds each).
- All stochastic results are reported as mean ± sd over seeds; dependencies are
  updated and tested versions documented.

Known limitations, stated in the notebook's final section: the Add and Multiply
result is cited rather than reproduced, and the driving section has no matched
conventional (non-symbolic) control yet.

## Key references

- Marconato, Teso, Vergari & Passerini (2023). *Not All Neuro-Symbolic Concepts Are Created Equal: Analysis and Mitigation of Reasoning Shortcuts.* NeurIPS. [arXiv:2305.19951](https://arxiv.org/abs/2305.19951)
- Bortolotti, Marconato, Carraro, Morettin et al. (2024). *A Neuro-Symbolic Benchmark Suite for Concept Quality and Reasoning Shortcuts.* NeurIPS Datasets & Benchmarks. [arXiv:2406.10368](https://arxiv.org/abs/2406.10368)
- Marconato, Bortolotti, van Krieken, Vergari, Passerini & Teso (2024). *BEARS Make Neuro-Symbolic Models Aware of their Reasoning Shortcuts.* UAI. [arXiv:2402.12240](https://arxiv.org/abs/2402.12240)
- Yang et al. (2024). *Analysis for Abductive Learning and Neural-Symbolic Reasoning Shortcuts.* ICML.
- van Krieken, Minervini, Ponti & Vergari (2025). *Neurosymbolic Reasoning Shortcuts under the Independence Assumption.* NeSy. [arXiv:2507.11357](https://arxiv.org/abs/2507.11357)
- Takemura, Inoue & Nishino (2026). *Constraint-Based Analysis of Reasoning Shortcuts in Neurosymbolic Learning.* [arXiv:2604.23377](https://arxiv.org/abs/2604.23377)
- Coston (2026). *Falsifying Discriminant Validity of Predictive Algorithms.* [arXiv:2601.17146](https://arxiv.org/abs/2601.17146)

## Third party materials

Two figures in the deck are reproduced from rsbench (Bortolotti, Marconato et
al., 2024, [arXiv:2406.10368](https://arxiv.org/abs/2406.10368)), which is
published under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They are
reproduced verbatim with attribution in the slide captions:

- `slides/assets/rsbench_fig2_bdd_infer_train.png` (Fig. 2, a NeSy predictor on a BDD-OIA dashcam frame)
- `slides/assets/rsbench_dpl_confusion.png` (Table 3 left, DeepProbLog concept confusion on MNAdd-EvenOdd)

All other figures and diagrams are original to this repository.
`slides/assets/entangled_confusion.png` is generated from the saved held-out results by `experiments/make_confusion_figure.py`. The three
files under `slides/assets/` are the original figures, kept for provenance; the
deck itself embeds them, so it does not read from that directory.

The deck inlines [reveal.js](https://github.com/hakimel/reveal.js) v6, which
is MIT licensed; its copyright banner is retained in `slides/deck.html` and the
full licence text is at `slides/reveal.js-LICENSE.txt`. There is no separate
`reveal.js/` directory.

## Licence

MIT, see `LICENSE`. The reproduced rsbench figures remain under CC BY-SA 4.0
as noted above.
