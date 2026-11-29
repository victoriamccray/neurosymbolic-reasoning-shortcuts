"""One MNIST-Addition run; writes curves and held-out confusion to a JSON file.

    python experiments/run_mnist.py {entangled|disentangled} REPLICAS_PER_COMBO EPOCHS SEED OUT.json

REPLICAS_PER_COMBO=20 gives 2,000 training pairs, 300 gives 30,000, 1200 gives 120,000.
Run from the experiments/ directory (MNIST is read from ../data).
"""
import sys, json, time, torch
torch.set_num_threads(1)
from torchvision import datasets
from mnist_addition import *
arch, replicas, epochs, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
tr = datasets.MNIST('../data', train=True); te = datasets.MNIST('../data', train=False)
Xtr, ytr = mnist_tensors(tr); Xte, yte = mnist_tensors(te)
train_pairs = build_exhaustive_pairs(ytr, replicas, seed=seed)
test_pairs = build_exhaustive_pairs(yte, 20, seed=1000)  # fixed held-out set: 2000 pairs of test images
cls = {"disentangled": DisentangledEncoder, "entangled": EntangledEncoder}[arch]
t = time.time()
enc, curve = train_addition_model(cls, Xtr, ytr, train_pairs, Xte, yte, test_pairs, epochs=epochs, seed=seed)
final = evaluate(enc, Xte, yte, test_pairs)
json.dump({"arch": arch, "n_train": len(train_pairs), "epochs": epochs, "seed": seed, "seconds": time.time() - t,
           "curve": curve, "test_confusion": final["concept_confusion"].tolist()}, open(out, "w"))
print(arch, len(train_pairs), seed, curve[-1], round(time.time() - t))
