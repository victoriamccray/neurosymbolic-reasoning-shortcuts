"""MNIST-Addition, entangled vs disentangled encoder, with held-out evaluation.

Training pairs are drawn from MNIST's training images and test pairs from
MNIST's separate test images, so test performance is measured on images the
encoder has never seen, in pairings it has never seen.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix


def mnist_tensors(mnist_dataset):
    """All images as one float tensor in [0, 1], plus the digit labels."""
    return mnist_dataset.data.float().div(255).unsqueeze(1), mnist_dataset.targets.clone()


def build_exhaustive_pairs(labels, replicas_per_combo, seed):
    """Every one of the 100 ordered (digit1, digit2) combinations, each realised
    replicas_per_combo times with randomly chosen images. Concept support is
    exhaustive and balanced."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    by_digit = {d: np.where(labels == d)[0] for d in range(10)}
    pairs = [(rng.choice(by_digit[a]), rng.choice(by_digit[b]))
             for a in range(10) for b in range(10) for _ in range(replicas_per_combo)]
    return torch.tensor(np.array(pairs), dtype=torch.long)


class DisentangledEncoder(nn.Module):
    """The SAME small CNN applied to each image separately."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(32 * 7 * 7, 10)

    def forward(self, image1, image2):
        return (F.softmax(self.classifier(self.conv(image1).flatten(1)), dim=-1),
                F.softmax(self.classifier(self.conv(image2).flatten(1)), dim=-1))


class EntangledEncoder(nn.Module):
    """Both images stacked as one 2-channel input to a single shared trunk,
    then two output heads. Each head's answer can depend on both images."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head1 = nn.Linear(32 * 7 * 7, 10)
        self.head2 = nn.Linear(32 * 7 * 7, 10)

    def forward(self, image1, image2):
        joint = self.conv(torch.cat([image1, image2], dim=1)).flatten(1)
        return F.softmax(self.head1(joint), dim=-1), F.softmax(self.head2(joint), dim=-1)


# SUM_MATRIX[a * 10 + b, a + b] = 1: maps the 100 joint digit outcomes to the 19 sums.
SUM_MATRIX = torch.zeros(100, 19)
for _a in range(10):
    for _b in range(10):
        SUM_MATRIX[_a * 10 + _b, _a + _b] = 1.0


def symbolic_sum_distribution(digit1_probs, digit2_probs):
    """Fixed addition rule: belief over the sum 0..18 from beliefs over each digit."""
    joint = (digit1_probs.unsqueeze(2) * digit2_probs.unsqueeze(1)).flatten(1)
    return joint @ SUM_MATRIX


def evaluate(encoder, images, labels, pairs, batch_size=1000):
    """Task accuracy (sum correct) and macro concept F1 (digit identities)."""
    encoder.eval()
    true_digits, pred_digits, true_sums, pred_sums = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            idx = pairs[start:start + batch_size]
            p1, p2 = encoder(images[idx[:, 0]], images[idx[:, 1]])
            d1, d2 = labels[idx[:, 0]], labels[idx[:, 1]]
            true_sums.append(d1 + d2)
            pred_sums.append(symbolic_sum_distribution(p1, p2).argmax(1))
            true_digits += [d1, d2]
            pred_digits += [p1.argmax(1), p2.argmax(1)]
    encoder.train()
    true_digits, pred_digits = torch.cat(true_digits).numpy(), torch.cat(pred_digits).numpy()
    return {
        "task_accuracy": float((torch.cat(true_sums) == torch.cat(pred_sums)).float().mean()),
        "concept_f1": float(f1_score(true_digits, pred_digits, average="macro")),
        "concept_confusion": confusion_matrix(true_digits, pred_digits, labels=list(range(10))),
    }


def train_addition_model(encoder_cls, train_images, train_labels, train_pairs, test_images, test_labels,
                         test_pairs, epochs, seed, lr=1e-3, batch_size=64, eval_every=1, log=None,
                         train_eval_size=2000):
    """Trains on the sum label only. Records a learning curve of task accuracy
    and concept F1 on training pairs and on held-out test pairs."""
    torch.manual_seed(seed)
    encoder = encoder_cls()
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    # Training-set metrics are computed on a fixed random subset to keep evaluation cheap.
    train_eval_pairs = train_pairs[torch.randperm(len(train_pairs), generator=generator)[:train_eval_size]]
    curve = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train_pairs), generator=generator)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = train_pairs[order[start:start + batch_size]]
            p1, p2 = encoder(train_images[idx[:, 0]], train_images[idx[:, 1]])
            target = train_labels[idx[:, 0]] + train_labels[idx[:, 1]]
            loss = F.nll_loss(torch.log(symbolic_sum_distribution(p1, p2) + 1e-8), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        if epoch % eval_every == 0 or epoch == epochs:
            train_metrics = evaluate(encoder, train_images, train_labels, train_eval_pairs)
            test_metrics = evaluate(encoder, test_images, test_labels, test_pairs)
            curve.append({
                "epoch": epoch, "train_loss": total_loss / len(order),
                "train_task_accuracy": train_metrics["task_accuracy"], "train_concept_f1": train_metrics["concept_f1"],
                "test_task_accuracy": test_metrics["task_accuracy"], "test_concept_f1": test_metrics["concept_f1"],
            })
            if log:
                log(curve[-1])
    return encoder, curve
