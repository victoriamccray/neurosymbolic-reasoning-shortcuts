"""Driving experiment, shared by the notebook and the static results.

Two binary concepts (pedestrian_present, light_is_red), each observed through
a noisy 2-d sensor. Rule: STOP if either concept is true. Only the STOP label
is supervised unless concept_supervision_weight > 0.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

PEDESTRIAN_NOISE = 0.3
LIGHT_NOISE = 1.2


class BinaryConceptEncoder(nn.Module):
    """Noisy sensor reading -> probabilities over a binary concept (0 absent, 1 present)."""

    def __init__(self, input_dim=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, features):
        return F.softmax(self.net(features), dim=-1)


def symbolic_or_distribution(pedestrian_probs, light_probs):
    """P(STOP) = 1 - P(no pedestrian) * P(light not red). Columns: [GO, STOP]."""
    probability_go = pedestrian_probs[:, 0] * light_probs[:, 0]
    return torch.stack([probability_go, 1 - probability_go], dim=1)


def _noisy_features(rng, concept, noise):
    signal = np.stack([concept, 1 - concept], axis=1).astype(np.float32)
    return signal + rng.normal(0, noise, size=(len(concept), 2))


def _pack(rng, pedestrian, light):
    stop = (pedestrian | light).astype(np.int64)
    return (
        torch.tensor(_noisy_features(rng, pedestrian, PEDESTRIAN_NOISE), dtype=torch.float32),
        torch.tensor(_noisy_features(rng, light, LIGHT_NOISE), dtype=torch.float32),
        torch.tensor(pedestrian, dtype=torch.long),
        torch.tensor(light, dtype=torch.long),
        torch.tensor(stop, dtype=torch.long),
    )


def make_confounded_driving_data(num_examples, seed):
    """Pedestrian and red light are the SAME event: they always co-occur."""
    rng = np.random.default_rng(seed)
    shared_event = rng.integers(0, 2, size=num_examples)
    return _pack(rng, shared_event, shared_event.copy())


def make_independent_driving_data(num_examples, seed):
    """Shift test: pedestrian and light sampled independently, so all four
    concept combinations appear (about a quarter each), including GO scenes."""
    rng = np.random.default_rng(seed)
    pedestrian = rng.integers(0, 2, size=num_examples)
    light = rng.integers(0, 2, size=num_examples)
    return _pack(rng, pedestrian, light)


def train_driving_model(pedestrian_features, light_features, pedestrian_labels, light_labels, stop_labels,
                        epochs=800, concept_supervision_weight=0.0, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    pedestrian_encoder = BinaryConceptEncoder()
    light_encoder = BinaryConceptEncoder()
    optimizer = torch.optim.Adam(list(pedestrian_encoder.parameters()) + list(light_encoder.parameters()), lr=lr)
    for _ in range(epochs):
        pedestrian_probs = pedestrian_encoder(pedestrian_features)
        light_probs = light_encoder(light_features)
        loss = F.nll_loss(torch.log(symbolic_or_distribution(pedestrian_probs, light_probs) + 1e-8), stop_labels)
        if concept_supervision_weight > 0:
            loss = loss + concept_supervision_weight * (
                F.nll_loss(torch.log(pedestrian_probs + 1e-8), pedestrian_labels)
                + F.nll_loss(torch.log(light_probs + 1e-8), light_labels)
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return pedestrian_encoder, light_encoder


CELLS = [(0, 0, "no pedestrian, green"), (0, 1, "no pedestrian, red"),
         (1, 0, "pedestrian, green"), (1, 1, "pedestrian, red")]


def evaluate_driving_model(pedestrian_encoder, light_encoder, pedestrian_features, light_features,
                           pedestrian_labels, light_labels, stop_labels):
    """Task accuracy, per-concept F1, accuracy in each of the four concept
    cells, mean predicted P(red), and how many errors are false STOPs."""
    with torch.no_grad():
        pedestrian_probs = pedestrian_encoder(pedestrian_features)
        light_probs = light_encoder(light_features)
        predicted_stop = symbolic_or_distribution(pedestrian_probs, light_probs).argmax(dim=1)
    correct = (predicted_stop == stop_labels)
    errors = ~correct
    results = {
        "task_accuracy": float(correct.float().mean()),
        "pedestrian_f1": float(f1_score(pedestrian_labels.numpy(), pedestrian_probs.argmax(1).numpy(), zero_division=0)),
        "light_f1": float(f1_score(light_labels.numpy(), light_probs.argmax(1).numpy(), zero_division=0)),
        "mean_p_red": float(light_probs[:, 1].mean()),
        "num_errors": int(errors.sum()),
        "false_stop_errors": int((errors & (stop_labels == 0)).sum()),
    }
    for pedestrian, light, name in CELLS:
        mask = (pedestrian_labels == pedestrian) & (light_labels == light)
        results[f"acc[{name}]"] = float(correct[mask].float().mean()) if mask.any() else float("nan")
    return results
