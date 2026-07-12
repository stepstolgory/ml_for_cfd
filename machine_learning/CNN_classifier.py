#!/usr/bin/env python
"""CNN classifier: single- vs double-precision psi fields (SP=0, DP=1).

The deep-learning counterpart to SVC_classifier.py. Same task, same data layer
(data.py), same leakage guard (split by run key so a run's SP and DP never
straddle train/test).

Every field is expanded to dim x dim (default 1024) with expand_field, so all
items share a size and batch normally. The expansion fabricates resolution the
coarse grids do not have -- a deliberate, learnable artifact.
"""

import config
import numpy as np
import torch
import torch.nn.functional as F
from create_cfd_dataset import (
    create_dataset,
    expand_field,
    group_train_test_split,
)
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm


class CNN(nn.Module):
    def __init__(self, in_channels, num_classes, dim=config.MAX_SIDE_LENGTH):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels, out_channels=8, kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)

        # No pooling: every pixel carries the SP/DP precision signal, so keep the
        # full 16 x dim x dim map. fc1 is therefore tied to dim and must match the
        # input size (always 1024 here). 16*1024*1024 -> ~33.5M params in fc1.
        self.fc1 = nn.Linear(16 * dim * dim, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)

        return x


def build_loaders(
    dim: int = config.MAX_SIDE_LENGTH, test_size: float = 0.2, batch_size: int = 8
):
    # create_dataset applies expand_field, upsampling every field to dim x dim,
    # so all items share a size and batch normally.
    dataset = create_dataset(expand_field, dim)
    train_set, test_set = group_train_test_split(dataset, test_size=test_size)

    # Leakage check: no run key may appear in both splits.
    train_keys = set(dataset.groups[train_set.indices])
    test_keys = set(dataset.groups[test_set.indices])
    assert train_keys.isdisjoint(test_keys), "run key leaked across split!"

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    return dataset, train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    """Classification accuracy over a loader.

    Run this on the group-held-out test set: train accuracy is unreliable here
    because fc1 (~33.5M params) can memorise the 162 training fields.
    """
    model.eval()
    correct = total = 0
    for data, targets in loader:
        data, targets = data.to(device), targets.to(device)
        preds = model(data).argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return correct / total


def train(model, train_loader, test_loader, device="cpu", num_epochs=10, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimiser = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_correct = seen = 0
        for data, targets in tqdm(train_loader, desc=f"epoch {epoch + 1}/{num_epochs}"):
            data, targets = data.to(device), targets.to(device)

            scores = model(data)
            loss = criterion(scores, targets)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            # Accumulate metrics from the batch we already computed (cheap: no
            # extra forward pass over the training set).
            running_loss += loss.item() * targets.size(0)
            train_correct += (scores.argmax(dim=1) == targets).sum().item()
            seen += targets.size(0)

        train_loss = running_loss / seen
        train_acc = train_correct / seen
        test_acc = evaluate(model, test_loader, device)
        print(
            f"epoch {epoch + 1:2d}/{num_epochs}  train_loss={train_loss:.4f}  "
            f"train_acc={train_acc:.2%}  test_acc={test_acc:.2%}  (test is the real metric)"
        )


if __name__ == "__main__":
    dataset, train_loader, test_loader = build_loaders()
    print(f"total fields: {len(dataset)}  (SP+DP over {len(dataset) // 2} runs)")
    print(f"train: {len(train_loader.dataset)}  test: {len(test_loader.dataset)}")
    print(f"label balance (full): {np.bincount(dataset.labels)}")

    device = "cpu"
    # .double() so the model's weights match the float64 fields (float32 would
    # throw away the SP/DP precision signal).
    model = CNN(in_channels=1, num_classes=2).double().to(device)
    train(model, train_loader, test_loader, device=device, num_epochs=10, lr=1e-3)
