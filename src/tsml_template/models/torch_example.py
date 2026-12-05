"""Small optional PyTorch regressor with local accelerator selection."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def select_device(preferred: str = "auto") -> torch.device:
    """Choose an available accelerator, or validate an explicit device."""
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(preferred)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and (
        not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
    ):
        raise ValueError("MPS was requested but is not available")
    return device


def fit_regressor(
    features: np.ndarray,
    target: np.ndarray,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    random_seed: int = 42,
    preferred_device: str = "auto",
) -> nn.Module:
    """Fit a small MLP to a numeric feature matrix and return it on CPU."""
    features = np.asarray(features, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32).reshape(-1, 1)
    if features.ndim != 2 or features.shape[0] != target.shape[0] or not features.shape[0]:
        raise ValueError("features must be a non-empty 2D array aligned with target")
    if not np.isfinite(features).all() or not np.isfinite(target).all():
        raise ValueError("features and target must contain only finite values")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")

    torch.manual_seed(random_seed)
    device = select_device(preferred_device)
    model = nn.Sequential(
        nn.Linear(features.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    ).to(device)
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(target))
    generator = torch.Generator().manual_seed(random_seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for batch_features, batch_target in loader:
            batch_features = batch_features.to(device)
            batch_target = batch_target.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_features), batch_target)
            loss.backward()
            optimizer.step()

    return model.cpu()
