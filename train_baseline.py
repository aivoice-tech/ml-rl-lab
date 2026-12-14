import random
import numpy as np
import torch
import torch.nn as nn
import wandb


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_data(n_samples: int = 2000, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, 2, generator=gen)
    # Non-linear target boundary: circle radius ~ 1.2
    y = ((x[:, 0] ** 2 + x[:, 1] ** 2) > 1.44).float().unsqueeze(1)
    split = int(0.8 * n_samples)
    return (x[:split], y[:split]), (x[split:], y[split:])


def main(lr: float = 1e-2, epochs: int = 200, batch_size: int = 64, seed: int = 42) -> None:
    set_seed(seed)
    device = get_device()

    run = wandb.init(
        project="ml-rl-lab",
        config={"lr": lr, "epochs": epochs, "batch_size": batch_size, "seed": seed, "device": str(device)},
    )

    (x_train, y_train), (x_val, y_val) = make_data(seed=seed)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    model = nn.Sequential(
        nn.Linear(2, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(x_train.size(0), device=device)
        for i in range(0, x_train.size(0), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val), y_val).item()
            val_preds = (torch.sigmoid(model(x_val)) >= 0.5).float()
            val_acc = (val_preds == y_val).float().mean().item()

        wandb.log({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss, "val_acc": val_acc})

    run.finish()


if __name__ == "__main__":
    main()
