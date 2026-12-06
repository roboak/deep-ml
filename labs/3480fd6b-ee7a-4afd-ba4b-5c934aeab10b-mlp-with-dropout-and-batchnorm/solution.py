# --- cell 1 ---
import torch
import torch.nn as nn


class RegularizedMLP(nn.Module):
    """MLP with BatchNorm1d and Dropout for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout_p: float = 0.3):
        super().__init__()

        def block(in_dim: int, out_dim: int) -> nn.Sequential:
            # Required order: Linear -> BatchNorm1d -> nonlinearity -> Dropout
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout_p),
            )

        self.net = nn.Sequential(
            block(input_dim, hidden_dim),
            block(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 1),  # single logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return shape (N,) logits for batch x of shape (N, input_dim)."""
        return self.net(x).squeeze(-1)


def train_model(model, X_train, y_train, epochs=150, lr=1e-2):
    """Train model in-place with BCEWithLogitsLoss + Adam. Return model."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train = X_train.float()
    y_train = y_train.float().view(-1)

    model.train()  # BatchNorm uses batch stats, Dropout active
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

    model.eval()  # BatchNorm uses running stats, Dropout off for evaluation
    return model