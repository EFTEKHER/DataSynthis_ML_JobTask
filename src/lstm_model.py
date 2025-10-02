# src/lstm_model.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------
# Model
# ----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # last time step
        return out

# ----------------------------
# Helpers
# ----------------------------
def _make_sequences(arr_1d: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(len(arr_1d) - lookback):
        X.append(arr_1d[i : i + lookback])
        y.append(arr_1d[i + lookback])
    X = np.asarray(X).reshape(-1, lookback, 1).astype(np.float32)
    y = np.asarray(y).reshape(-1, 1).astype(np.float32)
    return X, y

# ----------------------------
# Fit (with scaling, val split, early stopping, GPU)
# ----------------------------
def fit_lstm(
    train: pd.Series,
    lookback: int = 60,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 10,
    device: str | None = None,
):
    """
    Trains an LSTM on scaled prices and returns a state dict with scaler + history.
    Uses early stopping on validation loss and restores best weights.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---- scale the prices
    scaler = MinMaxScaler()
    arr = train.values.reshape(-1, 1).astype(np.float32)
    arr_s = scaler.fit_transform(arr).reshape(-1)  # 1-D scaled

    # ---- sequences
    X, y = _make_sequences(arr_s, lookback)

    # ---- train/val split (last 20% as val)
    n = len(X)
    n_val = max(int(0.2 * n), 1)
    X_tr, y_tr = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]

    # ---- tensors + loaders
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    pin = device == "cuda"
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=pin,
    )

    # ---- model/opt
    model = LSTMRegressor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    patience_left = patience

    # ---- training loop
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=pin)
            yb = yb.to(device, non_blocking=pin)

            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * xb.size(0)

        ep_loss /= len(X_tr)
        # validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t.to(device))
            val_loss = loss_fn(val_pred, y_val_t.to(device)).item()

        history["train"].append(ep_loss)
        history["val"].append(val_loss)

        # early stopping
        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    # cache last train window (scaled) for one-step inference
    last_window_scaled = arr_s[-lookback:].copy().astype(np.float32)

    state = {
        "model": model.eval(),
        "device": device,
        "lookback": lookback,
        "scaler": scaler,
        "last_window_scaled": last_window_scaled,
        "history": history,
    }
    return state

# ----------------------------
# Predict (returns price in ORIGINAL scale)
# ----------------------------
@torch.no_grad()
def predict_lstm(state, last_obs, horizon: int = 1):
    model = state["model"]
    device = state["device"]
    lookback = state["lookback"]
    scaler: MinMaxScaler = state["scaler"]

    window = state["last_window_scaled"].astype(np.float32).copy()
    preds = []
    for _ in range(horizon):
        x = torch.tensor(window.reshape(1, lookback, 1), dtype=torch.float32, device=device)
        yhat_scaled = model(x).cpu().numpy().ravel()[0]  # scaled
        # update window with scaled pred
        window = np.roll(window, -1)
        window[-1] = yhat_scaled
        # inverse-scale to price space
        yhat_price = scaler.inverse_transform(np.array([[yhat_scaled]], dtype=np.float32)).ravel()[0]
        preds.append(float(yhat_price))

    # persist window for potential subsequent calls
    state["last_window_scaled"] = window
    return np.array(preds, dtype=np.float32)
