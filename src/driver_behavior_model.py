# src/driver_behavior_model.py
import os
import joblib
import torch
import torch.nn as nn

class BehaviorLSTM(nn.Module):
    def __init__(self, feat_dim:int, hidden:int=128, n_layers:int=2, num_classes:int=2, dropout:float=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden, num_layers=n_layers,
                            batch_first=True, bidirectional=False, dropout=dropout if n_layers>1 else 0.0)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        # x: B x T x feat_dim
        out, _ = self.lstm(x)
        h = out[:, -1, :]   # last timestep
        logits = self.fc(h)
        return logits

def save_model(path: str, model: nn.Module, scaler=None, feat_cols=None):
    """
    Save model state_dict, scaler (joblib) and feature column names.
    - path should end with .pt (e.g. ../output/behavior_lstm.pt)
    - scaler will be saved as path.replace('.pt', '_scaler.pkl')
    - feat_cols (list) will be saved inside the torch checkpoint
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {"state_dict": model.state_dict(), "feat_cols": feat_cols}
    torch.save(checkpoint, path)
    if scaler is not None:
        scaler_path = path.replace(".pt", "_scaler.pkl")
        try:
            joblib.dump(scaler, scaler_path)
        except Exception as e:
            print("Warning: failed to save scaler:", e)

def load_model(path: str, model_class, device="cpu", **model_kwargs):
    """
    Load checkpoint and scaler (if saved). Returns (model, scaler, feat_cols).
    model_class: callable/class to construct the model (must accept model_kwargs)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    d = torch.load(path, map_location=device)
    feat_cols = d.get("feat_cols", None)
    model = model_class(**model_kwargs)
    model.load_state_dict(d["state_dict"])
    scaler = None
    scaler_path = path.replace(".pt", "_scaler.pkl")
    if os.path.exists(scaler_path):
        try:
            scaler = joblib.load(scaler_path)
        except Exception as e:
            print("Warning: failed to load scaler:", e)
    return model, scaler, feat_cols
