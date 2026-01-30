import torch
import torch.nn as nn
import numpy as np
import joblib
import json
from pathlib import Path

# =========================
# DEVICE CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).resolve().parent
ML_DIR = BASE_DIR / "ml"
ARTIFACTS_DIR = ML_DIR / "artifacts"

# =========================
# Baseline model
# =========================
class BaselineLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, output_dim=5):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=0.3
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


# 🔥 MUST MATCH TRAINING
baseline_model = BaselineLSTM(input_dim=8).to(DEVICE)

baseline_model.load_state_dict(
    torch.load(ML_DIR / "baseline_lstm.pt", map_location=DEVICE)
)
baseline_model.eval()

# =========================
# Autoencoder model
# =========================

class AutoEncoder(nn.Module):
    def __init__(self, input_dim=5, latent_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

autoencoder = AutoEncoder(input_dim=5).to(DEVICE)

autoencoder.load_state_dict(
    torch.load(ML_DIR / "anomaly_autoencoder.pt", map_location=DEVICE)
)
autoencoder.eval()


# =========================
# SeverityANN model
# =========================
class SeverityANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)   # 🔥 NO SOFTMAX
        )

    def forward(self, x):
        return self.net(x)

severity_model = SeverityANN().to(DEVICE)

severity_model.load_state_dict(
    torch.load(ML_DIR / "severity_ann.pt", map_location=DEVICE)
)

severity_model.eval()




# =========================
# RiskTransformer model
# =========================
class RiskTransformer(nn.Module):
    def __init__(self, input_dim=5, d_model=64, heads=4, layers=2):
        super().__init__()

        self.embed = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dropout=0.1,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, layers)

        self.head_htn = nn.Linear(d_model, 1)
        self.head_dm  = nn.Linear(d_model, 1)

    def forward(self, x):
        B = x.size(0)
        x = self.embed(x)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = self.encoder(x)
        cls_out = x[:, 0]

        return torch.cat([
            self.head_htn(cls_out),
            self.head_dm(cls_out)
        ], dim=1)

risk_model = RiskTransformer(input_dim=5).to(DEVICE)
risk_model.load_state_dict(torch.load(ML_DIR / "risk_transformer.pt", map_location=DEVICE))
risk_model.eval()


# =========================
# LOAD ARTIFACTS
# =========================

scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")

with open(ARTIFACTS_DIR / "thresholds.json") as f:
    THRESHOLDS = json.load(f)

# =========================
# MAIN INFERENCE PIPELINE
# =========================
@torch.no_grad()
def analyze_vitals(sequence_np: np.ndarray):
    """
    sequence_np: shape (T, 8 features)
    """

    # -------------------------
    # SCALE INPUT
    # -------------------------
    scaled_seq = scaler.transform(sequence_np)
    X = torch.tensor(scaled_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # -------------------------
    # M1 — BASELINE LSTM (FIXED)
    # -------------------------
    expected = baseline_model(X)           # (1, 5)
    delta = X[:, -1, :5] - expected        # only target features

    # -------------------------
    # M2 — ANOMALY Autoencoder
    # -------------------------
    recon = autoencoder(delta)
    anomaly_score = torch.mean((delta - recon) ** 2).item()

    # -------------------------
    # M3 — SEVERITY ANN (FIXED)
    # -------------------------
    severity_input = torch.cat(
        [
            torch.tensor([[anomaly_score]], device=DEVICE),
            delta
        ],
        dim=1
    )

    sev_logits = severity_model(severity_input)
    severity_idx = torch.argmax(sev_logits, dim=1).item()
    severity_map = {0: "mild", 1: "moderate", 2: "severe"}

    # -------------------------
    # M4 — RISK TRANSFORMER
    # -------------------------
    risk_logits = risk_model(X[:, :, :5])  # transformer trained on 5
    risk_probs = torch.sigmoid(risk_logits).cpu().numpy()[0]

    # -------------------------
    # FINAL RESPONSE
    # -------------------------
    return {
        "anomaly_score": round(anomaly_score, 3),
        "severity": severity_map[severity_idx],
        "risk_7_days": {
            "hypertension": round(float(risk_probs[0]), 2),
            "diabetes": round(float(risk_probs[1]), 2),
        },
        "recommendation": (
            "Doctor consultation advised"
            if severity_idx >= 1 or max(risk_probs) > 0.6
            else "Continue monitoring"
        )
    }
