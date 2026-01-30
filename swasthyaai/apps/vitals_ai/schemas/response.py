from pydantic import BaseModel
from typing import Dict


class RiskWindow(BaseModel):
    hypertension: float
    diabetes: float


class VitalsAnalysisResponse(BaseModel):
    anomaly_score: float
    severity: str
    risk_7_days: RiskWindow
    recommendation: str
