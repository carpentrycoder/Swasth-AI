from fastapi import APIRouter, HTTPException, FastAPI
import numpy as np

from .schemas.request import VitalsSequenceRequest
from .schemas.response import VitalsAnalysisResponse
from .services import analyze_vitals


# =========================
# ROUTER
# =========================
router = APIRouter(prefix="/vitals-ai", tags=["Vitals AI"])


@router.post(
    "/analyze-vitals",
    response_model=VitalsAnalysisResponse,
    summary="Analyze vitals and forecast short-term health risk"
)
def analyze_vitals_endpoint(payload: VitalsSequenceRequest):
    vitals = payload.vitals_sequence

    if len(vitals) < 1:
        raise HTTPException(
            status_code=400,
            detail="Minimum 14 days of vitals data required"
        )

    # -------------------------
    # Construct 8-feature NumPy array for scaler
    # -------------------------
    sequence_np = np.array([
        [
            v.bp_sys,
            80.0,              # bp_dia default
            v.heart_rate,
            v.glucose,
            v.sleep_hours,
            v.steps,
            0.0,               # fatigue default
            0.0                # headache default
        ]
        for v in vitals
    ], dtype=np.float32)

    # Pass NumPy array directly to analyze_vitals
    return analyze_vitals(sequence_np)
