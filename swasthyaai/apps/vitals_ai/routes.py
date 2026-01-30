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



import json
import requests
import numpy as np
from fastapi import HTTPException

# ======================
# OPENROUTER CONFIG
# ======================
OPENROUTER_API_KEY = ""

if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY not set in environment")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "http://localhost",
    "X-Title": "Vitals-AI"
}

# ======================
# ROUTE
# ======================
@router.post("/analyze-vitals-openrouter")
def analyze_vitals_endpoint_openrouter(payload: VitalsSequenceRequest):

    vitals = payload.vitals_sequence

    if not vitals:
        raise HTTPException(status_code=400, detail="Vitals data required")

    # ======================
    # ML INPUT PREP
    # ======================
    sequence_np = np.array([
        [
            v.bp_sys,
            80.0,
            v.heart_rate,
            v.glucose,
            v.sleep_hours,
            v.steps,
            0.0,
            0.0
        ]
        for v in vitals
    ], dtype=np.float32)

    # ======================
    # CORE ML INFERENCE
    # ======================
    ml_result = analyze_vitals(sequence_np)

    # ======================
    # SAFE DEFAULTS
    # ======================
    explanation = "Explanation unavailable."
    triage = {
        "triage_level": "monitor",
        "suggested_actions": []
    }
    ai_validation = "Validation unavailable."

    # =====================================================
    # API 1 — Clinical Explanation
    # =====================================================
    explanation_payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "ROLE: You are a clinical explanation engine.\n"
                    "SCOPE: You may ONLY rephrase and explain the provided JSON data.\n"
                    "RESTRICTIONS:\n"
                    "- Do NOT diagnose\n"
                    "- Do NOT suggest treatment or medication\n"
                    "- Do NOT add medical facts not present in input\n"
                    "- Do NOT infer diseases\n"
                    "- Do NOT mention probabilities not in input\n\n"
                    "STYLE:\n"
                    "- Neutral\n"
                    "- Non-alarming\n"
                    "- Plain English\n\n"
                    "OUTPUT:\n"
                    "- 3 to 5 sentences\n"
                    "- No bullet points\n"
                    "- No headings\n"
                    "- No disclaimers\n"
                )
            },
            {
                "role": "user",
                "content": (
                    "INPUT DATA (single source of truth):\n"
                    f"{json.dumps(ml_result)}\n\n"
                    "TASK: Explain ONLY what this data indicates, without adding new meaning."
                )
            }
        ],
        "temperature": 0.1
    }

    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=explanation_payload,
            timeout=20
        )
        if resp.ok:
            explanation = resp.json()["choices"][0]["message"]["content"]
    except Exception:
        pass

    # =====================================================
    # API 2 — Medical Triage
    # =====================================================
    triage_payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "ROLE: Medical triage classifier.\n"
                    "TASK: Classify next-step urgency based ONLY on provided risk data.\n\n"
                    "ALLOWED OUTPUT:\n"
                    "- triage_level: one of [monitor, non_urgent_consult, urgent_consult]\n"
                    "- suggested_actions: general lifestyle or monitoring actions ONLY\n\n"
                    "FORBIDDEN:\n"
                    "- Diagnosis\n"
                    "- Emergency instructions\n"
                    "- Medications\n"
                    "- New medical facts\n"
                    "- Any text outside JSON\n\n"
                    "OUTPUT FORMAT:\n"
                    "{"
                    '"triage_level":"monitor | non_urgent_consult | urgent_consult",'
                    '"suggested_actions":["string","string"]'
                    "}"
                )
            },
            {
                "role": "user",
                "content": (
                    "INPUT DATA (do not infer beyond this):\n"
                    f"{json.dumps(ml_result)}"
                )
            }
        ],
        "temperature": 0
    }

    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=triage_payload,
            timeout=20
        )
        if resp.ok:
            triage = json.loads(resp.json()["choices"][0]["message"]["content"])
    except Exception:
        pass

    # =====================================================
    # API 3 — AI Validation
    validation_payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "ROLE: AI consistency auditor.\n"
                    "TASK: Verify internal consistency of the provided JSON output.\n\n"
                    "CHECK ONLY:\n"
                    "- severity vs risk probabilities\n"
                    "- recommendation vs severity\n\n"
                    "FORBIDDEN:\n"
                    "- Medical advice\n"
                    "- External medical knowledge\n"
                    "- Risk prediction\n"
                    "- Diagnosis\n\n"
                    "OUTPUT RULES:\n"
                    "- Max 3 sentences\n"
                    "- Observational language only\n"
                    "- No recommendations"
                )
            },
            {
                "role": "user",
                "content": (
                    "SYSTEM OUTPUT TO AUDIT:\n"
                    f"{json.dumps(ml_result)}"
                )
            }
        ],
        "temperature": 0.1
    }

    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=validation_payload,
            timeout=20
        )
        if resp.ok:
            ai_validation = resp.json()["choices"][0]["message"]["content"]
    except Exception:
        pass

    # ======================
    # FINAL RESPONSE
    # ======================
    return {
        **ml_result,
        "explanation": explanation,
        "triage": triage,
        "ai_validation": ai_validation
    }


@router.post("/vitals-trend-summary")
def vitals_trend_summary(payload: VitalsSequenceRequest):

    vitals = payload.vitals_sequence
    if len(vitals) < 1:
        raise HTTPException(
            status_code=400,
            detail="At least 2 vitals records required for trend analysis"
        )

    # ======================
    # ML INPUT
    # ======================
    sequence_np = np.array([
        [v.bp_sys, 80.0, v.heart_rate, v.glucose, v.sleep_hours, v.steps, 0.0, 0.0]
        for v in vitals
    ], dtype=np.float32)

    ml_result = analyze_vitals(sequence_np)

    # =====================================================
    # 🔥 TREND + ANOMALY LLM API (Hallucination-Guarded)
    # =====================================================
    trend_payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a clinical data summarization engine.\n\n"

                    "STRICT RULES:\n"
                    "- You MUST analyze ONLY the provided JSON data.\n"
                    "- You MUST NOT use external medical knowledge.\n"
                    "- You MUST NOT diagnose, predict disease, or suggest treatment.\n"
                    "- You MUST NOT infer causes beyond the data.\n"
                    "- If a conclusion cannot be derived directly, state uncertainty explicitly.\n\n"

                    "OUTPUT STYLE:\n"
                    "- Calm, neutral, observational tone.\n"
                    "- No alarming language.\n"
                    "- No assumptions.\n\n"

                    "VALIDATION:\n"
                    "- If data is insufficient, say: \"Data insufficient for reliable trend detection.\"\n"
                    "- Do NOT fabricate anomalies.\n"
                    "- Base every statement on numeric changes or consistency patterns only.\n\n"

                    "FORMAT:\n"
                    "- Return ONLY valid JSON.\n"
                    "- Do NOT include markdown, comments, or explanations outside JSON."
                )
            },
            {
                "role": "user",
                "content": (
                    f"{json.dumps(ml_result)}\n\n"

                    "Return JSON EXACTLY in this schema:\n"
                    "{\n"
                    '  "trend_summary": "3–5 complete sentences describing observable changes or stability over time. '
                    'Mention only what is directly visible in the data.",\n'
                    '  "anomalies_detected": true | false,\n'
                    '  "confidence_note": "1–2 sentences explaining how confident the assessment is based on data quantity and consistency."\n'
                    "}\n\n"

                    "FINAL CHECK BEFORE RESPONDING:\n"
                    "- Every sentence must be traceable to the input JSON.\n"
                    "- If unsure, reduce certainty instead of guessing."
                )
            }
        ],
        "temperature": 0.05,
        "top_p": 0.8
    }


    trend_result = {
        "trend_summary": "Trend analysis unavailable.",
        "anomalies_detected": False,
        "confidence_note": "Model confidence low due to missing data."
    }

    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=trend_payload,
            timeout=20
        )

        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            trend_result = json.loads(content)

    except Exception:
        pass  # safe fallback

    return {
        "trend_analysis": trend_result
    }
