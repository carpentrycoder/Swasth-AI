from pydantic import BaseModel, Field
from typing import List


class DailyVitals(BaseModel):
    bp_sys: float = Field(..., example=120)
    glucose: float = Field(..., example=98)
    heart_rate: float = Field(..., example=72)
    sleep_hours: float = Field(..., example=7.5)
    steps: int = Field(..., example=8000)


class VitalsSequenceRequest(BaseModel):
    """
    Last T days vitals (minimum 14 days recommended)
    """
    user_id: int = Field(..., example=101)
    vitals_sequence: List[DailyVitals]
