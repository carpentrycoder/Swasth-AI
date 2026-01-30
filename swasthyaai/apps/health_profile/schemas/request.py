# request.py
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


# ------------------------------------------------------
# HealthMetric Request Schemas
# ------------------------------------------------------

class HealthMetricCreateRequest(BaseModel):
    report_info: Dict[str, Any]
    metrics_data: Dict[str, Any]


# ------------------------------------------------------
# UserProfile Request Schemas
# ------------------------------------------------------

class UserProfileCreateRequest(BaseModel):
    user_info: Dict[str, Any] = Field(
        ..., example={"name": "John", "age": 30, "gender": "male"}
    )
    health_goals: Optional[Dict[str, Any]] = Field(
        None, example={"goal": "weight_loss", "target": 5}
    )


class UserProfileUpdateRequest(BaseModel):
    user_info: Optional[Dict[str, Any]] = Field(None)
    health_goals: Optional[Dict[str, Any]] = Field(None)

