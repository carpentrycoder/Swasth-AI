# response.py
from typing import Dict, Any, Optional
from pydantic import BaseModel
from datetime import datetime


# ------------------------------------------------------
# HealthMetric Response Schemas
# ------------------------------------------------------

class HealthMetricResponse(BaseModel):
    id: int
    user_id: int
    report_info: Dict[str, Any]
    metrics_data: Dict[str, Any]
    created_at: datetime

    model_config = {
        "from_attributes": True
    }


# ------------------------------------------------------
# UserProfile Response Schemas
# ------------------------------------------------------

class UserProfileResponse(BaseModel):
    id: int
    user_info: Dict[str, Any]
    health_goals: Optional[Dict[str, Any]]
    created_at: datetime

    model_config = {
        "from_attributes": True
    }

