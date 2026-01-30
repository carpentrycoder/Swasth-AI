from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from . import crud
from .schemas.request import (
    UserProfileCreateRequest,
    UserProfileUpdateRequest,
    HealthMetricCreateRequest
)
from .schemas.response import (
    UserProfileResponse,
    HealthMetricResponse
)
from swasthyaai.apps.core.db import get_db

router = APIRouter(prefix="/profile", tags=["Health Profile"])


# ----------------------------------------------------
# CREATE USER PROFILE
# ----------------------------------------------------
@router.post("/", response_model=UserProfileResponse, status_code=status.HTTP_201_CREATED)
async def create_user_profile(
    data: UserProfileCreateRequest,
    db: AsyncSession = Depends(get_db)
):
    profile = await crud.create_user_profile(db, data)
    return profile


# ----------------------------------------------------
# GET USER PROFILE
# ----------------------------------------------------
@router.get("/{user_id}", response_model=UserProfileResponse)
async def get_user_profile(
    user_id: int,
    db: AsyncSession = Depends(get_db)
):
    profile = await crud.get_user_profile(db, user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="User profile not found")
    return profile


# ----------------------------------------------------
# UPDATE PROFILE
# ----------------------------------------------------
@router.put("/{user_id}", response_model=UserProfileResponse)
async def update_user_profile(
    user_id: int,
    data: UserProfileUpdateRequest,
    db: AsyncSession = Depends(get_db)
):
    updated = await crud.update_user_profile(db, user_id, data)
    if not updated:
        raise HTTPException(status_code=404, detail="User profile not found")
    return updated


# ----------------------------------------------------
# ADD HEALTH METRIC
# ----------------------------------------------------
@router.post("/{user_id}/metrics", response_model=HealthMetricResponse)
async def add_metric(
    user_id: int,
    data: HealthMetricCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    return await crud.add_health_metric(db, user_id, data)


# ----------------------------------------------------
# GET ALL METRICS
# ----------------------------------------------------
@router.get("/{user_id}/metrics", response_model=List[HealthMetricResponse])
async def get_metrics(
    user_id: int,
    db: AsyncSession = Depends(get_db)
):
    return await crud.get_health_metrics(db, user_id)
