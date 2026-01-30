from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from .models import UserProfile, HealthMetric


# ----------------------------------------------------
# CREATE PROFILE
# ----------------------------------------------------
async def create_user_profile(db: AsyncSession, data):
    new_profile = UserProfile(**data.model_dump())

    db.add(new_profile)
    await db.commit()
    await db.refresh(new_profile)
    return new_profile


# ----------------------------------------------------
# GET PROFILE BY USER ID
# ----------------------------------------------------
async def get_user_profile(db: AsyncSession, user_id: int):
    result = await db.execute(
        select(UserProfile).where(UserProfile.id == user_id)
    )
    return result.scalar_one_or_none()


# ----------------------------------------------------
# UPDATE PROFILE
# ----------------------------------------------------
async def update_user_profile(db: AsyncSession, user_id: int, data):
    profile = await get_user_profile(db, user_id)
    if not profile:
        return None

    update_data = data.model_dump(exclude_unset=True)

    for key, value in update_data.items():
        setattr(profile, key, value)

    await db.commit()
    await db.refresh(profile)
    return profile


# ----------------------------------------------------
# ADD HEALTH METRIC
# ----------------------------------------------------
async def add_health_metric(db: AsyncSession, user_id: int, data):
    metric = HealthMetric(
        user_id=user_id,
        **data.model_dump(exclude={"user_id"})
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


# ----------------------------------------------------
# GET ALL HEALTH METRICS
# ----------------------------------------------------
async def get_health_metrics(db: AsyncSession, user_id: int):
    result = await db.execute(
        select(HealthMetric).where(HealthMetric.user_id == user_id)
    )
    return result.scalars().all()
