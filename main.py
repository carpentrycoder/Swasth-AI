from fastapi import FastAPI , Depends
import sys
import os
from sqlalchemy import select
from swasthyaai.apps.core.db import async_session, get_db

# -------------------------------------------
# 1. FIX PATHS BEFORE IMPORTING YOUR MODULES
# -------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))          # swasthyaai/apps/
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)                       # swasthyaai/
sys.path.append(PROJECT_ROOT)

# -------------------------------------------
# 2. NOW IMPORT YOUR PROJECT MODULES
# -------------------------------------------
from swasthyaai.apps.core.db import engine, Base
from swasthyaai.apps.health_profile.routes import router as health_router
from swasthyaai.apps.diet.routes import router as diet_router
from swasthyaai.apps.vitals_ai.routes import router as vital_router 


# Optional model imports
from swasthyaai.apps.health_profile.models import (
    UserProfile,
    HealthMetric,
)
from swasthyaai.apps.diet.models import (
    DietProfile,
    MealLog
)


# -------------------------------------------
# 3. FASTAPI APPLICATION
# -------------------------------------------
app = FastAPI(title="SwasthyaAI")

# -------------------------------------------
# 4. HOME ROUTE (Fixes 404 on root URL)
# -------------------------------------------
@app.get("/")
def root():
    return {"message": "SwasthyaAI API is running"}


# -------------------------------------------
# 5. INCLUDE ROUTERS
# -------------------------------------------
app.include_router(health_router)
app.include_router(diet_router)
app.include_router(vital_router)

# -------------------------------------------
# 6. CREATE TABLES (async engines use run_sync)
# -------------------------------------------
@app.on_event("startup")
async def setup_database():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@app.get("/user/full-data/{user_id}")
async def get_full_user_data(user_id: int, db=Depends(get_db)):
    """Fetch complete user data across UserProfile → DietProfiles → MealLogs."""
    
    # Fetch user profile
    result = await db.execute(
        select(UserProfile).where(UserProfile.id == user_id)
    )
    user = result.scalar_one_or_none()

    if not user:
        return {"error": "User not found"}

    # Fetch health metrics
    result = await db.execute(
        select(HealthMetric).where(HealthMetric.user_id == user_id)
    )
    health_metrics = result.scalars().all()

    # Fetch diet profiles
    result = await db.execute(
        select(DietProfile).where(DietProfile.user_id == user_id)
    )
    diet_profiles = result.scalars().all()

    # Fetch meal logs for each diet profile
    meal_logs = []
    for diet in diet_profiles:
        result = await db.execute(
            select(MealLog).where(MealLog.diet_profile_id == diet.id)
        )
        logs = result.scalars().all()
        meal_logs.extend(logs)

    return {
        "user": user,
        "health_metrics": health_metrics,
        "diet_profiles": diet_profiles,
        "meal_logs": meal_logs,
    }
