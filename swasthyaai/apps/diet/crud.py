from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from .models import DietProfile, MealLog


class DietCRUD:

    # ✅ Create profile (ASYNC)
    async def create_profile(
        self,
        db: AsyncSession,
        user_id: int,
        chronic_disease: str,
        allergies: list,
        overall_diet_details: dict,
        recommendations: dict
    ):
        profile = DietProfile(
            user_id=user_id,
            chronic_disease=chronic_disease,
            allergies=allergies,
            overall_diet_details=overall_diet_details,
            Recommendations=recommendations
        )

        db.add(profile)
        await db.commit()
        await db.refresh(profile)

        return profile

    # ✅ Get profile by ID (ASYNC)
    async def get_profile(self, db: AsyncSession, profile_id: int):
        query = select(DietProfile).where(DietProfile.id == profile_id)
        result = await db.execute(query)
        return result.scalar_one_or_none()
    
    async def get_profile_by_user_id(
        self,
        db: AsyncSession,
        user_id: int
    ):
        result = await db.execute(
            select(DietProfile).where(DietProfile.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def update_recommendation(
        self,
        db: AsyncSession,
        profile: DietProfile,
        recommendations: dict
    ):
        profile.Recommendations = recommendations
        await db.commit()
        await db.refresh(profile)
        return profile



class MealCRUD:

    # ✅ Create meal log (ASYNC)
    async def create_meal_log(self, db: AsyncSession, diet_profile_id: int, meals: dict):
        log = MealLog(
            diet_profile_id=diet_profile_id,
            meals=meals
        )

        db.add(log)
        await db.commit()
        await db.refresh(log)

        return log

    # ✅ Get meal logs (ASYNC)
    async def get_logs(self, db: AsyncSession, profile_id: int):
        query = select(MealLog).where(MealLog.diet_profile_id == profile_id)
        result = await db.execute(query)
        return result.scalars().all()


# Instantiate CRUD handlers
diet_crud = DietCRUD()
meal_crud = MealCRUD()
