from fastapi import APIRouter , Depends, HTTPException
from .schemas.request import *
from .schemas.response import *
from .services import *
from .crud import *
from swasthyaai.apps.core.db import get_db
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

router = APIRouter(prefix="/diet", tags=["Diet Recommendation"])


"""
{
  "Age": 27,
  "Height_cm": 170,
  "Weight_kg": 70,
  "BMI": 24.22,
  "Blood_Pressure_Systolic": 120,
  "Blood_Pressure_Diastolic": 80,
  "Cholesterol_Level": 200,
  "Blood_Sugar_Level": 90,
  "Daily_Steps": 6000,
  "Exercise_Frequency": 3,
  "Sleep_Hours": 7.5
}
"""
@router.post("/predict/", response_model=DietRecommendation)
def get_diet_recommendation(user: DietInput):
    result = predict_diet(user.dict())
    return result



"""
{
  "user_id": 1,
  "diet_input": {
    "Age": 25,
    "Height_cm": 170,
    "Weight_kg": 70,
    "BMI": 24,
    "Blood_Pressure_Systolic": 120,
    "Blood_Pressure_Diastolic": 80,
    "Cholesterol_Level": 180,
    "Blood_Sugar_Level": 95,
    "Daily_Steps": 4000,
    "Exercise_Frequency": 3,
    "Sleep_Hours": 7
  },
  "chronic_disease": "diabetes",
  "allergies": ["milk"],
  "overall_diet_details": {
    "diet_type": "veg",
    "preferred_meal_times": ["breakfast", "lunch", "dinner"],
    "food_preferences": ["low sugar", "high fiber"]
  }
}

"""
@router.post("/generate", response_model=DietProfileResponse)
async def create_diet_profile(payload: CreateDietProfile, db: AsyncSession = Depends(get_db)):
    rec = generate_recommendation(payload.diet_input.model_dump())

    new_profile = await diet_crud.create_profile(
        db=db,
        user_id=payload.user_id,
        chronic_disease=payload.chronic_disease,
        allergies=payload.allergies,
        overall_diet_details=payload.overall_diet_details,
        recommendations=rec,
    )
    return new_profile


@router.get("/profile/{profile_id}", response_model=DietProfileResponse)
async def get_profile(profile_id: int, db: AsyncSession = Depends(get_db)):
    return await diet_crud.get_profile(db, profile_id)


@router.post("/meal-log", response_model=MealLogResponse)
async def add_meal_log(payload: CreateMealLog, db: AsyncSession = Depends(get_db)):
    return await meal_crud.create_meal_log(
        db=db,
        diet_profile_id=payload.diet_profile_id,
        meals=payload.meals
    )


@router.get("/meal-log/{profile_id}", response_model=list[MealLogResponse])
async def get_logs(profile_id: int, db: AsyncSession = Depends(get_db)):
    return await meal_crud.get_logs(db, profile_id)

@router.post("/recommendation_dl/")
async def get_recommendation_deep_learning(payload: DietDLInput):
    result = await run_in_threadpool(
        generate_recommendation_dl,
        payload.dict()
    )
    return result

@router.post("/nutrient-predict/", response_model=NutrientResponse)
async def predict(data: NutrientRequest):
    try:
        probs, nutrients, foods = await predict_foods_async(
            data.dict()
        )
        return {
            "nutrient_probabilities": probs,
            "required_nutrients": nutrients,
            "food_recommendations": foods
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@router.post("/profile-with-recommendation/")
async def create_or_update_diet_recommendation(
    payload: DietRecommendationCreate,
    db: AsyncSession = Depends(get_db)
):
    try:
        # 1️⃣ Generate DL recommendation
        recommendation = await generate_and_store_recommendation(
            payload.nutrient_inputs
        )

        # 2️⃣ Check if profile exists for user
        existing_profile = await diet_crud.get_profile_by_user_id(
            db=db,
            user_id=payload.user_id
        )

        # 3️⃣ Create or Update
        if existing_profile:
            profile = await diet_crud.update_recommendation(
                db=db,
                profile=existing_profile,
                recommendations=recommendation
            )
            action = "updated"
        else:
            profile = await diet_crud.create_profile(
                db=db,
                user_id=payload.user_id,
                recommendations=recommendation
            )
            action = "created"

        return {
            "status": "success",
            "action": action,
            "diet_profile_id": profile.id,
            "recommendations": recommendation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
