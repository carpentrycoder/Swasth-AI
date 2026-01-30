from fastapi import APIRouter , Depends, HTTPException
from .schemas.request import *
from .schemas.response import *
from .services import *
from .crud import *
from swasthyaai.apps.core.db import get_db
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
import json
import requests

OPENROUTER_API_KEY = ""

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "http://localhost",
    "X-Title": "SwasthyaAI"
}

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


@router.post("/nutrient-predict-recipes/", response_model=NutrientResponseRecipes)
async def predict_recipes(data: NutrientRequest):
    try:
        probs, nutrients, foods = await predict_foods_async(data.dict())

        # ==============================
        # OPENROUTER – INDIAN RECIPE MAP
        # ==============================
        recipe_payload = {
            "model": "openai/gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "ROLE: Indian recipe mapping engine.\n\n"
                        "SOURCE OF TRUTH:\n"
                        "- Use ONLY the foods provided in input.\n\n"
                        "STEP 1 – CLEANING:\n"
                        "- Ignore non-food items (e.g. sunlight, doctor advice).\n"
                        "- Ignore empty or non-edible entries.\n\n"
                        "STEP 2 – RECIPE FORMATION:\n"
                        "- Combine compatible foods into SIMPLE Indian dishes.\n"
                        "- Use common Indian household logic only.\n\n"
                        "STRICT RULES:\n"
                        "- Do NOT add new ingredients.\n"
                        "- Do NOT add nutrition or health claims.\n"
                        "- Do NOT give medical advice.\n"
                        "- Indian dishes ONLY.\n\n"
                        "OUTPUT RULES:\n"
                        "- Valid JSON only.\n"
                        "- Empty arrays allowed if not applicable.\n"
                        "- No explanations."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "INPUT FOOD DATA (grouped by nutrient):\n"
                        f"{json.dumps(foods)}\n\n"
                        "OUTPUT FORMAT (exact):\n"
                        "{\n"
                        '  "breakfast": ["recipe name"],\n'
                        '  "brunch": ["recipe name"],\n'
                        '  "lunch": ["recipe name"],\n'
                        '  "dinner": ["recipe name"]\n'
                        "}"
                    )
                }
            ],
            "temperature": 0.15
        }

        recipe_resp = requests.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=recipe_payload
        )

        recipe_json = recipe_resp.json()
        indian_recipes = json.loads(
            recipe_json["choices"][0]["message"]["content"]
        )

        # ==============================
        # FINAL RESPONSE
        # ==============================
        return {
            "nutrient_probabilities": probs,
            "required_nutrients": nutrients,
            "food_recommendations": foods,
            "indian_recipe_suggestions": indian_recipes
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
