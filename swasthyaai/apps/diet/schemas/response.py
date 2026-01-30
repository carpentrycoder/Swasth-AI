from pydantic import BaseModel 
from typing import Any, Dict, List, Optional

class DietRecommendation(BaseModel):
    Recommended_Calories: float
    Recommended_Protein: float
    Recommended_Carbs: float
    Recommended_Fats: float
    Recommended_Meal_Plan: str




from pydantic import BaseModel
from typing import List, Dict, Optional


class DietRecommendation(BaseModel):
    Recommended_Calories: float
    Recommended_Protein: float
    Recommended_Carbs: float
    Recommended_Fats: float
    Recommended_Meal_Plan: str


class DietProfileResponse(BaseModel):
    id: int
    user_id: int
    chronic_disease: Optional[str]
    allergies: Optional[List[str]]
    overall_diet_details: Optional[Dict]
    Recommendations: Dict

    model_config = {
        "from_attributes": True
    }


class MealLogResponse(BaseModel):
    id: int
    diet_profile_id: int
    meals: Dict

    model_config = {
        "from_attributes": True
    }

class NutrientResponse(BaseModel):
    nutrient_probabilities: Dict[str, float]
    required_nutrients: List[str]
    food_recommendations: Dict[str, List[str]]


class DietRecommendationCreate(BaseModel):
    user_id: int
    nutrient_inputs: Dict[str, Any]
