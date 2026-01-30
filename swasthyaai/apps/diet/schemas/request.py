from pydantic import BaseModel,Field

class DietInput(BaseModel):
    Age: int
    Height_cm: float
    Weight_kg: float
    BMI: float
    Blood_Pressure_Systolic: float
    Blood_Pressure_Diastolic: float
    Cholesterol_Level: float
    Blood_Sugar_Level: float
    Daily_Steps: float
    Exercise_Frequency: float
    Sleep_Hours: float




from pydantic import BaseModel ,model_validator
from typing import Optional, List, Dict


# Inputs for model prediction
class DietInput(BaseModel):
    Age: Optional[int] = None
    Height_cm: Optional[float] = None
    Weight_kg: Optional[float] = None
    BMI: Optional[float] = None
    Blood_Pressure_Systolic: Optional[int] = None
    Blood_Pressure_Diastolic: Optional[int] = None
    Cholesterol_Level: Optional[int] = None
    Blood_Sugar_Level: Optional[int] = None
    Daily_Steps: Optional[int] = None
    Exercise_Frequency: Optional[int] = None
    Sleep_Hours: Optional[float] = None


# Create Diet Profile Request
class CreateDietProfile(BaseModel):
    user_id: int
    chronic_disease: Optional[str] = None
    allergies: Optional[List[str]] = None
    overall_diet_details: Optional[Dict] = None
    diet_input: DietInput


# Meal Log Request
class CreateMealLog(BaseModel):
    diet_profile_id: int
    meals: Dict


class DietDLInput(BaseModel):
    age: float
    weight: float
    height: float
    bmi: float
    systolic_bp: float
    diastolic_bp: float

    gender: str
    activity: str
    goal: str
    health_condition: str
    diet_type: str
    allergy: str

    meal1_name: str
    meal2_name: str
    meal3_name: str
    meal4_name: str
    meal5_name: str
    meal6_name: str

class DietRequest_ML(BaseModel):
    age: int
    gender: str
    weight: float          # kg
    height: float          # cm
    goal: str
    activity: str
    condition: str
    diet_type: str
    meals_day: int

    BMI: Optional[float] = None

    @model_validator(mode="after")
    def auto_bmi(self):
        if self.BMI is None:
            h_m = self.height / 100
            self.BMI = round(self.weight / (h_m ** 2), 2)
        return self


class NutrientRequest(BaseModel):
    age: float
    height_cm: float
    weight_kg: float
    bmi: float
    sleep_hours: float
    water_liters: float
    junk_food_freq: float
    hemoglobin: float
    vitamin_b12: float
    vitamin_d: float

    fatigue: int
    hair_fall: int
    acidity: int
    weak_immunity: int
    constipation: int
    diabetes: int
    thyroid: int
    pcos: int
    bp: int

    gender_M: int = 0
    gender_F: int = 0
    activity_level_low: int = 0
    activity_level_moderate: int = 0
    activity_level_high: int = 0