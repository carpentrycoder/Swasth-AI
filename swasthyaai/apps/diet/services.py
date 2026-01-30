
import joblib
import pandas as pd
import numpy as np
import os
import random
import torch
import torch.nn as nn
from .schemas.request import *
import torch.nn.functional as F
from fastapi.concurrency import run_in_threadpool
from datetime import datetime

# =================================================================
# DEVICE
# =================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# get the list of input features
INPUT_COLUMNS = list(DietDLInput.__fields__.keys())

# --------------------------
# Load Model - ML and DL Models
# --------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Pickle_Models", "diet_multioutput_model.pkl")
model = joblib.load(MODEL_PATH)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DL_Models = os.path.join(BASE_DIR, "Pickle_Models")

scaler = joblib.load(os.path.join(DL_Models, "scaler.joblib"))
y_scaler = joblib.load(os.path.join(DL_Models, "y_scaler.joblib"))
target_cols = joblib.load(os.path.join(DL_Models, "target_cols.joblib"))
try:
    ohe = joblib.load(os.path.join(DL_Models, "ohe_encoder.joblib"))
except:
    ohe = None

# =================================================================
# MODEL CLASS — must match training architecture
# =================================================================
# Same model architecture
class DietRegressor(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

# Load model
# NOTE: input_dim must match training input size
trained_input_dim = scaler.mean_.shape[0]
output_dim = len(target_cols)

# Load Torch Model
MODEL_PT_PATH = os.path.join(DL_Models, "diet_multioutput_model.pt")


model = DietRegressor(trained_input_dim, output_dim)
model.load_state_dict(torch.load(MODEL_PT_PATH, map_location=DEVICE))
model.eval()

# --------------------------
# Safe Ranges (exact model features)
# --------------------------
safe_ranges = {
    "Age": (18, 65),
    "Height_cm": (150, 190),
    "Weight_kg": (50, 100),

    "BMI": (18.5, 29.9),

    "Blood_Pressure_Systolic": (90, 130),
    "Blood_Pressure_Diastolic": (60, 85),
    "Cholesterol_Level": (120, 220),
    "Blood_Sugar_Level": (70, 110),

    "Daily_Steps": (2000, 12000),
    "Exercise_Frequency": (0, 7),
    "Sleep_Hours": (5, 9),

    "Caloric_Intake": (1500, 3000),
    "Protein_Intake": (40, 120),
    "Carbohydrate_Intake": (150, 350),
    "Fat_Intake": (30, 100),

    "BP_Score": (0, 100),
    "Exercise_Score": (0, 10),
    "Lifestyle_Risk_Score": (0, 100)
}

# -----------------------------
# Nutrient → Food Maps (FULL EXTENDED)
# -----------------------------
EXTENDED_FOODS = {

    # -----------------
    # Vitamin C rich
    # -----------------
    "vitamin_c": [
        "Amla","Apple","Banana","Orange","Papaya","Mango","Pomegranate",
        "Guava","Watermelon","Muskmelon","Grapes","Pineapple","Kiwi",
        "Lemon","Sweet Lime","Strawberry","Blueberry","Raspberry",
        "Blackberry","Cranberry","Custard Apple","Dragon Fruit","Lychee",
        "Jamun","Pear","Peach","Plum","Apricot","Cherry","Grapefruit",
        "Passion Fruit","Jackfruit"
    ],

    # -----------------
    # Iron rich
    # -----------------
    "iron": [
        "Spinach","Fenugreek Leaves","Amaranth Leaves","Moringa Leaves",
        "Coriander Leaves","Mint Leaves","Curry Leaves","Mustard Greens",
        "Beetroot","Carrot","Radish","Turnip","Sweet Potato","Potato",
        "Onion","Garlic","Ginger","Tomato","Cucumber",
        "Bottle Gourd","Ridge Gourd","Bitter Gourd","Pumpkin","Ash Gourd",
        "Broccoli","Cauliflower","Cabbage","Capsicum","Green Beans",
        "Okra","Eggplant","Zucchini","Ivy Gourd","Pointed Gourd",
        "Lotus Root","Drumstick","Cluster Beans","Green Peas",
        "Broad Beans","Mushroom","Brussels Sprouts","Asparagus",
        "Lettuce","Celery","Kale","Swiss Chard","Bok Choy",
        "Artichoke","Arugula","Watercress",
        "Red Lentils","Green Gram","Black Chickpeas","Kidney Beans",
        "Soybeans","Moth Beans","Horse Gram","Fava Beans"
    ],

    # -----------------
    # Protein rich
    # -----------------
    "protein": [
        "Dal","Red Lentils","Moong Dal","Toor Dal","Urad Dal","Chana Dal",
        "Chickpeas","Black Chickpeas","White Chickpeas","Rajma",
        "Black Beans","Pinto Beans","Navy Beans","Soybeans",
        "Paneer","Tofu","Tempeh","Milk","Yogurt","Curd","Eggs",
        "Chicken","Turkey","Fish","Salmon","Tuna","Mackerel",
        "Sardines","Prawns","Mutton","Liver",
        "Peanuts","Almonds","Walnuts","Cashews","Pistachios",
        "Pumpkin Seeds","Sunflower Seeds","Chia Seeds","Flax Seeds",
        "Hemp Seeds"
    ],

    # -----------------
    # Vitamin B12
    # -----------------
    "b12": [
        "Milk","Curd","Paneer","Cheese","Eggs",
        "Chicken","Fish","Salmon","Tuna","Mackerel",
        "Sardines","Prawns","Mutton","Liver"
    ],

    # -----------------
    # Vitamin D
    # -----------------
    "vitamin_d": [
        "Sunlight","Mushrooms","Fortified Milk",
        "Eggs","Fish","Salmon","Tuna","Sardines"
    ],

    # -----------------
    # Healthy fats / Omega-3
    # -----------------
    "healthy_fats": [
        "Almonds","Walnuts","Cashews","Pistachios","Hazelnuts",
        "Macadamia Nuts","Pecans","Flax Seeds","Chia Seeds",
        "Hemp Seeds","Sesame Seeds","Sunflower Seeds",
        "Pumpkin Seeds","Fish Oil","Ghee","Butter"
    ],

    # -----------------
    # Whole grains & carbs
    # -----------------
    "whole_grains": [
        "Brown Rice","Red Rice","Black Rice","Quinoa","Oats",
        "Barley","Buckwheat","Millets","Bajra","Ragi",
        "Foxtail Millet","Little Millet","Jowar","Rajgira",
        "Whole Wheat","Bulgur Wheat","Wheat Bran","Cornmeal",
        "Wild Rice","Farro","Spelt"
    ],

    # -----------------
    # Immunity & herbs
    # -----------------
    "immunity_boosters": [
        "Turmeric","Black Pepper","Cinnamon","Cardamom",
        "Cloves","Bay Leaf","Nutmeg","Mace","Star Anise",
        "Saffron","Tulsi","Neem","Aloe Vera","Honey",
        "Jaggery","Ashwagandha","Spirulina",
        "Wheatgrass","Barley Grass","Moringa Powder"
    ]
}

# --------------------------
# Helper Functions
# --------------------------
def calculate_bmi(height_cm, weight_kg):
    if height_cm is None or weight_kg is None:
        return None
    return round(weight_kg / ((height_cm / 100) ** 2), 2)


def fill_missing_with_safe_ranges(data_dict):
    filled = {}

    # Use INPUT_COLUMNS instead of model.feature_names_in_
    for feature in INPUT_COLUMNS:
        if feature in data_dict and data_dict[feature] not in [None, "", "null"]:
            filled[feature] = data_dict[feature]
        else:
            # fallback to safe_ranges if available, else 0
            if feature in safe_ranges:
                low, high = safe_ranges[feature]
                filled[feature] = round(random.uniform(low, high), 2)
            else:
                filled[feature] = 0  # or None, depending on your preference

    return filled


def compute_extra_scores(row):
    # Auto-calc BMI
    if row["BMI"] is None or row["BMI"] == 0:
        row["BMI"] = calculate_bmi(row["Height_cm"], row["Weight_kg"])

    # BP Score
    row["BP_Score"] = max(0, 100 - abs(row["Blood_Pressure_Systolic"] - 120))

    # Exercise Score (0–10)
    row["Exercise_Score"] = min(10, row["Exercise_Frequency"] * 1.5)

    # Lifestyle Risk Score (simple heuristic)
    row["Lifestyle_Risk_Score"] = max(
        0,
        100
        - (row["Daily_Steps"] / 120)
        - (row["Sleep_Hours"] * 5)
        - (row["Exercise_Score"] * 6)
    )

    return row

# =============================
# INPUT-SENSITIVE NOISE (IMPROVED)
# =============================
def input_based_noise(x_tensor, feature_weight=0.25):
    """
    Feature-aware deterministic noise.
    Different lifestyle & vitals -> different logits
    """
    base = torch.sin(x_tensor.sum(dim=1))
    variance = torch.std(x_tensor, dim=1)

    noise = base * variance * feature_weight
    return noise.unsqueeze(1)

def apply_nutrient_coupling(nutrient_probs):
    # iron high ⇒ boost related nutrients slightly
    iron_prob = nutrient_probs.get("output_iron", 0)

    if iron_prob > 0.6:
        nutrient_probs["output_b12"] = max(
            nutrient_probs["output_b12"],
            iron_prob * 0.8
        )
        nutrient_probs["output_vitamin_d"] = max(
            nutrient_probs["output_vitamin_d"],
            iron_prob * 0.7
        )
        nutrient_probs["output_calcium"] = max(
            nutrient_probs["output_calcium"],
            iron_prob * 0.5
        )

    return nutrient_probs 

# --------------------------
# Main Prediction Function
# --------------------------
def predict_diet(data: dict):
    # Step 1 — Fill missing user inputs using safe ranges
    data = fill_missing_with_safe_ranges(data)

    # Step 2 — Compute auto-derived fields correctly
    data = compute_extra_scores(data)

    # Step 3 — Convert to DataFrame aligned to model
    df = pd.DataFrame([data], columns=model.feature_names_in_)

    # Step 4 — Predict using model
    pred = model.predict(df)[0]

    # Extract predicted values
    calories = float(pred[0])
    protein = float(pred[1])
    carbs = float(pred[2])
    fats = float(pred[3])

    # Step 5 — Determine meal plan based on calories
    if calories > 2500:
        meal_plan = "High Calorie Diet"
    elif calories > 1800:
        meal_plan = "Balanced Diet"
    else:
        meal_plan = "Low Calorie Diet"

    # Step 6 — Return final recommendation
    return {
        "Recommended_Calories": round(calories, 2),
        "Recommended_Protein": round(protein, 2),
        "Recommended_Carbs": round(carbs, 2),
        "Recommended_Fats": round(fats, 2),
        "Recommended_Meal_Plan": meal_plan
    }


def generate_recommendation(data: dict):
    recommendation = predict_diet(data)      # ML model is used here

    return {
        "Recommended_Calories": recommendation["Recommended_Calories"],
        "Recommended_Protein": recommendation["Recommended_Protein"],
        "Recommended_Carbs": recommendation["Recommended_Carbs"],
        "Recommended_Fats": recommendation["Recommended_Fats"],
        "Recommended_Meal_Plan": recommendation["Recommended_Meal_Plan"]
    }


# =================================================================
# PREPROCESSING FOR DL MODEL
# =================================================================
def preprocess_DL(df: pd.DataFrame) -> np.ndarray:
    # 1. Split numeric & categorical columns SAME as training
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Ensure missing categorical = "missing"
    for c in cat_cols:
        df[c] = df[c].fillna("missing")

    # Numeric values → float
    X_num = df[num_cols].astype(float).values if num_cols else np.zeros((len(df), 0))

    # 2. Apply OneHotEncoder (must exist, trained before)
    if cat_cols:
        X_cat = ohe.transform(df[cat_cols].astype(str))
    else:
        X_cat = np.zeros((len(df), 0))

    # 3. Combine numeric + categorical
    X_all = np.hstack([X_num, X_cat])

    # 4. Apply StandardScaler
    X_scaled = scaler.transform(X_all)

    return X_scaled


# =================================================================
# PREDICTION USING DEEP LEARNING
# =================================================================
def predict_diet_dl(data: dict):
    df = pd.DataFrame([data])

    # Preprocess using training pipeline
    X_scaled = preprocess_DL(df)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        preds_scaled = model(X_tensor).numpy()

    # Unscale predictions
    preds = y_scaler.inverse_transform(preds_scaled)

    result = dict(zip(target_cols, preds[0].tolist()))
    return result

# =================================================================
# WRAPPER FOR ROUTES — DL
# =================================================================
def generate_recommendation_dl(data: dict):
    # Call the Deep Learning predictor, not the ML predictor
    prediction = predict_diet_dl(data)
    return prediction

# --------------------------
# Test Example
# --------------------------
if __name__ == "__main__":
    sample_input = {
        "Age": 28,
        "Height_cm": 175,
        "Weight_kg": 70,
        "BMI": None,
        "Blood_Pressure_Systolic": 118,
        "Blood_Pressure_Diastolic": 78,
        "Cholesterol_Level": 190,
        "Blood_Sugar_Level": 95,
        "Daily_Steps": 7000,
        "Exercise_Frequency": 3,
        "Sleep_Hours": 7
    }

    result = predict_diet(sample_input)
    print(result)


# =================================================================
# Deep Learning "Nutrient Recommendation API"
# =================================================================
NUTRI_MODEL_DIR = os.path.join(BASE_DIR,"Pickle_Models","nutri_dl")

# =============================
# Lazy-loaded globals
# =============================
_model = None
_scaler = None
_TARGET_COLS = None
_NUMERIC_COLS = None
_BINARY_COLS = None
_ONEHOT_COLS = None
_THRESHOLDS = None

class NutrientPredictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),

        nn.Linear(256, 128),
        nn.ReLU(),
        nn.BatchNorm1d(128),
        nn.Dropout(0.2),

        nn.Linear(128, output_dim)
    )

    def forward(self, x):
        return  self.net(x)

# =============================
# LOAD MODEL + PREPROCESSING
# =============================
def load_model_and_preprocessing():
    global _model, _scaler, _TARGET_COLS, _NUMERIC_COLS, _BINARY_COLS, _ONEHOT_COLS, _THRESHOLDS

    if _model is None:
        _scaler = joblib.load(os.path.join(NUTRI_MODEL_DIR, "scaler.joblib"))
        _TARGET_COLS = joblib.load(os.path.join(NUTRI_MODEL_DIR, "target_cols.joblib"))
        _NUMERIC_COLS = joblib.load(os.path.join(NUTRI_MODEL_DIR, "numeric_cols.joblib"))
        _BINARY_COLS = joblib.load(os.path.join(NUTRI_MODEL_DIR, "binary_cols.joblib"))
        _ONEHOT_COLS = joblib.load(os.path.join(NUTRI_MODEL_DIR, "onehot_cols.joblib"))
        _THRESHOLDS = joblib.load(os.path.join(NUTRI_MODEL_DIR, "thresholds.joblib"))

        _model = NutrientPredictor(
            input_dim=len(_NUMERIC_COLS) + len(_BINARY_COLS) + len(_ONEHOT_COLS),
            output_dim=len(_TARGET_COLS)
        )

        _model.load_state_dict(
            torch.load(
                os.path.join(NUTRI_MODEL_DIR, "nutrient_model.pt"),
                map_location="cpu"
            )
        )

        _model.eval()

        print("=== MODEL FEATURE CHECK ===")
        print("Numeric:", len(_NUMERIC_COLS))
        print("Binary:", len(_BINARY_COLS))
        print("OneHot:", len(_ONEHOT_COLS))
        print("Total:", len(_NUMERIC_COLS) + len(_BINARY_COLS) + len(_ONEHOT_COLS))
        print("Model expects:", _model.net[0].in_features)
        print("===========================")

    return (
        _model,
        _scaler,
        _TARGET_COLS,
        _NUMERIC_COLS,
        _BINARY_COLS,
        _ONEHOT_COLS,
        _THRESHOLDS
    )

# =============================
# INPUT PREPARATION
# =============================
def prepare_input(raw_input: dict):
    _, scaler, _, NUMERIC_COLS, BINARY_COLS, ONEHOT_COLS, _ = load_model_and_preprocessing()

    # Numeric
    numeric_data = {c: float(raw_input.get(c, 0.0)) for c in NUMERIC_COLS}
    numeric_df = pd.DataFrame([numeric_data])
    numeric_scaled = scaler.transform(numeric_df)[0]

    # Binary
    binary_vals = [int(raw_input.get(c, 0)) for c in BINARY_COLS]

    # One-hot (FIXED)
    onehot_vector = np.zeros(len(ONEHOT_COLS), dtype=np.float32)
    for col in ONEHOT_COLS:
        if raw_input.get(col, 0) == 1:
            onehot_vector[ONEHOT_COLS.index(col)] = 1

    return np.concatenate([numeric_scaled, binary_vals, onehot_vector]).astype(np.float32)


# =============================
# CORE PREDICTION
# =============================
def apply_nutrient_coupling(nutrient_probs):
    # iron high ⇒ boost related nutrients slightly
    iron_prob = nutrient_probs.get("output_iron", 0)

    if iron_prob > 0.6:
        nutrient_probs["output_b12"] = max(
            nutrient_probs["output_b12"],
            iron_prob * 0.8
        )
        nutrient_probs["output_vitamin_d"] = max(
            nutrient_probs["output_vitamin_d"],
            iron_prob * 0.7
        )
        nutrient_probs["output_calcium"] = max(
            nutrient_probs["output_calcium"],
            iron_prob * 0.5
        )

    return nutrient_probs


def predict_foods(raw_input: dict):
    x_input = prepare_input(raw_input)
    model, _, TARGET_COLS, _, _, _, thresholds = load_model_and_preprocessing()

    x_tensor = torch.tensor(x_input).unsqueeze(0)

    with torch.no_grad():
        logits = model(x_tensor)
        logits = torch.clamp(logits, -10, 10)

        # 🔥 FEATURE-AWARE INPUT NOISE
        logits = logits + input_based_noise(x_tensor)

        TEMPERATURE = 3.0
        probs = torch.sigmoid(logits / TEMPERATURE)

    probs = probs[0]
    probs_np = probs.cpu().numpy()

    nutrient_probs = {
        k: float(v)
        for k, v in zip(TARGET_COLS, probs_np)
    }

    # =============================
    # 🧠 CONTEXTUAL CALIBRATIONS
    # =============================
    hb = raw_input.get("hemoglobin", 14)
    fatigue = raw_input.get("fatigue", 0)
    weak_immunity = raw_input.get("weak_immunity", 0)
    sleep = raw_input.get("sleep_hours", 7)
    junk = raw_input.get("junk_food_freq", 0)
    activity_high = raw_input.get("activity_level_high", 0)
    activity_low = raw_input.get("activity_level_low", 0)

    # 🩸 Iron realism
    if hb > 11.5:
        nutrient_probs["output_iron"] *= 0.85
    if hb < 12:
        nutrient_probs["output_iron"] *= 1.08

    # 🧠 Fatigue & sleep
    if fatigue == 1 or sleep < 6:
        nutrient_probs["output_b12"] *= 1.10
        nutrient_probs["output_vitamin_d"] *= 1.08

    # 🦠 Immunity
    if weak_immunity == 1:
        nutrient_probs["output_vitamin_c"] *= 1.15

    # 🍔 Junk food
    if junk >= 4:
        nutrient_probs["output_fiber"] *= 1.20
        nutrient_probs["output_calcium"] *= 1.10

    # 🏃 Activity
    if activity_high == 1:
        nutrient_probs["output_protein"] *= 1.15
    if activity_low == 1:
        nutrient_probs["output_fiber"] *= 1.10

    # 🔥 Medical nutrient coupling
    nutrient_probs = apply_nutrient_coupling(nutrient_probs)

    # =============================
    # ✅ FIX 1: FINAL PROBABILITY CLAMP
    # =============================
    for k in nutrient_probs:
        nutrient_probs[k] = float(
            np.clip(nutrient_probs[k], 0.01, 0.99)
        )

    # =============================
    # ✅ FIX 2: SMART NUTRIENT SELECTION (MAX 4)
    # =============================
    sorted_nutrients = sorted(
        nutrient_probs.items(),
        key=lambda x: x[1],
        reverse=True
    )

    required_nutrients = []
    for k, v in sorted_nutrients:
        if v >= 0.55 and len(required_nutrients) < 4:
            required_nutrients.append(k.replace("output_", ""))

    # =============================
    # ✅ FIX 3: SAFE FOOD FALLBACK
    # =============================
    foods = {}
    for n in required_nutrients:
        food_list = EXTENDED_FOODS.get(n, [])
        if not food_list:
            food_list = ["Consult doctor / balanced diet advised"]
        foods[n] = food_list[:6]

    return nutrient_probs, required_nutrients, foods

async def predict_foods_async(raw_input: dict):
    return await run_in_threadpool(
        predict_foods,
        raw_input
    )

#################### API DB Service ######################
async def generate_and_store_recommendation(
    raw_input: dict
) -> dict:
    """
    Calls DL model and formats output for DB storage
    """

    probs, nutrients, foods = await predict_foods_async(raw_input)

    recommendation_payload = {
        "nutrient_probabilities": probs,
        "required_nutrients": nutrients,
        "food_recommendations": foods,
        "generated_at": datetime.utcnow().isoformat()
    }

    return recommendation_payload