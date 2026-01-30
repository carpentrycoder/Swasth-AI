from sqlalchemy import Column, Integer, String, JSON, DateTime, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from swasthyaai.apps.core.db import Base
from swasthyaai.apps.health_profile.models import UserProfile

class DietProfile(Base):
    __tablename__ = "diet_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("user_profiles.id"), nullable=False)
    chronic_disease = Column(String, nullable=True)
    overall_diet_details = Column(JSON, nullable=True)
    allergies = Column(JSON, nullable=True)
    Recommendations = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=func.now())

    # relationships
    user_profile = relationship("UserProfile", back_populates="diet_profiles")
    meal_logs = relationship("MealLog", back_populates="diet_profile")

class MealLog(Base):
    __tablename__ = "meal_logs"

    id = Column(Integer, primary_key=True, index=True)
    diet_profile_id = Column(Integer, ForeignKey("diet_profiles.id"))
    date = Column(DateTime, default=func.now())
    meals = Column(JSON, nullable=False)  # {"breakfast": "...", "lunch": "..."}
    
    diet_profile = relationship("DietProfile", back_populates="meal_logs")
