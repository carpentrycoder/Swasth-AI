from sqlalchemy import (
    Column, Integer, String, Boolean,
    DateTime, ForeignKey, JSON, func
)
from sqlalchemy.orm import relationship
from swasthyaai.apps.core.db import Base   # ← IMPORTANT: use shared Base


class UserProfile(Base):
    __tablename__ = "user_profiles"
    id = Column(Integer, primary_key=True, index=True)
    user_info = Column(JSON, nullable=False)
    preferences = Column(JSON, nullable=True)
    health_goals = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=func.now())
    is_active = Column(Boolean, default=True)

    # One-to-many relationships
    metrics = relationship(
        "HealthMetric",
        back_populates="user_profile",
        cascade="all, delete-orphan",
        lazy="selectin"
    )

    diet_profiles = relationship(
        "DietProfile",
        back_populates="user_profile",
        cascade="all, delete-orphan",
        lazy="selectin"
    )


class HealthMetric(Base):
    __tablename__ = "health_metrics"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("user_profiles.id"), nullable=False)

    report_info = Column(JSON, nullable=False)      # report metadata
    metrics_data = Column(JSON, nullable=False)     # actual health values { "bmi": 23.4, ... }

    created_at = Column(DateTime, default=func.now())

    # Many-to-one relationship
    user_profile = relationship("UserProfile", back_populates="metrics")
