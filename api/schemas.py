"""
📋 SCHEMAS - Modelos de datos para la API
==========================================
Pydantic schemas para validación de datos
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict
from datetime import datetime

class HouseInput(BaseModel):
    """Input básico para predicción"""
    med_income: float = Field(..., alias="MedInc", ge=0.5, le=15.0)
    house_age: float = Field(..., alias="HouseAge", ge=1, le=52)
    avg_rooms: float = Field(..., alias="AveRooms", ge=1.0, le=15.0)
    avg_bedrooms: float = Field(..., alias="AveBedrms", ge=0.5, le=8.0)
    population: float = Field(..., alias="Population", ge=1, le=50000)
    avg_occupancy: float = Field(..., alias="AveOccup", ge=1.0, le=10.0)
    latitude: float = Field(..., alias="Latitude", ge=32.0, le=42.0)
    longitude: float = Field(..., alias="Longitude", ge=-125.0, le=-114.0)
    
    class Config:
        populate_by_name = True

class PredictionResult(BaseModel):
    """Resultado de predicción"""
    price: float
    price_formatted: str
    confidence_lower: float
    confidence_upper: float
    model_name: str
    r2_score: float