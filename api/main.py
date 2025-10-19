"""
🚀 API REST PARA PREDICCIÓN DE PRECIOS DE CASAS EN CALIFORNIA
=============================================================
FastAPI para integración con Laravel/Moonshine
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import uvicorn

# Configuración de la API
app = FastAPI(
    title="🏠 California House Price Predictor API",
    description="API REST para predecir precios de casas en California",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS (para permitir peticiones desde Laravel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especifica los dominios permitidos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar modelo, scaler y metadata
try:
    model = joblib.load('../data/models/california_housing_model.pkl')
    scaler = joblib.load('../data/models/scaler.pkl')
    metadata = joblib.load('../data/models/model_metadata.pkl')
    print("✅ Modelo cargado exitosamente")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    model = None
    scaler = None
    metadata = None

# Modelos de datos (Pydantic Schemas)
class HouseFeatures(BaseModel):
    """Características de la casa para predicción"""
    MedInc: float = Field(..., ge=0.5, le=15.0, description="Ingreso medio del área (en $10,000)")
    HouseAge: float = Field(..., ge=1, le=52, description="Edad media de las casas (años)")
    AveRooms: float = Field(..., ge=1.0, le=15.0, description="Promedio de habitaciones")
    AveBedrms: float = Field(..., ge=0.5, le=8.0, description="Promedio de dormitorios")
    Population: float = Field(..., ge=1, le=50000, description="Población del área")
    AveOccup: float = Field(..., ge=1.0, le=10.0, description="Ocupantes por vivienda")
    Latitude: float = Field(..., ge=32.0, le=42.0, description="Latitud (32-42)")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Longitud (-125 a -114)")
    
    @validator('AveBedrms')
    def bedrooms_less_than_rooms(cls, v, values):
        if 'AveRooms' in values and v > values['AveRooms']:
            raise ValueError('Los dormitorios no pueden ser más que las habitaciones totales')
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "MedInc": 3.5,
                "HouseAge": 20,
                "AveRooms": 5.0,
                "AveBedrms": 2.0,
                "Population": 1500,
                "AveOccup": 3.0,
                "Latitude": 37.77,
                "Longitude": -122.42
            }
        }

class PredictionResponse(BaseModel):
    """Respuesta de la predicción"""
    success: bool
    price_usd: float = Field(..., description="Precio predicho en USD")
    price_formatted: str = Field(..., description="Precio formateado con comas")
    confidence_interval: dict = Field(..., description="Intervalo de confianza")
    model_info: dict = Field(..., description="Información del modelo")
    timestamp: str = Field(..., description="Timestamp de la predicción")

class BatchPredictionRequest(BaseModel):
    """Request para predicción en batch"""
    houses: List[HouseFeatures]

class ModelInfo(BaseModel):
    """Información del modelo"""
    model_name: str
    r2_score: float
    mae: float
    rmse: float
    training_date: str
    features: List[str]

class HealthResponse(BaseModel):
    """Respuesta del health check"""
    status: str
    model_loaded: bool
    timestamp: str

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """Endpoint raíz"""
    return {
        "message": "🏠 California House Price Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info"
    }

@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check de la API"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    """Obtener información del modelo"""
    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    return {
        "model_name": metadata['model_name'],
        "r2_score": metadata['metrics']['r2'],
        "mae": metadata['metrics']['mae'],
        "rmse": metadata['metrics']['rmse'],
        "training_date": metadata['training_date'],
        "features": metadata['features']
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_price(house: HouseFeatures):
    """
    Predecir precio de una casa
    
    Recibe las características de una casa y retorna el precio estimado
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503, 
            detail="Modelo no disponible. Ejecuta train_model.py primero"
        )
    
    try:
        # Convertir a DataFrame
        input_data = pd.DataFrame([house.dict()])
        
        # Asegurar orden correcto de columnas
        input_data = input_data[metadata['features']]
        
        # Escalar
        input_scaled = scaler.transform(input_data)
        
        # Predecir
        prediction = model.predict(input_scaled)[0]
        price_usd = float(prediction * 100000)
        
        # Calcular intervalo de confianza (basado en RMSE)
        rmse_usd = metadata['metrics']['rmse'] * 100000
        lower_bound = price_usd - rmse_usd
        upper_bound = price_usd + rmse_usd
        
        return {
            "success": True,
            "price_usd": round(price_usd, 2),
            "price_formatted": f"${price_usd:,.2f}",
            "confidence_interval": {
                "lower": round(lower_bound, 2),
                "upper": round(upper_bound, 2),
                "lower_formatted": f"${lower_bound:,.2f}",
                "upper_formatted": f"${upper_bound:,.2f}"
            },
            "model_info": {
                "model_name": metadata['model_name'],
                "r2_score": metadata['metrics']['r2'],
                "mae_usd": metadata['metrics']['mae'] * 100000
            },
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")

@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predicción en batch (múltiples casas)
    
    Permite predecir precios para múltiples casas de una vez
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        results = []
        
        for house in request.houses:
            input_data = pd.DataFrame([house.dict()])
            input_data = input_data[metadata['features']]
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            price_usd = float(prediction * 100000)
            
            results.append({
                "input": house.dict(),
                "price_usd": round(price_usd, 2),
                "price_formatted": f"${price_usd:,.2f}"
            })
        
        return {
            "success": True,
            "count": len(results),
            "predictions": results,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción batch: {str(e)}")

@app.get("/predict/example", tags=["Prediction"])
async def predict_example():
    """
    Ejemplo de predicción con datos predefinidos (San Francisco)
    """
    example_house = HouseFeatures(
        MedInc=8.0,
        HouseAge=25,
        AveRooms=6.5,
        AveBedrms=3.0,
        Population=1200,
        AveOccup=2.5,
        Latitude=37.77,
        Longitude=-122.42
    )
    
    return await predict_price(example_house)

@app.get("/cities/presets", tags=["Utilities"])
async def get_city_presets():
    """
    Obtener coordenadas de ciudades predefinidas
    """
    return {
        "cities": {
            "San Francisco": {"latitude": 37.77, "longitude": -122.42},
            "Los Angeles": {"latitude": 34.05, "longitude": -118.24},
            "San Diego": {"latitude": 32.72, "longitude": -117.16},
            "Sacramento": {"latitude": 38.58, "longitude": -121.49},
            "San Jose": {"latitude": 37.34, "longitude": -121.89},
            "Oakland": {"latitude": 37.80, "longitude": -122.27},
            "Fresno": {"latitude": 36.74, "longitude": -119.78},
            "Long Beach": {"latitude": 33.77, "longitude": -118.19},
            "Santa Barbara": {"latitude": 34.42, "longitude": -119.70},
            "Monterey": {"latitude": 36.60, "longitude": -121.89}
        }
    }

@app.get("/statistics", tags=["Analytics"])
async def get_statistics():
    """
    Estadísticas del dataset de California Housing
    """
    from sklearn.datasets import fetch_california_housing
    
    try:
        california = fetch_california_housing()
        df = pd.DataFrame(california.data, columns=california.feature_names)
        df['PRICE'] = california.target * 100000
        
        stats = {
            "total_records": len(df),
            "price_statistics": {
                "mean": float(df['PRICE'].mean()),
                "median": float(df['PRICE'].median()),
                "min": float(df['PRICE'].min()),
                "max": float(df['PRICE'].max()),
                "std": float(df['PRICE'].std())
            },
            "feature_ranges": {
                feature: {
                    "min": float(df[feature].min()),
                    "max": float(df[feature].max()),
                    "mean": float(df[feature].mean())
                }
                for feature in california.feature_names
            }
        }
        
        return stats
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al obtener estadísticas: {str(e)}")

# ============================================================================
# DOCUMENTACIÓN ADICIONAL
# ============================================================================

@app.get("/docs/integration", tags=["Documentation"])
async def integration_guide():
    """
    Guía de integración con Laravel/Moonshine
    """
    return {
        "title": "Guía de Integración con Laravel",
        "base_url": "http://localhost:8000",
        "endpoints": {
            "predict": {
                "method": "POST",
                "url": "/predict",
                "description": "Predecir precio de una casa",
                "example_curl": """
                curl -X POST "http://localhost:8000/predict" \\
                -H "Content-Type: application/json" \\
                -d '{
                    "MedInc": 3.5,
                    "HouseAge": 20,
                    "AveRooms": 5.0,
                    "AveBedrms": 2.0,
                    "Population": 1500,
                    "AveOccup": 3.0,
                    "Latitude": 37.77,
                    "Longitude": -122.42
                }'
                """,
                "example_php": """
                $response = Http::post('http://localhost:8000/predict', [
                    'MedInc' => 3.5,
                    'HouseAge' => 20,
                    'AveRooms' => 5.0,
                    'AveBedrms' => 2.0,
                    'Population' => 1500,
                    'AveOccup' => 3.0,
                    'Latitude' => 37.77,
                    'Longitude' => -122.42
                ]);
                
                $data = $response->json();
                $price = $data['price_usd'];
                """
            },
            "batch_predict": {
                "method": "POST",
                "url": "/predict/batch",
                "description": "Predicción múltiple"
            },
            "model_info": {
                "method": "GET",
                "url": "/model/info",
                "description": "Información del modelo"
            }
        },
        "laravel_controller_example": """
        <?php
        
        namespace App\\Http\\Controllers;
        
        use Illuminate\\Http\\Request;
        use Illuminate\\Support\\Facades\\Http;
        
        class HousePriceController extends Controller
        {
            public function predict(Request $request)
            {
                $validated = $request->validate([
                    'MedInc' => 'required|numeric|min:0.5|max:15',
                    'HouseAge' => 'required|numeric|min:1|max:52',
                    'AveRooms' => 'required|numeric|min:1|max:15',
                    'AveBedrms' => 'required|numeric|min:0.5|max:8',
                    'Population' => 'required|numeric|min:1|max:50000',
                    'AveOccup' => 'required|numeric|min:1|max:10',
                    'Latitude' => 'required|numeric|min:32|max:42',
                    'Longitude' => 'required|numeric|min:-125|max:-114',
                ]);
                
                $response = Http::post('http://localhost:8000/predict', $validated);
                
                if ($response->successful()) {
                    return response()->json($response->json());
                }
                
                return response()->json(['error' => 'Error en predicción'], 500);
            }
        }
        """
    }

# ============================================================================
# EJECUTAR LA APLICACIÓN
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 Iniciando California House Price Predictor API")
    print("=" * 70)
    print(f"📡 Documentación: http://localhost:8000/docs")
    print(f"📖 ReDoc: http://localhost:8000/redoc")
    print(f"🏥 Health Check: http://localhost:8000/health")
    print("=" * 70)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )