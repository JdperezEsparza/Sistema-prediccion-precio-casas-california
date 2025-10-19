"""
🏠 PREDICCIÓN DE PRECIOS DE CASAS EN CALIFORNIA
================================================
Metodología CRISP-DM implementada

Autor: Tu nombre
Fecha: 2025
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Configuración
np.random.seed(42)
sns.set_style("whitegrid")

print("=" * 70)
print("🏠 PREDICCIÓN DE PRECIOS DE CASAS EN CALIFORNIA")
print("=" * 70)

# =============================================================================
# 1. BUSINESS UNDERSTANDING (Entendimiento del Negocio)
# =============================================================================
print("\n📊 FASE 1: ENTENDIMIENTO DEL NEGOCIO")
print("-" * 70)
print("Objetivo: Predecir el precio medio de las casas en California")
print("Métrica de éxito: R² > 0.75 y MAE < $30,000")
print("Uso: Ayudar a compradores e inversores a estimar precios")

# =============================================================================
# 2. DATA UNDERSTANDING (Entendimiento de los Datos)
# =============================================================================
print("\n📊 FASE 2: ENTENDIMIENTO DE LOS DATOS")
print("-" * 70)

# Cargar datos
print("Cargando dataset de California Housing...")
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['PRICE'] = california.target

print(f"\n✅ Datos cargados exitosamente!")
print(f"   - Registros: {len(df):,}")
print(f"   - Features: {len(california.feature_names)}")

# Información de las features
print("\n📋 DESCRIPCIÓN DE LAS VARIABLES:")
print("-" * 70)
feature_descriptions = {
    'MedInc': 'Ingreso medio del área (en $10,000)',
    'HouseAge': 'Edad media de las casas en el área',
    'AveRooms': 'Promedio de habitaciones por vivienda',
    'AveBedrms': 'Promedio de dormitorios por vivienda',
    'Population': 'Población del área',
    'AveOccup': 'Promedio de ocupantes por vivienda',
    'Latitude': 'Latitud del área',
    'Longitude': 'Longitud del área',
    'PRICE': '💰 Precio medio de la casa (en $100,000)'
}

for feature, description in feature_descriptions.items():
    print(f"   • {feature:12s}: {description}")

# Estadísticas descriptivas
print("\n📊 ESTADÍSTICAS DESCRIPTIVAS:")
print(df.describe().round(2))

# Verificar valores nulos
print(f"\n🔍 Valores nulos: {df.isnull().sum().sum()}")

# =============================================================================
# 3. DATA PREPARATION (Preparación de los Datos)
# =============================================================================
print("\n📊 FASE 3: PREPARACIÓN DE LOS DATOS")
print("-" * 70)

# Separar features y target
X = df.drop('PRICE', axis=1)
y = df['PRICE']

# Dividir en train y test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Datos divididos:")
print(f"   - Entrenamiento: {len(X_train):,} registros")
print(f"   - Prueba: {len(X_test):,} registros")

# Escalar features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✅ Features normalizadas con StandardScaler")

# =============================================================================
# 4. MODELING (Modelado)
# =============================================================================
print("\n📊 FASE 4: MODELADO")
print("-" * 70)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}

print("🔄 Entrenando modelos...\n")

for name, model in models.items():
    print(f"   Entrenando {name}...")
    
    # Entrenar
    model.fit(X_train_scaled, y_train)
    
    # Predecir
    y_pred = model.predict(X_test_scaled)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Validación cruzada
    cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                 cv=5, scoring='r2')
    
    results[name] = {
        'model': model,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

# =============================================================================
# 5. EVALUATION (Evaluación)
# =============================================================================
print("\n📊 FASE 5: EVALUACIÓN")
print("-" * 70)
print("\n📈 RESULTADOS DE LOS MODELOS:")
print("-" * 70)

for name, metrics in results.items():
    print(f"\n🤖 {name}")
    print(f"   MAE:  ${metrics['mae']*100000:,.2f}")
    print(f"   RMSE: ${metrics['rmse']*100000:,.2f}")
    print(f"   R²:   {metrics['r2']:.4f}")
    print(f"   CV R² (mean ± std): {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")

# Seleccionar mejor modelo
best_model_name = max(results, key=lambda x: results[x]['r2'])
best_model = results[best_model_name]['model']

print(f"\n🏆 MEJOR MODELO: {best_model_name}")
print(f"   R² = {results[best_model_name]['r2']:.4f}")

# =============================================================================
# 6. DEPLOYMENT (Despliegue)
# =============================================================================
print("\n📊 FASE 6: DESPLIEGUE")
print("-" * 70)

# Crear carpeta para modelos
os.makedirs('data/models', exist_ok=True)

# Guardar modelo y scaler
model_path = 'data/models/california_housing_model.pkl'
scaler_path = 'data/models/scaler.pkl'
metadata_path = 'data/models/model_metadata.pkl'

joblib.dump(best_model, model_path)
joblib.dump(scaler, scaler_path)

# Guardar metadata
metadata = {
    'model_name': best_model_name,
    'features': list(X.columns),
    'feature_descriptions': feature_descriptions,
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'metrics': {
        'mae': results[best_model_name]['mae'],
        'rmse': results[best_model_name]['rmse'],
        'r2': results[best_model_name]['r2']
    },
    'all_results': {name: {k: v for k, v in metrics.items() if k != 'model'} 
                    for name, metrics in results.items()}
}

joblib.dump(metadata, metadata_path)

print(f"\n✅ Modelo guardado en: {model_path}")
print(f"✅ Scaler guardado en: {scaler_path}")
print(f"✅ Metadata guardada en: {metadata_path}")

# Feature importance (si es Random Forest o Gradient Boosting)
if hasattr(best_model, 'feature_importances_'):
    print("\n📊 IMPORTANCIA DE LAS FEATURES:")
    print("-" * 70)
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    for idx, row in importance_df.iterrows():
        print(f"   {row['Feature']:12s}: {'█' * int(row['Importance'] * 100)} {row['Importance']:.4f}")

print("\n" + "=" * 70)
print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
print("=" * 70)
print(f"\n💡 Ahora puedes ejecutar la aplicación Streamlit:")
print(f"   streamlit run streamlit-app/app.py")
print("=" * 70)