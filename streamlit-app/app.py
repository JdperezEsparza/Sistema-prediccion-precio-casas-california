"""
🏠 PREDICTOR DE PRECIOS DE CASAS EN CALIFORNIA
==============================================
Aplicación Streamlit para predicción de precios
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Configuración de la página
st.set_page_config(
    page_title="🏠 Predictor de Precios - California",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        padding: 0.5rem;
        border-radius: 5px;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Cargar modelo y metadata
@st.cache_resource
def load_model():
    """Carga el modelo, scaler y metadata"""
    try:
        model = joblib.load('../data/models/california_housing_model.pkl')
        scaler = joblib.load('../data/models/scaler.pkl')
        metadata = joblib.load('../data/models/model_metadata.pkl')
        return model, scaler, metadata
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo: {e}")
        st.info("💡 Asegúrate de ejecutar primero: python train_model.py")
        st.stop()

model, scaler, metadata = load_model()

# Header
st.title("🏠 Predictor de Precios de Casas en California")
st.markdown(f"""
    <div style='background-color: #f0f2f6; padding: 1rem; border-radius: 5px; margin-bottom: 2rem;'>
        <b>🤖 Modelo:</b> {metadata['model_name']} | 
        <b>📊 R² Score:</b> {metadata['metrics']['r2']:.4f} | 
        <b>📅 Entrenado:</b> {metadata['training_date']}
    </div>
""", unsafe_allow_html=True)

# Sidebar - Información del modelo
with st.sidebar:
    st.header("ℹ️ Información del Modelo")
    
    st.subheader("📊 Métricas de Rendimiento")
    st.metric("R² Score", f"{metadata['metrics']['r2']:.4f}")
    st.metric("MAE", f"${metadata['metrics']['mae']*100000:,.2f}")
    st.metric("RMSE", f"${metadata['metrics']['rmse']*100000:,.2f}")
    
    st.divider()
    
    st.subheader("📈 Comparación de Modelos")
    comparison_df = pd.DataFrame(metadata['all_results']).T
    comparison_df['R²'] = comparison_df['r2'].apply(lambda x: f"{x:.4f}")
    comparison_df['MAE'] = comparison_df['mae'].apply(lambda x: f"${x*100000:,.0f}")
    st.dataframe(comparison_df[['R²', 'MAE']], use_container_width=True)
    
    st.divider()
    
    st.subheader("📚 Acerca de")
    st.markdown("""
        Esta aplicación predice el **precio medio de casas** 
        en California basándose en:
        - 📍 Ubicación geográfica
        - 🏘️ Características del área
        - 👥 Datos demográficos
        - 🏠 Características de la vivienda
    """)

# Tabs principales
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Predicción", 
    "📊 Análisis Exploratorio", 
    "🗺️ Mapa de Precios",
    "📖 Guía de Uso"
])

# TAB 1: PREDICCIÓN
with tab1:
    st.header("🎯 Realizar Predicción")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📍 Ubicación")
        
        # Presets de ciudades conocidas
        city_presets = {
            "Seleccionar...": None,
            "San Francisco": {"Latitude": 37.77, "Longitude": -122.42},
            "Los Angeles": {"Latitude": 34.05, "Longitude": -118.24},
            "San Diego": {"Latitude": 32.72, "Longitude": -117.16},
            "Sacramento": {"Latitude": 38.58, "Longitude": -121.49},
            "San Jose": {"Latitude": 37.34, "Longitude": -121.89}
        }
        
        selected_city = st.selectbox("🌆 Ciudad (opcional)", list(city_presets.keys()))
        
        if selected_city != "Seleccionar...":
            preset = city_presets[selected_city]
            latitude = st.number_input("Latitud", value=preset["Latitude"], 
                                      min_value=32.0, max_value=42.0, step=0.01)
            longitude = st.number_input("Longitud", value=preset["Longitude"],
                                       min_value=-125.0, max_value=-114.0, step=0.01)
        else:
            latitude = st.number_input("Latitud", value=37.0, 
                                      min_value=32.0, max_value=42.0, step=0.01,
                                      help="Entre 32 y 42")
            longitude = st.number_input("Longitud", value=-120.0,
                                       min_value=-125.0, max_value=-114.0, step=0.01,
                                       help="Entre -125 y -114")
        
        st.subheader("💰 Economía del Área")
        med_inc = st.slider("Ingreso Medio (x$10,000)", 
                           min_value=0.5, max_value=15.0, value=3.5, step=0.1,
                           help="Ejemplo: 3.5 = $35,000 de ingreso medio")
        
        st.subheader("👥 Demografía")
        population = st.number_input("Población del Área", 
                                    min_value=1, max_value=50000, value=1500, step=100)
        ave_occup = st.slider("Ocupantes por Vivienda", 
                             min_value=1.0, max_value=10.0, value=3.0, step=0.1)
    
    with col2:
        st.subheader("🏠 Características de la Vivienda")
        
        house_age = st.slider("Edad Media de las Casas (años)", 
                             min_value=1, max_value=52, value=20, step=1)
        
        ave_rooms = st.slider("Promedio de Habitaciones", 
                             min_value=1.0, max_value=15.0, value=5.0, step=0.1)
        
        ave_bedrms = st.slider("Promedio de Dormitorios", 
                              min_value=0.5, max_value=8.0, value=2.0, step=0.1)
        
        st.info(f"""
        📊 **Resumen de tu búsqueda:**
        - 📍 Ubicación: ({latitude}, {longitude})
        - 💵 Ingreso del área: ${med_inc*10000:,.0f}
        - 🏠 Habitaciones: {ave_rooms:.1f}
        - 🛏️ Dormitorios: {ave_bedrms:.1f}
        - 👥 Población: {population:,}
        """)
    
    # Botón de predicción
    if st.button("🔮 PREDECIR PRECIO", use_container_width=True):
        # Crear dataframe con los datos de entrada
        input_data = pd.DataFrame({
            'MedInc': [med_inc],
            'HouseAge': [house_age],
            'AveRooms': [ave_rooms],
            'AveBedrms': [ave_bedrms],
            'Population': [population],
            'AveOccup': [ave_occup],
            'Latitude': [latitude],
            'Longitude': [longitude]
        })
        
        # Escalar los datos
        input_scaled = scaler.transform(input_data)
        
        # Hacer predicción
        prediction = model.predict(input_scaled)[0]
        price_usd = prediction * 100000
        
        # Mostrar resultado
        st.markdown(f"""
            <div class='prediction-box'>
                <h1>💰 ${price_usd:,.2f}</h1>
                <h3>Precio Estimado de la Casa</h3>
                <p style='font-size: 0.9em; opacity: 0.9;'>
                    Basado en {metadata['model_name']} con R² = {metadata['metrics']['r2']:.4f}
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Rango de confianza (simulado con ±10% del RMSE)
        rmse_usd = metadata['metrics']['rmse'] * 100000
        lower_bound = price_usd - rmse_usd
        upper_bound = price_usd + rmse_usd
        
        col1, col2, col3 = st.columns(3)
        col1.metric("🔻 Mínimo Estimado", f"${lower_bound:,.2f}")
        col2.metric("🎯 Predicción", f"${price_usd:,.2f}")
        col3.metric("🔺 Máximo Estimado", f"${upper_bound:,.2f}")
        
        st.info("💡 **Nota:** Este rango representa la incertidumbre del modelo basada en el RMSE.")
        
        # Guardar predicción
        if 'predictions' not in st.session_state:
            st.session_state.predictions = []
        
        st.session_state.predictions.append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'price': price_usd,
            'latitude': latitude,
            'longitude': longitude,
            'med_inc': med_inc
        })

# TAB 2: ANÁLISIS EXPLORATORIO
with tab2:
    st.header("📊 Análisis Exploratorio de Datos")
    
    # Cargar datos originales
    from sklearn.datasets import fetch_california_housing
    california = fetch_california_housing()
    df_full = pd.DataFrame(california.data, columns=california.feature_names)
    df_full['PRICE'] = california.target * 100000  # Convertir a USD
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Distribución de Precios")
        fig = px.histogram(df_full, x='PRICE', nbins=50,
                          labels={'PRICE': 'Precio (USD)'},
                          title='Distribución de Precios de Casas')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("🔗 Correlación: Ingreso vs Precio")
        fig = px.scatter(df_full.sample(2000), x='MedInc', y='PRICE',
                        labels={'MedInc': 'Ingreso Medio (x$10k)', 'PRICE': 'Precio (USD)'},
                        title='Relación Ingreso-Precio',
                        trendline='ols')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Estadísticas Descriptivas")
        stats_df = df_full[['MedInc', 'HouseAge', 'AveRooms', 'PRICE']].describe()
        st.dataframe(stats_df.style.format("{:.2f}"), use_container_width=True)
        
        st.subheader("🏠 Habitaciones vs Precio")
        fig = px.scatter(df_full.sample(2000), x='AveRooms', y='PRICE',
                        labels={'AveRooms': 'Promedio de Habitaciones', 'PRICE': 'Precio (USD)'},
                        title='Habitaciones vs Precio',
                        trendline='ols')
        st.plotly_chart(fig, use_container_width=True)
    
    # Matriz de correlación
    st.subheader("🔥 Matriz de Correlación")
    corr_matrix = df_full.corr()
    fig = px.imshow(corr_matrix, 
                    text_auto='.2f',
                    aspect='auto',
                    color_continuous_scale='RdBu_r',
                    title='Correlación entre Variables')
    st.plotly_chart(fig, use_container_width=True)

# TAB 3: MAPA DE PRECIOS
with tab3:
    st.header("🗺️ Mapa Interactivo de Precios")
    
    # Cargar datos para el mapa
    df_map = df_full.sample(5000)  # Muestra para mejor rendimiento
    
    fig = px.scatter_mapbox(
        df_map,
        lat='Latitude',
        lon='Longitude',
        color='PRICE',
        size='PRICE',
        hover_data={'MedInc': ':.2f', 'HouseAge': True, 'PRICE': ':,.0f'},
        color_continuous_scale='Viridis',
        zoom=5,
        height=600,
        title='Distribución Geográfica de Precios en California'
    )
    
    fig.update_layout(mapbox_style="open-street-map")
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    🗺️ **Observaciones del Mapa:**
    - Las áreas costeras (especialmente Bay Area y LA) tienen precios más altos
    - La proximidad al océano influye significativamente en el precio
    - Sacramento y áreas centrales tienen precios más moderados
    """)
    
    # Mostrar predicciones recientes
    if 'predictions' in st.session_state and len(st.session_state.predictions) > 0:
        st.subheader("📍 Tus Predicciones Recientes")
        predictions_df = pd.DataFrame(st.session_state.predictions)
        
        fig_pred = px.scatter_mapbox(
            predictions_df,
            lat='latitude',
            lon='longitude',
            color='price',
            size='price',
            hover_data={'price': ':,.0f', 'med_inc': ':.1f'},
            color_continuous_scale='Reds',
            zoom=5,
            height=400,
            title='Ubicaciones de tus Predicciones'
        )
        fig_pred.update_layout(mapbox_style="open-street-map")
        st.plotly_chart(fig_pred, use_container_width=True)

# TAB 4: GUÍA DE USO
with tab4:
    st.header("📖 Guía de Uso")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Cómo usar esta aplicación")
        st.markdown("""
        1. **Selecciona una ubicación**
           - Elige una ciudad predefinida o ingresa coordenadas manualmente
           - California va de latitud 32-42 y longitud -125 a -114
        
        2. **Configura las características**
           - Ingreso medio del área
           - Edad de las casas
           - Número de habitaciones y dormitorios
           - Datos demográficos
        
        3. **Obtén la predicción**
           - Haz clic en "PREDECIR PRECIO"
           - El modelo calculará el precio estimado
           - Verás un rango de confianza
        
        4. **Explora los datos**
           - Revisa el análisis exploratorio
           - Visualiza el mapa de precios
           - Compara diferentes ubicaciones
        """)
    
    with col2:
        st.subheader("💡 Tips para mejores predicciones")
        st.markdown("""
        - **Ubicación es clave:** Las áreas costeras son más caras
        - **Ingreso medio:** Correlaciona fuertemente con el precio
        - **Habitaciones:** Más habitaciones = precio más alto (generalmente)
        - **Edad:** Las casas muy nuevas o muy antiguas pueden tener precios especiales
        - **Ocupación:** Áreas menos densas suelen ser más caras
        """)
        
        st.subheader("📊 Sobre el Modelo")
        st.markdown(f"""
        - **Algoritmo:** {metadata['model_name']}
        - **Precisión (R²):** {metadata['metrics']['r2']:.2%}
        - **Error Promedio:** ${metadata['metrics']['mae']*100000:,.0f}
        - **Dataset:** California Housing (20,640 registros)
        - **Última actualización:** {metadata['training_date']}
        """)
    
    st.divider()
    
    st.subheader("❓ Preguntas Frecuentes")
    
    with st.expander("¿Qué tan preciso es el modelo?"):
        st.write(f"""
        El modelo tiene un R² de {metadata['metrics']['r2']:.4f}, lo que significa que 
        explica aproximadamente el {metadata['metrics']['r2']*100:.1f}% de la variabilidad 
        en los precios. El error promedio es de ${metadata['metrics']['mae']*100000:,.0f}.
        """)
    
    with st.expander("¿Qué significa 'Ingreso Medio x$10,000'?"):
        st.write("""
        Es el ingreso medio del bloque censal en decenas de miles de dólares. 
        Por ejemplo, un valor de 3.5 significa $35,000 de ingreso anual medio.
        """)
    
    with st.expander("¿Por qué los precios están en $100,000s?"):
        st.write("""
        El dataset original de California Housing expresa los precios en unidades 
        de $100,000. Esta aplicación los convierte automáticamente a dólares completos 
        para facilitar la lectura.
        """)
    
    with st.expander("¿Puedo confiar en estas predicciones?"):
        st.write("""
        Estas predicciones son estimaciones basadas en datos históricos. 
        Deberían usarse como referencia, no como valuaciones oficiales. 
        Factores como renovaciones, condición específica de la propiedad, 
        y condiciones actuales del mercado no están reflejados en el modelo.
        """)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        🏠 California House Price Predictor | 
        Powered by Scikit-learn & Streamlit | 
        🤖 Modelo: {model_name} (R² = {r2:.4f})
    </div>
""".format(model_name=metadata['model_name'], r2=metadata['metrics']['r2']), 
unsafe_allow_html=True)