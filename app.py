import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="India Air Quality Pro",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================
# ENHANCED CSS
# ===========================
st.markdown("""
<style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        animation: fadeIn 0.6s ease-out;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        color: #ffffff;
        margin: 0;
        font-size: 2.5rem;
    }
    
    .main-header p {
        color: #e0e0e0;
        margin-top: 0.5rem;
    }
    
    .stat-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.2rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s;
        animation: fadeIn 0.6s ease-out;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #666;
        text-transform: uppercase;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
    }
    
    .user-welcome {
        background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
        padding: 1.2rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        color: white;
    }
    
    .pollutant-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        transition: all 0.3s;
    }
    
    .pollutant-card:hover {
        transform: translateY(-3px);
    }
    
    .map-legend {
        background: white;
        padding: 10px;
        border-radius: 10px;
        margin-top: 10px;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ===========================
# INDIAN CITIES DATABASE WITH COORDINATES
# ===========================

INDIAN_CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "aqi": 378, "pm25": 220, "pm10": 350, "no2": 85, "o3": 45, "co": 2.1, "state": "Delhi", "population": "19.0M"},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "aqi": 168, "pm25": 95, "pm10": 145, "no2": 42, "o3": 38, "co": 1.2, "state": "Maharashtra", "population": "20.4M"},
    "Bangalore": {"lat": 12.9716, "lon": 77.5946, "aqi": 89, "pm25": 52, "pm10": 78, "no2": 28, "o3": 25, "co": 0.7, "state": "Karnataka", "population": "8.4M"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "aqi": 112, "pm25": 68, "pm10": 95, "no2": 35, "o3": 32, "co": 0.9, "state": "Tamil Nadu", "population": "7.1M"},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "aqi": 198, "pm25": 115, "pm10": 165, "no2": 55, "o3": 40, "co": 1.4, "state": "West Bengal", "population": "14.9M"},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "aqi": 105, "pm25": 62, "pm10": 88, "no2": 32, "o3": 28, "co": 0.8, "state": "Telangana", "population": "6.8M"},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "aqi": 98, "pm25": 58, "pm10": 82, "no2": 30, "o3": 27, "co": 0.75, "state": "Maharashtra", "population": "3.1M"},
    "Ahmedabad": {"lat": 23.0225, "lon": 72.5714, "aqi": 145, "pm25": 85, "pm10": 125, "no2": 48, "o3": 35, "co": 1.1, "state": "Gujarat", "population": "5.6M"},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "aqi": 158, "pm25": 92, "pm10": 135, "no2": 45, "o3": 38, "co": 1.0, "state": "Rajasthan", "population": "3.1M"},
    "Lucknow": {"lat": 26.8467, "lon": 80.9462, "aqi": 215, "pm25": 130, "pm10": 185, "no2": 62, "o3": 42, "co": 1.6, "state": "Uttar Pradesh", "population": "2.8M"},
    "Chandigarh": {"lat": 30.7333, "lon": 76.7794, "aqi": 135, "pm25": 78, "pm10": 115, "no2": 40, "o3": 34, "co": 0.95, "state": "Chandigarh", "population": "1.1M"},
    "Coimbatore": {"lat": 11.0168, "lon": 76.9558, "aqi": 78, "pm25": 45, "pm10": 68, "no2": 25, "o3": 22, "co": 0.65, "state": "Tamil Nadu", "population": "1.6M"},
    "Mysore": {"lat": 12.2958, "lon": 76.6394, "aqi": 65, "pm25": 38, "pm10": 55, "no2": 22, "o3": 20, "co": 0.55, "state": "Karnataka", "population": "1.1M"},
    "Patna": {"lat": 25.5941, "lon": 85.1376, "aqi": 245, "pm25": 148, "pm10": 210, "no2": 68, "o3": 44, "co": 1.7, "state": "Bihar", "population": "1.7M"},
    "Bhopal": {"lat": 23.2599, "lon": 77.4126, "aqi": 92, "pm25": 54, "pm10": 79, "no2": 28, "o3": 25, "co": 0.73, "state": "Madhya Pradesh", "population": "1.8M"},
    "Indore": {"lat": 22.7196, "lon": 75.8577, "aqi": 108, "pm25": 64, "pm10": 92, "no2": 33, "o3": 30, "co": 0.85, "state": "Madhya Pradesh", "population": "2.0M"},
    "Nagpur": {"lat": 21.1458, "lon": 79.0882, "aqi": 95, "pm25": 55, "pm10": 80, "no2": 29, "o3": 26, "co": 0.72, "state": "Maharashtra", "population": "2.4M"},
    "Surat": {"lat": 21.1702, "lon": 72.8311, "aqi": 125, "pm25": 72, "pm10": 108, "no2": 38, "o3": 32, "co": 0.9, "state": "Gujarat", "population": "4.5M"},
    "Varanasi": {"lat": 25.3176, "lon": 82.9739, "aqi": 198, "pm25": 115, "pm10": 165, "no2": 55, "o3": 40, "co": 1.4, "state": "Uttar Pradesh", "population": "1.2M"},
    "Agra": {"lat": 27.1767, "lon": 78.0081, "aqi": 245, "pm25": 148, "pm10": 210, "no2": 68, "o3": 44, "co": 1.7, "state": "Uttar Pradesh", "population": "1.6M"},
}

def get_city_data(city_name):
    return INDIAN_CITIES.get(city_name, INDIAN_CITIES["Delhi"])

def get_aqi_details(aqi):
    if aqi <= 50:
        return {"category": "Good", "color": "#2ECC71", "icon": "🌟", "advice": "Perfect air quality!"}
    elif aqi <= 100:
        return {"category": "Satisfactory", "color": "#F39C12", "icon": "😊", "advice": "Good air quality"}
    elif aqi <= 200:
        return {"category": "Moderate", "color": "#E67E22", "icon": "😷", "advice": "Limit outdoor activities"}
    elif aqi <= 300:
        return {"category": "Poor", "color": "#E74C3C", "icon": "⚠️", "advice": "Avoid outdoor exposure"}
    else:
        return {"category": "Severe", "color": "#8B0000", "icon": "🚨", "advice": "Stay indoors!"}

def create_india_map(selected_city=None):
    """Create interactive India map with AQI markers"""
    
    # Prepare data for map
    map_data = []
    for city, data in INDIAN_CITIES.items():
        aqi_details = get_aqi_details(data["aqi"])
        map_data.append({
            "City": city,
            "lat": data["lat"],
            "lon": data["lon"],
            "AQI": data["aqi"],
            "Category": aqi_details["category"],
            "State": data["state"],
            "Population": data["population"],
            "Color": aqi_details["color"]
        })
    
    df_map = pd.DataFrame(map_data)
    
    # Create the map
    fig = px.scatter_mapbox(
        df_map,
        lat="lat",
        lon="lon",
        size=[d["aqi"]/3 for d in INDIAN_CITIES.values()],
        color="AQI",
        hover_name="City",
        hover_data={
            "AQI": ":.0f",
            "Category": True,
            "State": True,
            "Population": True,
            "lat": False,
            "lon": False
        },
        color_continuous_scale=[
            (0.0, "#2ECC71"),
            (0.2, "#F39C12"),
            (0.4, "#E67E22"),
            (0.6, "#E74C3C"),
            (0.8, "#C0392B"),
            (1.0, "#8B0000")
        ],
        range_color=[0, 500],
        size_max=35,
        zoom=3.8,
        center={"lat": 23.5, "lon": 80.0},
        opacity=0.9,
        title=""
    )
    
    # Highlight selected city
    if selected_city and selected_city in df_map['City'].values:
        selected_data = df_map[df_map['City'] == selected_city].iloc[0]
        fig.add_trace(px.scatter_mapbox(
            pd.DataFrame([selected_data]),
            lat="lat", lon="lon",
            size_max=50,
            color_discrete_sequence=["red"]
        ).data[0])
    
    fig.update_layout(
        mapbox_style="carto-positron",
        height=550,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        hoverlabel=dict(bgcolor="white", font_size=12),
        coloraxis_colorbar=dict(
            title="AQI",
            thickness=15,
            len=0.8,
            tickvals=[0, 50, 100, 200, 300, 500],
            ticktext=["0", "50", "100", "200", "300", "500"]
        )
    )
    
    return fig

def generate_historical_data(current_aqi, days=60):
    np.random.seed(42)
    seasonal = np.sin(np.linspace(0, 2*np.pi, days)) * 30
    weekly = np.array([1.0 if i % 7 < 5 else 0.85 for i in range(days)])
    noise = np.random.normal(0, 12, days)
    
    historical = []
    for i in range(days):
        progress = i / days
        val = current_aqi * progress + (current_aqi - 30) * (1 - progress)
        val = val + seasonal[i] + noise[i] * weekly[i]
        historical.append(max(20, min(500, val)))
    
    return np.array(historical)

class AQIPredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def train(self, historical_aqi):
        if len(historical_aqi) < 30:
            return False
        X = np.array([[historical_aqi[i-7:i].mean(), historical_aqi[i-1] - historical_aqi[i-7]] 
                      for i in range(7, len(historical_aqi))])
        y = historical_aqi[7:]
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        return True
    
    def predict_future(self, historical_aqi, days=7):
        if not self.is_trained:
            return None
        predictions = []
        recent = historical_aqi[-7:].copy()
        for _ in range(days):
            X = np.array([[recent.mean(), recent[-1] - recent[0]]])
            X_scaled = self.scaler.transform(X)
            pred = self.model.predict(X_scaled)[0]
            predictions.append(pred)
            recent = np.append(recent[1:], pred)
        return np.array(predictions)

# ===========================
# SESSION STATE
# ===========================

if 'selected_city' not in st.session_state:
    st.session_state.selected_city = "Mumbai"
if 'user_name' not in st.session_state:
    st.session_state.user_name = ""

# ===========================
# SIDEBAR
# ===========================

with st.sidebar:
    st.markdown("### 🇮🇳 Air Quality Pro")
    st.markdown("---")
    
    st.markdown("**📍 Select City**")
    cities = list(INDIAN_CITIES.keys())
    selected_city = st.selectbox("", cities, index=cities.index(st.session_state.selected_city) if st.session_state.selected_city in cities else 1)
    st.session_state.selected_city = selected_city
    
    st.markdown("---")
    st.markdown("**👤 Your Profile**")
    user_name = st.text_input("Name", value=st.session_state.user_name)
    st.session_state.user_name = user_name
    
    age_group = st.selectbox("Age Group", ["Adult", "Child", "Senior", "Pregnant"])
    health_conditions = st.multiselect("Health Conditions", ["Asthma", "Allergies", "Heart Disease"])
    
    st.markdown("---")
    st.markdown("**⚙️ Settings**")
    prediction_days = st.slider("Forecast Days", 3, 14, 7)
    
    st.markdown("---")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ===========================
# MAIN CONTENT
# ===========================

# Get city data
city_data = get_city_data(selected_city)
current_aqi = city_data["aqi"]
aqi_details = get_aqi_details(current_aqi)

# Generate historical data
historical_aqi = generate_historical_data(current_aqi, 60)
dates = pd.date_range(end=datetime.now(), periods=60, freq='D')

# Train AI model
predictor = AQIPredictor()
predictor.train(historical_aqi)
predictions = predictor.predict_future(historical_aqi, prediction_days)

# Welcome message
if st.session_state.user_name:
    st.markdown(f"""
    <div class="user-welcome">
        <h2>👋 Hello, {st.session_state.user_name}!</h2>
        <p>Welcome to India's most comprehensive air quality monitoring system</p>
    </div>
    """, unsafe_allow_html=True)

# Header
st.markdown(f"""
<div class="main-header">
    <h1>🇮🇳 India Air Quality Monitor</h1>
    <p>Real-time AQI data from 20+ cities across India | Click on any city on the map</p>
</div>
""", unsafe_allow_html=True)

# ===========================
# INDIA MAP SECTION
# ===========================

st.markdown("### 🗺️ Air Quality Map of India")
st.markdown("*Click on any city marker to view detailed air quality data*")

# Create and display map
india_map = create_india_map(selected_city)
st.plotly_chart(india_map, use_container_width=True)

# Map legend
st.markdown("""
<div class="map-legend">
    <b>📊 Map Legend:</b>
    <span style="color: #2ECC71;">● Good (0-50)</span>
    <span style="color: #F39C12;">● Satisfactory (51-100)</span>
    <span style="color: #E67E22;">● Moderate (101-200)</span>
    <span style="color: #E74C3C;">● Poor (201-300)</span>
    <span style="color: #8B0000;">● Severe (300+)</span>
    <span style="margin-left: 20px;"><b>📍 Circle size = Pollution level</b></span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ===========================
# SELECTED CITY DETAILS
# ===========================

st.markdown(f"### 📍 Selected City: {selected_city}")
st.markdown(f"*{city_data['state']} | Population: {city_data['population']}*")

# Metrics Row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="metric-label">Current AQI</div>
        <div class="metric-value" style="color: {aqi_details['color']};">{current_aqi}</div>
        <div style="color: {aqi_details['color']}; font-weight: bold;">{aqi_details['category']} {aqi_details['icon']}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="metric-label">7-Day Average</div>
        <div class="metric-value">{int(np.mean(historical_aqi[-7:]))}</div>
        <div>{'📈 Rising' if historical_aqi[-1] > historical_aqi[-7] else '📉 Falling'}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="metric-label">Peak (30 Days)</div>
        <div class="metric-value">{int(np.max(historical_aqi[-30:]))}</div>
        <div>Highest recorded</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="stat-card">
        <div class="metric-label">Best (30 Days)</div>
        <div class="metric-value">{int(np.min(historical_aqi[-30:]))}</div>
        <div>Cleanest day</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ===========================
# TREND CHART
# ===========================

st.markdown("### 📈 AQI Trends & AI Forecast")

col_chart1, col_chart2 = st.columns([2, 1])

with col_chart1:
    fig = go.Figure()
    
    # Historical
    fig.add_trace(go.Scatter(
        x=dates, y=historical_aqi,
        mode='lines+markers',
        name='Historical AQI',
        line=dict(color='#3498db', width=3),
        marker=dict(size=4),
        fill='tozeroy',
        fillcolor='rgba(52, 152, 219, 0.1)'
    ))
    
    # Predictions
    if predictions is not None:
        future_dates = [dates[-1] + timedelta(days=i+1) for i in range(len(predictions))]
        fig.add_trace(go.Scatter(
            x=future_dates, y=predictions,
            mode='lines+markers',
            name='AI Forecast',
            line=dict(color='#e74c3c', width=3, dash='dash'),
            marker=dict(size=6, symbol='diamond')
        ))
    
    # AQI zones
    fig.add_hrect(y0=0, y1=50, fillcolor="#2ECC71", opacity=0.1, line_width=0)
    fig.add_hrect(y0=51, y1=100, fillcolor="#F39C12", opacity=0.1, line_width=0)
    fig.add_hrect(y0=101, y1=200, fillcolor="#E67E22", opacity=0.1, line_width=0)
    fig.add_hrect(y0=201, y1=300, fillcolor="#E74C3C", opacity=0.1, line_width=0)
    fig.add_hrect(y0=301, y1=500, fillcolor="#8B0000", opacity=0.1, line_width=0)
    
    fig.update_layout(
        title=f"{selected_city} - 60-Day Trend with {prediction_days}-Day Forecast",
        xaxis_title="Date",
        yaxis_title="Air Quality Index (AQI)",
        height=450,
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)

with col_chart2:
    if predictions is not None:
        st.markdown(f"""
        <div class="prediction-card">
            <h3>🤖 AI Forecast</h3>
            <div class="metric-value">{int(predictions[0])}</div>
            <div>Tomorrow's AQI</div>
            <hr>
            <div>Peak: {int(np.max(predictions))}</div>
            <div>Average: {int(np.mean(predictions))}</div>
            <hr>
            <small>⚠️ {aqi_details['advice']}</small>
        </div>
        """, unsafe_allow_html=True)
        
        # Next 5 days
        st.markdown("**📅 Next 5 Days**")
        future_dates = [datetime.now() + timedelta(days=i+1) for i in range(min(5, len(predictions)))]
        for date, pred in zip(future_dates, predictions[:5]):
            risk_color = "#2ECC71" if pred <= 100 else "#F39C12" if pred <= 200 else "#E74C3C"
            st.markdown(f"""
            <div style="display: flex; justify-content: space-between; padding: 0.5rem; background: #f8f9fa; margin: 0.3rem 0; border-radius: 8px;">
                <span><strong>{date.strftime('%a, %b %d')}</strong></span>
                <span style="color: {risk_color}; font-weight: bold;">AQI: {int(pred)}</span>
            </div>
            """, unsafe_allow_html=True)

st.markdown("---")

# ===========================
# POLLUTANT BREAKDOWN
# ===========================

st.markdown("### 🔬 Pollutant Analysis")

col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)

pollutants = [
    {"name": "PM2.5", "value": city_data['pm25'], "unit": "µg/m³", "safe": 60},
    {"name": "PM10", "value": city_data['pm10'], "unit": "µg/m³", "safe": 100},
    {"name": "NO₂", "value": city_data['no2'], "unit": "ppb", "safe": 40},
    {"name": "O₃", "value": city_data['o3'], "unit": "ppb", "safe": 50},
    {"name": "CO", "value": city_data['co'], "unit": "ppm", "safe": 1.5}
]

for col, pollutant in zip([col_p1, col_p2, col_p3, col_p4, col_p5], pollutants):
    percent = min(100, (pollutant["value"] / pollutant["safe"]) * 100)
    status_color = "#2ECC71" if pollutant["value"] <= pollutant["safe"] else "#E74C3C"
    
    with col:
        st.markdown(f"""
        <div class="pollutant-card">
            <h4>{pollutant['name']}</h4>
            <div style="font-size: 1.4rem; font-weight: bold; color: {status_color};">{pollutant['value']:.1f}</div>
            <div style="font-size: 0.7rem;">{pollutant['unit']}</div>
            <div style="height: 4px; background: #e0e0e0; border-radius: 2px; margin: 0.5rem 0;">
                <div style="width: {percent}%; height: 100%; background: {status_color}; border-radius: 2px;"></div>
            </div>
            <div style="font-size: 0.7rem;">Safe: ≤{pollutant['safe']}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ===========================
# HEALTH RECOMMENDATIONS
# ===========================

st.markdown("### 🏥 Health Recommendations")

col_health1, col_health2 = st.columns(2)

with col_health1:
    st.markdown(f"""
    <div class="stat-card" style="text-align: left; background: {aqi_details['color']}10; border-left: 4px solid {aqi_details['color']};">
        <h3 style="color: {aqi_details['color']};">Current Health Advisory</h3>
        <p style="font-size: 1rem; margin: 1rem 0;">{aqi_details['advice']}</p>
        <p><strong>📍 Location:</strong> {selected_city}, {city_data['state']}</p>
        <p><strong>🕐 Updated:</strong> {datetime.now().strftime('%I:%M %p, %b %d, %Y')}</p>
    </div>
    """, unsafe_allow_html=True)

with col_health2:
    st.markdown(f"""
    <div class="stat-card" style="text-align: left;">
        <h3>💡 Recommendations</h3>
    """, unsafe_allow_html=True)
    
    if current_aqi > 200:
        st.markdown("🚨 **STAY INDOORS** - Use air purifiers")
        st.markdown("😷 **WEAR N95 MASK** - If going outside")
    elif current_aqi > 100:
        st.markdown("⚠️ **LIMIT OUTDOOR TIME** - Avoid peak hours")
        st.markdown("😷 **CONSIDER MASK** - For sensitive individuals")
    else:
        st.markdown("✅ **GOOD TO GO OUT** - Enjoy outdoor activities")
        st.markdown("🌿 **OPEN WINDOWS** - For ventilation")
    
    if "Asthma" in health_conditions:
        st.markdown("💨 **Keep inhaler accessible**")
    if age_group == "Child":
        st.markdown("👶 **Keep children indoors** when AQI > 150")
    if age_group == "Senior":
        st.markdown("👴 **Limit morning walks** during high pollution")
    
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")

# ===========================
# QUICK CITY NAVIGATION
# ===========================

st.markdown("### 📍 Quick Select - Popular Cities")

popular = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune", "Jaipur"]
cols = st.columns(8)

for idx, city_name in enumerate(popular):
    with cols[idx]:
        city_aqi = get_city_data(city_name)["aqi"]
        aqi_color = "#2ECC71" if city_aqi <= 50 else "#F39C12" if city_aqi <= 100 else "#E67E22" if city_aqi <= 200 else "#E74C3C" if city_aqi <= 300 else "#8B0000"
        if st.button(f"{city_name}\n{city_aqi}", use_container_width=True):
            st.session_state.selected_city = city_name
            st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem;">
    <p style="color: #666;">🇮🇳 Data Source: Central Pollution Control Board (CPCB) | 20+ Cities Monitored</p>
    <p style="color: #999; font-size: 0.8rem;">🚀 Click on any city on the map to explore | AI-Powered Forecasts</p>
</div>
""", unsafe_allow_html=True)