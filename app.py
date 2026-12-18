import streamlit as st
import pandas as pd
import numpy as np
import joblib
import altair as alt
import plotly.graph_objects as go

from pathlib import Path
from tensorflow.keras.models import load_model

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AirSense AI",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "dataset" / "air_quality.csv"

FEATURES = [
    "PM2.5",
    "PM10",
    "Temperature",
    "Humidity"
]

# --------------------------------------------------
# CUSTOM WEBSITE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #08171E;
    color: #F0FAF9;
}

[data-testid="stHeader"] {
    background: #08171E;
}

[data-testid="stSidebar"] {
    background: #10262E;
    border-right: 1px solid #285054;
}

[data-testid="stSidebar"] * {
    color: #E4F5F3;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #E4F5F3 !important;
}

p {
    color: #A9C5CA;
}

.hero {
    background: linear-gradient(
        120deg, #10262E, #103D3E
    );
    border: 1px solid #285054;
    border-radius: 22px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #F0FAF9;
    letter-spacing: -1px;
}

.hero-subtitle {
    font-size: 16px;
    color: #9DBDC2;
    margin-top: 8px;
}

.metric-card {
    background: #10262E;
    border: 1px solid #285054;
    border-radius: 18px;
    padding: 22px;
    min-height: 155px;
    margin-bottom: 12px;
    transition: 0.25s;
}

.metric-card:hover {
    border-color: #42E8C5;
    transform: translateY(-3px);
    box-shadow: 0 5px 20px #00000040;
}

.metric-icon {
    font-size: 28px;
    margin-bottom: 10px;
}

.metric-label {
    color: #9DBDC2;
    font-size: 15px;
}

.metric-value {
    color: #F0FAF9;
    font-size: 30px;
    font-weight: 700;
    margin-top: 6px;
}

.metric-unit {
    font-size: 13px;
    color: #9DBDC2;
}

.stButton > button {
    background: linear-gradient(
        90deg, #087F80, #0D9488
    );
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 17px;
    font-weight: 600;
    min-height: 50px;
    width: 100%;
}

.stButton > button:hover {
    background: #14B8A6;
    color: white;
    box-shadow: 0 0 18px #14B8A650;
}

[data-baseweb="select"] > div {
    background: #10262E;
    border-color: #285054;
    color: #E4F5F3;
    border-radius: 12px;
}

[data-baseweb="select"] input {
    color: #E4F5F3 !important;
}

[data-testid="stExpander"] {
    background: #10262E;
    border: 1px solid #285054;
    border-radius: 15px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #10262E;
    border-radius: 18px;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND SCALERS
# --------------------------------------------------

@st.cache_resource
def load_resources():

    model = load_model(
        MODEL_DIR / "air_quality_model.keras",
        compile=False
    )

    x_scaler = joblib.load(
        MODEL_DIR / "X_scaler.pkl"
    )

    y_scaler = joblib.load(
        MODEL_DIR / "y_scaler.pkl"
    )

    return model, x_scaler, y_scaler


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_dataset():

    df = pd.read_csv(
        DATA_PATH,
        sep="\t"
    )

    df.columns = df.columns.str.strip()

    df["date"] = pd.to_datetime(
        df["date"],
        dayfirst=True,
        errors="coerce"
    )

    for column in FEATURES + ["AQI"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "city", "AQI"] + FEATURES
    )

    df = df.sort_values(
        ["city", "date"]
    )

    return df


try:

    model, x_scaler, y_scaler = load_resources()
    df = load_dataset()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# --------------------------------------------------
# AQI CATEGORY FUNCTION
# --------------------------------------------------

def get_category(aqi):

    if aqi <= 50:
        return (
            "Good",
            "#22C55E",
            "Air quality is generally good. "
            "Normal outdoor activities are suitable."
        )

    elif aqi <= 100:
        return (
            "Satisfactory",
            "#84CC16",
            "Sensitive individuals may experience "
            "minor breathing discomfort."
        )

    elif aqi <= 200:
        return (
            "Moderate",
            "#EAB308",
            "Sensitive individuals should reduce "
            "prolonged outdoor exertion."
        )

    elif aqi <= 300:
        return (
            "Poor",
            "#F97316",
            "Reduce prolonged outdoor activities, "
            "especially strenuous exercise."
        )

    elif aqi <= 400:
        return (
            "Very Poor",
            "#EF4444",
            "Avoid prolonged outdoor activity. "
            "Sensitive individuals should stay indoors "
            "when possible."
        )

    else:
        return (
            "Severe",
            "#991B1B",
            "Avoid outdoor exertion and limit exposure "
            "to polluted air."
        )


# --------------------------------------------------
# WEBSITE HEADER
# --------------------------------------------------

st.html("""
<div class="hero">

    <div class="hero-title">
        🌍 AirSense
        <span style="color:#42E8C5;">AI</span>
    </div>

    <div class="hero-subtitle">
        Air Quality Prediction Using GRU
    </div>

    <div style="
        color:#42E8C5;
        font-size:13px;
        margin-top:15px;
        letter-spacing:2px;
    ">
        ENVIRONMENTAL INTELLIGENCE
        &nbsp; • &nbsp;
        DEEP LEARNING
    </div>

</div>
""")


# --------------------------------------------------
# SINGLE SEARCHABLE CITY OPTION
# --------------------------------------------------

st.sidebar.markdown("## 🌐 AirSense AI")

st.sidebar.markdown("---")

st.sidebar.markdown("### Prediction Settings")

cities = sorted(
    df["city"].unique().tolist()
)

selected_city = st.sidebar.selectbox(
    "🔍 Search City",
    options=cities,
    index=None,
    placeholder="Search or select a city"
)

if selected_city is None:

    st.info(
        "Search and select a city from the sidebar "
        "to explore its air quality."
    )

    st.stop()


# --------------------------------------------------
# SELECT CITY DATA
# --------------------------------------------------

city_data = df[
    df["city"] == selected_city
].sort_values("date").copy()

if len(city_data) < 7:

    st.warning(
        "Not enough historical data for this city."
    )

    st.stop()

latest = city_data.iloc[-1]

last_seven = city_data.tail(7).copy()

prediction_date = (
    latest["date"] + pd.Timedelta(days=1)
)

if not last_seven["date"].diff().dropna().eq(
    pd.Timedelta(days=1)
).all():

    st.warning(
        "The latest seven records are not consecutive "
        "days. Prediction requires seven consecutive days."
    )

    st.stop()


# --------------------------------------------------
# ATMOSPHERIC OVERVIEW
# --------------------------------------------------

st.subheader(
    f"📍 Atmospheric Overview — {selected_city}"
)

st.caption(
    "Latest recorded conditions: "
    + latest["date"].strftime("%d %B %Y")
)

def metric_card(icon, label, value, unit):
    st.html(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">
            {value}
            <span class="metric-unit">{unit}</span>
        </div>
    </div>
    """)

col1, col2, col3, col4 = st.columns(4)

with col1:

    metric_card(
        "🌫️",
        "PM2.5",
        f"{latest['PM2.5']:.2f}",
        "µg/m³"
    )

with col2:

    metric_card(
        "💨",
        "PM10",
        f"{latest['PM10']:.2f}",
        "µg/m³"
    )

with col3:

    metric_card(
        "🌡️",
        "Temperature",
        f"{latest['Temperature']:.1f}",
        "°C"
    )

with col4:

    metric_card(
        "💧",
        "Humidity",
        f"{latest['Humidity']:.1f}",
        "%"
    )


# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None


if st.button(
    "⚡ Generate AQI Forecast",
    use_container_width=True
):

    with st.spinner("Analyzing air quality using GRU..."):

        input_data = last_seven[FEATURES].values

        scaled_data = x_scaler.transform(
            input_data
        )

        model_input = scaled_data.reshape(
            1, 7, 4
        )

        scaled_prediction = model.predict(
            model_input,
            verbose=0
        )

        predicted_aqi = float(
            y_scaler.inverse_transform(
                scaled_prediction
            )[0][0]
        )

        predicted_aqi = max(
            0.0, predicted_aqi
        )

        st.session_state.prediction_result = {
            "city": selected_city,
            "aqi": predicted_aqi,
            "date": prediction_date
        }


# --------------------------------------------------
# DISPLAY PREDICTION
# --------------------------------------------------

result = st.session_state.prediction_result

if result is not None and result["city"] == selected_city:

    predicted_aqi = result["aqi"]

    category, color, recommendation = get_category(
        predicted_aqi
    )

    with st.container(border=True):

        st.subheader("🧠 Air Quality Forecast")

        st.caption(
            f"GRU Prediction • {selected_city} • "
            f"{result['date'].strftime('%d %B %Y')}"
        )

        # AQI speedometer

        gauge = go.Figure(
            go.Indicator(

                mode="gauge+number",

                value=predicted_aqi,

                number={
                    "valueformat": ".2f",
                    "font": {
                        "size": 55,
                        "color": "#F0FAF9"
                    }
                },

                title={
                    "text": "Predicted AQI",
                    "font": {
                        "size": 18,
                        "color": "#9DBDC2"
                    }
                },

                gauge={

                    "axis": {
                        "range": [
                            0,
                            max(500, predicted_aqi)
                        ],
                        "tickcolor": "#9DBDC2",
                        "tickfont": {
                            "color": "#9DBDC2"
                        }
                    },

                    "bar": {
                        "color": color,
                        "thickness": 0.25
                    },

                    "bgcolor": "#10262E",

                    "borderwidth": 0,

                    "steps": [

                        {
                            "range": [0, 50],
                            "color": "#22C55E"
                        },

                        {
                            "range": [50, 100],
                            "color": "#84CC16"
                        },

                        {
                            "range": [100, 200],
                            "color": "#EAB308"
                        },

                        {
                            "range": [200, 300],
                            "color": "#F97316"
                        },

                        {
                            "range": [300, 400],
                            "color": "#EF4444"
                        },

                        {
                            "range": [
                                400,
                                max(500, predicted_aqi)
                            ],
                            "color": "#991B1B"
                        }
                    ],

                    "threshold": {
                        "line": {
                            "color": "#FFFFFF",
                            "width": 5
                        },
                        "thickness": 0.9,
                        "value": predicted_aqi
                    }
                }
            )
        )

        gauge.update_layout(

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(0,0,0,0)",

            height=320,

            margin=dict(
                l=40,
                r=40,
                t=70,
                b=10
            ),

            font={
                "color": "#E4F5F3"
            }
        )

        st.plotly_chart(
            gauge,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )

        # AQI category

        st.markdown(f"""
        <div style="
            text-align:center;
            color:{color};
            font-size:30px;
            font-weight:800;
            margin-bottom:20px;
        ">
            {category}
        </div>
        """, unsafe_allow_html=True)

        # Health recommendation

        st.html(f"""
        <div style="
            background:{color}18;
            border:1px solid {color}55;
            border-left:5px solid {color};
            padding:20px;
            border-radius:12px;
        ">

            <div style="
                color:{color};
                font-size:18px;
                font-weight:700;
                margin-bottom:8px;
            ">
                🛡️ Health Recommendation
            </div>

            <div style="
                color:#E4F5F3;
                font-size:15px;
            ">
                {recommendation}
            </div>

        </div>
        """)

        st.caption(
            "Forecast based on historical records, "
            "not live air quality measurements."
        )


# --------------------------------------------------
# HISTORICAL AQI BAR GRAPH
# --------------------------------------------------

with st.container(border=True):

    st.subheader("📊 Historical AQI Analysis")

    st.caption(
        "Air quality over the last 30 recorded days"
    )

    chart_data = city_data.tail(30).copy()

    chart_data["Date"] = chart_data[
        "date"
    ].dt.strftime("%d %b")

    chart_data["Category"] = chart_data[
        "AQI"
    ].apply(
        lambda value: get_category(value)[0]
    )

    chart = alt.Chart(chart_data).mark_bar(

        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4

    ).encode(

        x=alt.X(

            "Date:N",

            title="Date",

            sort=None,

            axis=alt.Axis(
                labelAngle=-45,
                labelColor="#9DBDC2",
                titleColor="#9DBDC2"
            )
        ),

        y=alt.Y(

            "AQI:Q",

            title="Air Quality Index",

            scale=alt.Scale(zero=True),

            axis=alt.Axis(
                labelColor="#9DBDC2",
                titleColor="#9DBDC2",
                gridColor="#285054"
            )
        ),

        color=alt.Color(

            "Category:N",

            scale=alt.Scale(

                domain=[
                    "Good",
                    "Satisfactory",
                    "Moderate",
                    "Poor",
                    "Very Poor",
                    "Severe"
                ],

                range=[
                    "#22C55E",
                    "#84CC16",
                    "#EAB308",
                    "#F97316",
                    "#EF4444",
                    "#991B1B"
                ]
            ),

            legend=alt.Legend(
                title="AQI Category",
                orient="bottom",
                labelColor="#9DBDC2",
                titleColor="#E4F5F3"
            )
        ),

        tooltip=[
            alt.Tooltip(
                "Date:N",
                title="Date"
            ),

            alt.Tooltip(
                "AQI:Q",
                title="AQI",
                format=".2f"
            ),

            alt.Tooltip(
                "Category:N",
                title="Air Quality"
            )
        ]

    ).properties(

        height=350

    ).configure_view(

        stroke=None

    ).configure(

        background="transparent"

    )

    st.altair_chart(
        chart,
        use_container_width=True
    )


# --------------------------------------------------
# EXPANDABLE HISTORICAL DATA TABLE
# --------------------------------------------------

with st.expander(
    "📋 Last 7 Recorded Days",
    expanded=False
):

    table_data = last_seven[
        [
            "date",
            "PM2.5",
            "PM10",
            "Temperature",
            "Humidity",
            "AQI"
        ]
    ].copy()

    table_data["date"] = table_data[
        "date"
    ].dt.strftime("%d-%m-%Y")

    table_data = table_data.rename(
        columns={
            "date": "Date",
            "Temperature": "Temperature (°C)",
            "Humidity": "Humidity (%)"
        }
    )

    st.dataframe(
        table_data,
        use_container_width=True,
        hide_index=True
    )