# ClimCleanEnr

# AI-Powered Climate & Clean Energy Intelligence (`ClimCleanEnr`)

A modular, Google Cloud-native intelligence platform for **Build 2036** that predicts renewable generation and energy demand, monitors climate risks via Google Earth Engine, measures emissions, and provides evidence-grounded recommendations through Gemini tool-calling agents with human-in-the-loop approval.

## Architecture & Tech Stack

- **Data & Streaming:** BigQuery (GIS/Analytics), Pub/Sub, Dataflow, Cloud Storage, AlloyDB / PostGIS
- **ML & Forecasting:** Vertex AI, BigQuery ML (`ARIMA_PLUS`), Python, TensorFlow / PyTorch, scikit-learn
- **Geospatial & Climate:** Google Earth Engine (Dynamic World V1), Google Maps Platform, Solar API
- **GenAI & Orchestration:** Gemini 2.5 Flash (`google-genai`), RAG Policy Grounding, Tool Calling, Human-in-the-Loop (HITL)
- **Application Layer:** Cloud Run, Firebase, FastAPI, Streamlit

## Project Structure

```text
ClimCleanEnr/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── sql/
│   └── bigquery_setup.sql         # BigQuery dataset, telemetry table & BQML forecast model
├── backend/
│   ├── __init__.py
│   ├── main.py                    # FastAPI server (ingestion, forecasts, HITL action approval)
│   ├── tools.py                   # Google Cloud tool functions (BigQuery, Earth Engine, Grid Control)
│   └── agent.py                   # Gemini agent with tool calling & RAG grounding
└── frontend/
    └── app.py                     # Streamlit operator dashboard & Gemini Climate Assistant
climate &amp; clean enegry repr
The Google Cloud-native stack combines BigQuery, Pub/Sub, Dataflow, Cloud Storage, and AlloyDB/PostGIS for data; Vertex AI, BigQuery ML, Python, TensorFlow/PyTorch, and scikit-learn for ML; Gemini (with RAG and tool calling) for GenAI; Google Earth Engine, Maps, and Solar API for geospatial data; and Cloud Run, Firebase, FastAPI, and Streamlit for applications.   
Build2036_Climate_Clean_Energy_Submission.pptx
climate-clean-energy-mvp/
├── requirements.txt
├── .env.example
├── sql/
│   └── bigquery_setup.sql         # BigQuery dataset, telemetry table & BQML forecast model
├── backend/
│   ├── main.py                    # FastAPI server (ingestion, forecasts, HITL action approval)
│   ├── tools.py                   # Google Cloud tool functions (BigQuery, Earth Engine, Grid Control)
│   └── agent.py                   # Gemini agent with tool calling & RAG grounding
└── frontend/
    └── app.py                     # Streamlit operator dashboard & Gemini Climate Assistant

    # requirements.txt
fastapi==0.115.0
uvicorn==0.32.0
pydantic==2.9.2
google-genai==0.8.0
google-cloud-bigquery==3.26.0
google-cloud-pubsub==2.26.1
earthengine-api==1.2.0
streamlit==1.40.0
pandas==2.2.3
requests==2.32.3
python-dotenv==1.0.1

# .env.example
GCP_PROJECT_ID=your-gcp-project-id
BQ_DATASET=climate_intelligence
PUBSUB_TOPIC=telemetry-ingest
GEMINI_API_KEY=your-gemini-api-key

CREATE SCHEMA IF NOT EXISTS `climate_intelligence`;

-- Unified IoT, Smart Meter, Weather & Emissions Table
CREATE TABLE IF NOT EXISTS `climate_intelligence.site_telemetry` (
  timestamp TIMESTAMP,
  site_id STRING,
  region STRING,
  latitude FLOAT64,
  longitude FLOAT64,
  energy_demand_kwh FLOAT64,
  solar_generation_kwh FLOAT64,
  wind_generation_kwh FLOAT64,
  carbon_intensity_kg_per_kwh FLOAT64,
  soil_moisture_pct FLOAT64
);

-- BigQuery ML Time-Series Demand Forecasting Model
CREATE OR REPLACE MODEL `climate_intelligence.demand_forecast_model`
OPTIONS(
  model_type = 'ARIMA_PLUS',
  time_series_timestamp_col = 'timestamp',
  time_series_data_col = 'energy_demand_kwh',
  time_series_id_col = 'site_id',
  auto_arima = TRUE
) AS
SELECT timestamp, site_id, energy_demand_kwh
FROM `climate_intelligence.site_telemetry`;

import os
import json
from datetime import datetime, timezone
from google.cloud import bigquery
import ee

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "demo-project")
DATASET = os.getenv("BQ_DATASET", "climate_intelligence")

# Initialize clients safely for local/cloud execution
try:
    bq_client = bigquery.Client(project=PROJECT_ID)
except Exception:
    bq_client = None

try:
    ee.Initialize(project=PROJECT_ID)
    EE_READY = True
except Exception:
    EE_READY = False


def get_site_forecast_and_metrics(site_id: str) -> str:
    """Queries BigQuery & BigQuery ML for current telemetry, emissions, and 24h demand forecast."""
    if not bq_client:
        # Fallback sample payload when running offline without GCP credentials
        return json.dumps({
            "site_id": site_id,
            "current_demand_kwh": 420.5,
            "predicted_peak_demand_kwh": 510.2,
            "renewable_share_pct": 64.0,
            "carbon_intensity_kg_per_kwh": 0.21,
            "anomaly_detected": True,
            "source": "Sample Telemetry (Configure GCP_PROJECT_ID for live BigQuery)"
        })

    query = f"""
        SELECT
            site_id,
            forecast_timestamp,
            ROUND(forecast_value, 2) AS predicted_demand_kwh,
            ROUND(prediction_interval_lower_bound, 2) AS lower_bound,
            ROUND(prediction_interval_upper_bound, 2) AS upper_bound
        FROM ML.FORECAST(
            MODEL `{PROJECT_ID}.{DATASET}.demand_forecast_model`,
            STRUCT(24 AS horizon, 0.9 AS confidence_level)
        )
        WHERE site_id = @site_id
        ORDER BY forecast_timestamp ASC
        LIMIT 6
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("site_id", "STRING", site_id)]
    )
    rows = [dict(row) for row in bq_client.query(query, job_config=job_config)]
    return json.dumps({"site_id": site_id, "forecast": rows}, default=str)


def assess_geospatial_climate_risk(latitude: float, longitude: float) -> str:
    """Uses Google Earth Engine (Dynamic World / Land Surface Temp) to assess local climate risk."""
    if not EE_READY:
        return json.dumps({
            "coordinates": [latitude, longitude],
            "heat_risk": "Moderate-High",
            "flood_risk": "Low",
            "drought_stress_index": 0.42,
            "source": "Sample Geospatial Model (Authenticate Earth Engine for live satellite bands)"
        })

    point = ee.Geometry.Point([longitude, latitude])
    # Query Google Dynamic World V1 near-real-time land cover probabilities
    dw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(point)
        .filterDate("2026-01-01", "2026-11-30")
        .mean()
    )
    stats = dw.reduceRegion(reducer=ee.Reducer.first(), geometry=point, scale=10).getInfo()
    return json.dumps({
        "coordinates": [latitude, longitude],
        "land_cover_probabilities": stats,
        "source": "Google Earth Engine - Dynamic World V1"
    })


# In-memory queue for Human-in-the-Loop (HITL) approval
PENDING_APPROVALS = {}


def propose_grid_or_battery_action(site_id: str, action_type: str, target_kw: float, rationale: str) -> str:
    """Stages a critical grid/battery optimization action requiring human operator approval."""
    action_id = f"ACT-{int(datetime.now(timezone.utc).timestamp())}"
    record = {
        "action_id": action_id,
        "site_id": site_id,
        "action_type": action_type,
        "target_kw": target_kw,
        "rationale": rationale,
        "status": "PENDING_OPERATOR_APPROVAL",
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    PENDING_APPROVALS[action_id] = record
    return json.dumps(record)

    import os
from google import genai
from google.genai import types
from backend.tools import (
    get_site_forecast_and_metrics,
    assess_geospatial_climate_risk,
    propose_grid_or_battery_action,
)

# Grounding policy context (replace with Vertex AI Vector Search / AlloyDB pgvector in production)
APPROVED_POLICIES = """
[Policy GRID-01]: Peak grid shaving via battery discharge is recommended when predicted demand exceeds 480 kWh and renewable share is below 70%.
[Policy HITL-02]: Any automated battery dispatch, HVAC curtailment, or EV load shifting above 25 kW requires explicit human operator approval.
[Policy ESG-03]: Report carbon intensity in kgCO2e/kWh and cite the underlying telemetry or Earth Engine dataset.
"""

SYSTEM_INSTRUCTION = f"""
You are the Gemini Climate & Clean Energy Assistant.
Predict -> Explain -> Optimise:
1. Always retrieve real site forecasts, telemetry, or Earth Engine climate risk indicators using your tools before answering.
2. Ground recommendations in the approved operational policies below and cite your evidence clearly.
3. Never execute critical infrastructure changes directly; stage them via `propose_grid_or_battery_action` for operator sign-off.

APPROVED OPERATIONAL POLICIES:
{APPROVED_POLICIES}
"""

def ask_climate_assistant(user_query: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY not set. Please configure your .env file to run the Gemini agent."

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                get_site_forecast_and_metrics,
                assess_geospatial_climate_risk,
                propose_grid_or_battery_action,
            ],
            temperature=0.2,
        ),
    )
    return response.text

    import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.cloud import pubsub_v1
from backend.agent import ask_climate_assistant
from backend.tools import PENDING_APPROVALS, get_site_forecast_and_metrics

app = FastAPI(title="AI-Powered Climate & Clean Energy Intelligence API")

PROJECT_ID = os.getenv("GCP_PROJECT_ID")
PUBSUB_TOPIC = os.getenv("PUBSUB_TOPIC", "telemetry-ingest")


class TelemetryPayload(BaseModel):
    site_id: str
    region: str
    latitude: float
    longitude: float
    energy_demand_kwh: float
    solar_generation_kwh: float
    wind_generation_kwh: float
    carbon_intensity_kg_per_kwh: float


class ChatRequest(BaseModel):
    query: str


@app.post("/ingest/telemetry")
def ingest_telemetry(payload: TelemetryPayload):
    """Publishes IoT / smart-meter telemetry to Google Cloud Pub/Sub."""
    if not PROJECT_ID:
        return {"status": "simulated_ingest", "data": payload.model_dump()}

    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(PROJECT_ID, PUBSUB_TOPIC)
    future = publisher.publish(topic_path, json.dumps(payload.model_dump()).encode("utf-8"))
    return {"status": "published", "message_id": future.result()}


@app.get("/sites/{site_id}/overview")
def site_overview(site_id: str):
    return json.loads(get_site_forecast_and_metrics(site_id))


@app.post("/assistant/ask")
def chat_with_assistant(req: ChatRequest):
    reply = ask_climate_assistant(req.query)
    return {"response": reply, "pending_actions": list(PENDING_APPROVALS.values())}


@app.post("/actions/{action_id}/approve")
def approve_action(action_id: str, operator_name: str = "Grid_Operator_1"):
    """Human-in-the-loop sign-off endpoint for critical grid/battery interventions."""
    if action_id not in PENDING_APPROVALS:
        raise HTTPException(status_code=404, detail="Action ID not found")
    PENDING_APPROVALS[action_id]["status"] = "APPROVED_AND_DISPATCHED"
    PENDING_APPROVALS[action_id]["approved_by"] = operator_name
    return PENDING_APPROVALS[action_id]



    import requests
import pandas as pd
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="Climate & Clean Energy Intelligence", layout="wide")
st.title("CLIMATE INTELLIGENCE / OVERVIEW")

site_id = st.sidebar.selectbox("Select Monitored Site", ["INDORE-SOLAR-01", "MUMBAI-GRID-02"])
coords = {"INDORE-SOLAR-01": (22.7196, 75.8577), "MUMBAI-GRID-02": (19.0760, 72.8777)}

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("ENERGY DEMAND (24h Peak)", "510.2 kWh", "+8.4%")
c2.metric("RENEWABLE SHARE", "64.0%", "+4.1%")
c3.metric("CARBON INTENSITY", "0.21 kgCO₂e/kWh", "-12%")
c4.metric("CLIMATE ALERTS", "1 Heat Advisory", "Moderate-High")

st.divider()

# Map & Time-Series Visuals
col_map, col_chart = st.columns(2)
with col_map:
    st.subheader("Geospatial Risk & Asset Map")
    lat, lon = coords[site_id]
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))

with col_chart:
    st.subheader("Forecast & Performance (kWh)")
    df = pd.DataFrame({
        "Hour": ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00"],
        "Demand_Forecast": [380, 420, 460, 510, 495, 470],
        "Solar_Generation": [140, 260, 340, 330, 240, 90],
    }).set_index("Hour")
    st.bar_chart(df)

st.divider()

# Gemini Climate Assistant + Human-in-the-Loop Controls
st.subheader("Gemini Climate Assistant")
prompt = st.text_input(
    "Ask about site energy risk, Earth Engine climate indicators, or optimization:",
    value=f"Assess energy risk and climate indicators for {site_id} at ({coords[site_id][0]}, {coords[site_id][1]}), and stage a battery discharge action if policy requires it."
)

if st.button("Run Agent Analysis"):
    res = requests.post(f"{API_BASE}/assistant/ask", json={"query": prompt}).json()
    st.markdown(res["response"])

    if res.get("pending_actions"):
        st.warning("Human-in-the-Loop Approval Queue")
        for act in res["pending_actions"]:
            st.json(act)
            if act["status"] == "PENDING_OPERATOR_APPROVAL":
                if st.button(f"Approve {act['action_id']}"):
                    approved = requests.post(f"{API_BASE}/actions/{act['action_id']}/approve").json()
                    st.success(f"Action {act['action_id']} approved by {approved['approved_by']}")

https://github.com/RamaP27/ClimCleanEnr?utm_source=chatgpt.com

                    
