import torch
import pandas as pd

from pathlib import Path
from functools import lru_cache
from io import BytesIO, StringIO

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pydantic import BaseModel, Field

from src.pinn_3d.model import HeatPINN3D

from analytics.thermal_analytics import (
    calculate_metrics,
    get_temperature_distribution,
    get_thermal_hotspots,
    get_prediction_records
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "aerotwin_3d_best.pth"

DATASET_PATH = PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="AeroTwin API",
    description="Physics-Informed Thermal Digital Twin",
    version="2.1.0"
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ThermalPoint(BaseModel):

    x: float = Field(ge=-5, le=5)
    y: float = Field(ge=-5, le=5)
    z: float = Field(ge=-5, le=5)
    time: float = Field(ge=0, le=1)


class PredictionRequest(BaseModel):

    points: list[ThermalPoint] = Field(
        min_length=1,
        max_length=10000
    )


# --------------------------------------------------
# LOAD TRAINED 3D PINN
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"3D PINN checkpoint not found: {MODEL_PATH}"
        )

    model = HeatPINN3D().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# --------------------------------------------------
# LOAD ORIGINAL DATASET
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_dataset():

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataframe = pd.read_csv(DATASET_PATH)

    if dataframe.empty:

        raise ValueError("Dataset is empty")

    return dataframe


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "project": "AeroTwin",
        "message": "AeroTwin Backend is running!",
        "version": "2.1.0",
        "status": "online"
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/api/health")
def health_check():

    return {
        "status": "healthy",
        "backend": "FastAPI",
        "project": "AeroTwin"
    }


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

@app.get("/api/project")
def project_info():

    return {
        "name": "AeroTwin",
        "description": "Physics-Informed Thermal Digital Twin",
        "existing_model": "2D PINN",
        "active_model": "3D PINN",
        "framework": "PyTorch",
        "visualization": "Three.js",
        "checkpoint": MODEL_PATH.name
    }


# --------------------------------------------------
# 3D PINN MODEL STATUS
# --------------------------------------------------

@app.get("/api/model/status")
def model_status():

    try:

        load_model()

        return {
            "status": "loaded",
            "model": "HeatPINN3D",
            "checkpoint": MODEL_PATH.name,
            "device": str(DEVICE)
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# --------------------------------------------------
# 3D TEMPERATURE PREDICTION
# --------------------------------------------------

@app.post("/api/predict")
def predict_temperature(request: PredictionRequest):

    try:

        model = load_model()

        inputs = torch.tensor(
            [
                [
                    point.x,
                    point.y,
                    point.z,
                    point.time
                ]
                for point in request.points
            ],
            dtype=torch.float32,
            device=DEVICE
        )

        with torch.inference_mode():

            predictions = model(inputs)

        temperatures = (
            predictions.cpu().numpy().flatten().tolist()
        )

        return {
            "status": "success",
            "model": "HeatPINN3D",
            "checkpoint": MODEL_PATH.name,
            "number_of_predictions": len(temperatures),

            "predictions": [
                {
                    "x": point.x,
                    "y": point.y,
                    "z": point.z,
                    "time": point.time,
                    "temperature": temperature
                }
                for point, temperature in zip(
                    request.points,
                    temperatures
                )
            ],

            "temperature_range": {
                "minimum": min(temperatures),
                "maximum": max(temperatures)
            }
        }

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ==================================================
# ANALYTICS ENDPOINTS
# ==================================================


# --------------------------------------------------
# MODEL METRICS
# --------------------------------------------------

@app.get("/api/analytics/metrics")
def analytics_metrics():

    return calculate_metrics()


# --------------------------------------------------
# TEMPERATURE DISTRIBUTION
# --------------------------------------------------

@app.get("/api/analytics/distribution")
def analytics_distribution():

    return get_temperature_distribution()


# --------------------------------------------------
# THERMAL HOTSPOTS
# --------------------------------------------------

@app.get("/api/analytics/hotspots")
def analytics_hotspots(limit: int = 20):

    if limit < 1 or limit > 100:

        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100"
        )

    return get_thermal_hotspots(limit)


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

@app.get("/api/analytics/history")
def analytics_history(limit: int = 100):

    if limit < 1 or limit > 1000:

        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 1000"
        )

    dataframe = get_prediction_records()

    records = dataframe.head(limit).to_dict(
        orient="records"
    )

    return {
        "total_records": len(dataframe),
        "returned_records": len(records),
        "records": records
    }


# --------------------------------------------------
# ANALYTICS CSV EXPORT
# --------------------------------------------------

@app.get("/api/analytics/export")
def analytics_export():

    dataframe = get_prediction_records()

    csv_buffer = StringIO()

    dataframe.to_csv(
        csv_buffer,
        index=False
    )

    csv_buffer.seek(0)

    return StreamingResponse(
        iter([csv_buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=aerotwin_thermal_analysis.csv"
        }
    )


# ==================================================
# DATASET MANAGEMENT ENDPOINTS
# ==================================================


# --------------------------------------------------
# DATASET SUMMARY
# --------------------------------------------------

@app.get("/api/datasets/summary")
def dataset_summary():

    try:

        dataframe = load_dataset()

        numeric_columns = dataframe.select_dtypes(
            include="number"
        )

        statistics = {}

        for column in numeric_columns.columns:

            statistics[column] = {
                "minimum": float(numeric_columns[column].min()),
                "maximum": float(numeric_columns[column].max()),
                "mean": float(numeric_columns[column].mean()),
                "median": float(numeric_columns[column].median())
            }

        return {
            "status": "success",
            "dataset_name": DATASET_PATH.name,
            "total_rows": int(len(dataframe)),
            "total_columns": int(len(dataframe.columns)),
            "missing_values": int(
                dataframe.isnull().sum().sum()
            ),
            "duplicate_rows": int(
                dataframe.duplicated().sum()
            ),
            "columns": list(dataframe.columns),
            "statistics": statistics,
            "data_source": "Synthetic thermal dataset"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

@app.get("/api/datasets/preview")
def dataset_preview(

    limit: int = Query(default=10, ge=1, le=100),

    offset: int = Query(default=0, ge=0)

):

    try:

        dataframe = load_dataset()

        preview = dataframe.iloc[
            offset:offset + limit
        ]

        safe_preview = preview.astype(object).where(
            pd.notna(preview),
            None
        )

        records = safe_preview.to_dict(
            orient="records"
        )

        return {
            "status": "success",
            "dataset_name": DATASET_PATH.name,
            "total_records": len(dataframe),
            "returned_records": len(records),
            "offset": offset,
            "limit": limit,
            "columns": list(dataframe.columns),
            "records": records
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# DATASET COLUMN INFORMATION
# --------------------------------------------------

@app.get("/api/datasets/columns")
def dataset_columns():

    try:

        dataframe = load_dataset()

        columns = []

        for column in dataframe.columns:

            columns.append({

                "name": column,

                "data_type": str(
                    dataframe[column].dtype
                ),

                "missing_values": int(
                    dataframe[column].isnull().sum()
                ),

                "unique_values": int(
                    dataframe[column].nunique()
                )

            })

        return {
            "status": "success",
            "total_columns": len(columns),
            "columns": columns
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# ORIGINAL DATASET CSV DOWNLOAD
# --------------------------------------------------

@app.get("/api/datasets/export")
def dataset_export():

    try:

        dataframe = load_dataset()

        csv_buffer = StringIO()

        dataframe.to_csv(
            csv_buffer,
            index=False
        )

        csv_buffer.seek(0)

        return StreamingResponse(

            iter([csv_buffer.getvalue()]),

            media_type="text/csv",

            headers={
                "Content-Disposition":
                    "attachment; filename=aerotwin_3d_synthetic.csv"
            }

        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )