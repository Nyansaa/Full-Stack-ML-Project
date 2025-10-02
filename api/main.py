"""
🚀 FastAPI REST API for ML Project

A production-ready API for model inference, training, and monitoring.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np
import joblib
import yaml
import json
import logging
from datetime import datetime
import os
import asyncio
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and metadata
model = None
model_metadata = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    # Startup
    logger.info("🚀 Starting ML API...")
    
    # Load model if it exists
    global model, model_metadata
    try:
        if os.path.exists("models/trained_model.joblib"):
            model = joblib.load("models/trained_model.joblib")
            logger.info("✅ Model loaded successfully")
            
            # Load metadata if exists
            if os.path.exists("models/model_metadata.json"):
                with open("models/model_metadata.json", "r") as f:
                    model_metadata = json.load(f)
                    logger.info("✅ Model metadata loaded")
        else:
            logger.warning("⚠️ No trained model found")
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down ML API...")

# Initialize FastAPI app
app = FastAPI(
    title="🤖 ML Project API",
    description="A comprehensive machine learning API with model inference, training, and monitoring capabilities",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for predictions."""
    features: List[float] = Field(..., description="Feature values for prediction")
    
    class Config:
        schema_extra = {
            "example": {
                "features": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 
                           0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20]
            }
        }

class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    data: List[List[float]] = Field(..., description="Batch of feature arrays")

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    prediction: int = Field(..., description="Predicted class")
    probability: List[float] = Field(..., description="Class probabilities")
    confidence: float = Field(..., description="Prediction confidence")
    timestamp: str = Field(..., description="Prediction timestamp")

class ModelInfo(BaseModel):
    """Model information response."""
    model_type: str
    training_date: str
    accuracy: float
    features_count: int
    is_loaded: bool

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    model_loaded: bool
    version: str

# API Routes

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with API documentation."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🤖 ML Project API</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .header { color: #1f77b4; text-align: center; }
            .endpoint { background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }
            .method { font-weight: bold; color: #2e8b57; }
        </style>
    </head>
    <body>
        <h1 class="header">🤖 ML Project API</h1>
        <p>Welcome to the Machine Learning Project API! This API provides endpoints for model inference, training, and monitoring.</p>
        
        <h2>📚 Available Endpoints:</h2>
        
        <div class="endpoint">
            <span class="method">GET</span> /health - Health check
        </div>
        
        <div class="endpoint">
            <span class="method">GET</span> /model/info - Model information
        </div>
        
        <div class="endpoint">
            <span class="method">POST</span> /predict - Single prediction
        </div>
        
        <div class="endpoint">
            <span class="method">POST</span> /predict/batch - Batch predictions
        </div>
        
        <div class="endpoint">
            <span class="method">POST</span> /train - Train new model
        </div>
        
        <div class="endpoint">
            <span class="method">GET</span> /docs - Interactive API documentation
        </div>
        
        <p><a href="/docs">📖 View Interactive Documentation</a></p>
        <p><a href="/redoc">📋 View ReDoc Documentation</a></p>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=model is not None,
        version="1.0.0"
    )

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    return ModelInfo(
        model_type=type(model).__name__,
        training_date=model_metadata.get("training_date", "Unknown"),
        accuracy=model_metadata.get("accuracy", 0.0),
        features_count=model_metadata.get("features_count", 0),
        is_loaded=True
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make a single prediction."""
    if model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    try:
        # Convert to numpy array
        features_array = np.array(request.features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        probabilities = model.predict_proba(features_array)[0]
        confidence = max(probabilities)
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=probabilities.tolist(),
            confidence=float(confidence),
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """Make batch predictions."""
    if model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    try:
        # Convert to numpy array
        features_array = np.array(request.data)
        
        # Make predictions
        predictions = model.predict(features_array)
        probabilities = model.predict_proba(features_array)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "index": i,
                "prediction": int(pred),
                "probability": prob.tolist(),
                "confidence": float(max(prob))
            })
        
        return {
            "predictions": results,
            "total_predictions": len(results),
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/train")
async def train_model(background_tasks: BackgroundTasks):
    """Train a new model in the background."""
    if model is not None:
        # Save current model as backup
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"models/backup_model_{timestamp}.joblib"
        joblib.dump(model, backup_path)
        logger.info(f"Backed up current model to {backup_path}")
    
    # Start training in background
    background_tasks.add_task(train_model_background)
    
    return {
        "message": "Model training started in background",
        "status": "training",
        "timestamp": datetime.now().isoformat()
    }

async def train_model_background():
    """Background task for model training."""
    try:
        logger.info("🔄 Starting model training...")
        
        # Import training function
        import sys
        sys.path.append('src')
        from train_model import main as train_main
        
        # Run training
        train_main()
        
        # Reload model
        global model, model_metadata
        model = joblib.load("models/trained_model.joblib")
        
        # Load metadata
        if os.path.exists("models/model_metadata.json"):
            with open("models/model_metadata.json", "r") as f:
                model_metadata = json.load(f)
        
        logger.info("✅ Model training completed successfully")
        
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}")

@app.post("/upload-data")
async def upload_data(file: UploadFile = File(...)):
    """Upload training data."""
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are allowed")
        
        # Save uploaded file
        file_path = f"data/uploaded_{file.filename}"
        os.makedirs("data", exist_ok=True)
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Validate CSV structure
        try:
            df = pd.read_csv(file_path)
            if df.shape[1] < 2:
                raise HTTPException(status_code=400, detail="CSV must have at least 2 columns")
        except Exception as e:
            os.remove(file_path)
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {str(e)}")
        
        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "file_path": file_path,
            "shape": df.shape,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.get("/metrics")
async def get_metrics():
    """Get model performance metrics."""
    if model is None:
        raise HTTPException(status_code=404, detail="No model loaded")
    
    return {
        "model_accuracy": model_metadata.get("accuracy", 0.0),
        "training_date": model_metadata.get("training_date", "Unknown"),
        "features_count": model_metadata.get("features_count", 0),
        "model_type": type(model).__name__,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/logs")
async def get_logs():
    """Get recent API logs."""
    # This is a simple implementation - in production, use proper logging
    return {
        "message": "Logs endpoint - implement with proper logging system",
        "timestamp": datetime.now().isoformat()
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint not found", "timestamp": datetime.now().isoformat()}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "timestamp": datetime.now().isoformat()}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
