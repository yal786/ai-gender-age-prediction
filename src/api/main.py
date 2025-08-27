"""
FastAPI application for gender prediction and age estimation.
Provides REST API endpoints for both visual and audio inference.
"""

import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Dict, Any, Optional, List
import io

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from src.inference.predict import InferenceEngine
from src.utils.config import load_config


# Pydantic models for API
class PredictionResponse(BaseModel):
    """Response model for predictions."""
    gender: Dict[str, Any] = Field(..., description="Gender prediction results")
    age: Dict[str, Any] = Field(..., description="Age estimation results")
    inference_time: float = Field(..., description="Inference time in seconds")
    model_type: str = Field(..., description="Model type used")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    models_loaded: Dict[str, bool] = Field(..., description="Model loading status")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Error details")


# Global variables for models
visual_engine: Optional[InferenceEngine] = None
audio_engine: Optional[InferenceEngine] = None
app_config: Dict[str, Any] = {}


def load_models():
    """Load the trained models."""
    global visual_engine, audio_engine, app_config
    
    try:
        # Load application configuration
        config_path = os.environ.get('API_CONFIG', 'configs/api_config.yaml')
        if os.path.exists(config_path):
            app_config = load_config(config_path)
        else:
            # Default configuration
            app_config = {
                'visual': {
                    'enabled': False,
                    'model_path': 'models/visual/best_model.pth',
                    'config_path': 'configs/visual_config.yaml'
                },
                'audio': {
                    'enabled': False,
                    'model_path': 'models/audio/best_model.pth',
                    'config_path': 'configs/audio_config.yaml'
                },
                'api': {
                    'max_file_size': 10 * 1024 * 1024,  # 10 MB
                    'allowed_image_types': ['image/jpeg', 'image/png', 'image/bmp'],
                    'allowed_audio_types': ['audio/wav', 'audio/mpeg', 'audio/flac']
                }
            }
        
        # Load visual model if enabled and available
        visual_config = app_config.get('visual', {})
        if (visual_config.get('enabled', False) and 
            os.path.exists(visual_config.get('model_path', '')) and
            os.path.exists(visual_config.get('config_path', ''))):
            
            visual_engine = InferenceEngine(
                model_type='visual',
                model_path=visual_config['model_path'],
                config_path=visual_config['config_path'],
                device='auto'
            )
            print("Visual model loaded successfully")
        
        # Load audio model if enabled and available
        audio_config = app_config.get('audio', {})
        if (audio_config.get('enabled', False) and 
            os.path.exists(audio_config.get('model_path', '')) and
            os.path.exists(audio_config.get('config_path', ''))):
            
            audio_engine = InferenceEngine(
                model_type='audio',
                model_path=audio_config['model_path'],
                config_path=audio_config['config_path'],
                device='auto'
            )
            print("Audio model loaded successfully")
        
    except Exception as e:
        print(f"Error loading models: {e}")


def cleanup_temp_file(file_path: str):
    """Clean up temporary file."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Error cleaning up temp file {file_path}: {e}")


def validate_file_size(file: UploadFile) -> bool:
    """Validate file size."""
    max_size = app_config.get('api', {}).get('max_file_size', 10 * 1024 * 1024)
    return len(file.file.read()) <= max_size


def validate_image_file(file: UploadFile) -> bool:
    """Validate image file type."""
    allowed_types = app_config.get('api', {}).get('allowed_image_types', [
        'image/jpeg', 'image/png', 'image/bmp'
    ])
    return file.content_type in allowed_types


def validate_audio_file(file: UploadFile) -> bool:
    """Validate audio file type."""
    allowed_types = app_config.get('api', {}).get('allowed_audio_types', [
        'audio/wav', 'audio/mpeg', 'audio/flac'
    ])
    return file.content_type in allowed_types


# Create FastAPI app
app = FastAPI(
    title="AI Gender & Age Prediction API",
    description="REST API for gender prediction and age estimation using deep learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    load_models()


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main web interface."""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return JSONResponse(
            content={
                "message": "AI Gender & Age Prediction API",
                "version": "1.0.0",
                "docs": "/docs",
                "web_interface": "Web interface not found. Please ensure static/index.html exists."
            }
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded={
            "visual": visual_engine is not None,
            "audio": audio_engine is not None
        },
        version="1.0.0"
    )


@app.post("/predict/visual", response_model=PredictionResponse)
async def predict_visual(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Predict gender and age from image.
    
    Args:
        file: Image file (JPEG, PNG, BMP)
        
    Returns:
        Prediction results
    """
    if visual_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Visual model not available"
        )
    
    # Reset file pointer
    file.file.seek(0)
    
    # Validate file
    if not validate_file_size(file):
        raise HTTPException(
            status_code=413,
            detail="File size too large"
        )
    
    if not validate_image_file(file):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed types: {app_config.get('api', {}).get('allowed_image_types', [])}"
        )
    
    # Save uploaded file temporarily
    temp_file_path = None
    try:
        # Create temporary file
        suffix = Path(file.filename).suffix if file.filename else '.jpg'
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file_path = temp_file.name
        
        # Write uploaded file content
        file.file.seek(0)
        content = file.file.read()
        temp_file.write(content)
        temp_file.close()
        
        # Make prediction
        result = visual_engine.predict(temp_file_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        return PredictionResponse(**result)
        
    except Exception as e:
        # Clean up on error
        if temp_file_path:
            background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/audio", response_model=PredictionResponse)
async def predict_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Predict gender and age from audio.
    
    Args:
        file: Audio file (WAV, MP3, FLAC)
        
    Returns:
        Prediction results
    """
    if audio_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Audio model not available"
        )
    
    # Reset file pointer
    file.file.seek(0)
    
    # Validate file
    if not validate_file_size(file):
        raise HTTPException(
            status_code=413,
            detail="File size too large"
        )
    
    if not validate_audio_file(file):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed types: {app_config.get('api', {}).get('allowed_audio_types', [])}"
        )
    
    # Save uploaded file temporarily
    temp_file_path = None
    try:
        # Create temporary file
        suffix = Path(file.filename).suffix if file.filename else '.wav'
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file_path = temp_file.name
        
        # Write uploaded file content
        file.file.seek(0)
        content = file.file.read()
        temp_file.write(content)
        temp_file.close()
        
        # Make prediction
        result = audio_engine.predict(temp_file_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        return PredictionResponse(**result)
        
    except Exception as e:
        # Clean up on error
        if temp_file_path:
            background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch/visual")
async def predict_batch_visual(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """
    Batch prediction for multiple images.
    
    Args:
        files: List of image files
        
    Returns:
        Batch prediction results
    """
    if visual_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Visual model not available"
        )
    
    if len(files) > 10:  # Limit batch size
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 files allowed per batch"
        )
    
    temp_files = []
    results = []
    
    try:
        # Process each file
        for file in files:
            file.file.seek(0)
            
            # Validate file
            if not validate_file_size(file):
                results.append({
                    'filename': file.filename,
                    'error': 'File size too large'
                })
                continue
            
            if not validate_image_file(file):
                results.append({
                    'filename': file.filename,
                    'error': 'Unsupported file type'
                })
                continue
            
            # Save temporarily
            suffix = Path(file.filename).suffix if file.filename else '.jpg'
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_file_path = temp_file.name
            temp_files.append(temp_file_path)
            
            file.file.seek(0)
            content = file.file.read()
            temp_file.write(content)
            temp_file.close()
            
            # Make prediction
            try:
                result = visual_engine.predict(temp_file_path)
                result['filename'] = file.filename
                results.append(result)
            except Exception as e:
                results.append({
                    'filename': file.filename,
                    'error': str(e)
                })
        
        # Schedule cleanup
        for temp_file_path in temp_files:
            background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        return {
            'batch_size': len(files),
            'results': results,
            'successful': len([r for r in results if 'error' not in r]),
            'failed': len([r for r in results if 'error' in r])
        }
        
    except Exception as e:
        # Clean up on error
        for temp_file_path in temp_files:
            background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/models/info")
async def get_models_info():
    """Get information about loaded models."""
    info = {
        'visual': {
            'loaded': visual_engine is not None,
            'config': app_config.get('visual', {}) if visual_engine else None
        },
        'audio': {
            'loaded': audio_engine is not None,
            'config': app_config.get('audio', {}) if audio_engine else None
        }
    }
    
    return info


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=None
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler."""
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc)
        ).dict()
    )


if __name__ == "__main__":
    # Get configuration from environment variables
    host = os.environ.get('API_HOST', '0.0.0.0')
    port = int(os.environ.get('API_PORT', 8000))
    reload = os.environ.get('API_RELOAD', 'false').lower() == 'true'
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )