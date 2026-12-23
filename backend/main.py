
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes.dataset import router as dataset_router
from routes.synthetic import router as synthetic_router
from routes.prediction import router as prediction_router
from routes.models import router as models_router
from routes.discovery import router as discovery_router
from routes import ghost
from routes import fusion
from routes import evaluation
from routes import custom_models
from routes import adaptive
from routes import explanation

app = FastAPI(
    title="BioDiscover AI",
    description=(
        "Adaptive Multimodal AI Platform "
        "for Biodiversity Discovery"
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(dataset_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to BioDiscover AI",
        "status": "Running"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "BioDiscover AI Backend"
    }
app.include_router(synthetic_router)
app.include_router(prediction_router)
app.include_router(models_router)
app.include_router(discovery_router)
app.include_router(ghost.router)
app.include_router(fusion.router)
app.include_router(evaluation.router)
app.include_router(custom_models.router)
app.include_router(adaptive.router)
app.include_router(explanation.router)