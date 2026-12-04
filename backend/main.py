
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.prediction import router as prediction_router
from backend.routes.dashboard import router as dashboard_router
from backend.database import Base, engine
from backend import database_models

# Create FastAPI application
app = FastAPI(
    title="FinGuard AI API",
    description="Customer Churn Prediction System",
    version="1.0.0"
)


# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routes
app.include_router(prediction_router)
app.include_router(dashboard_router)

# Initialize database tables
Base.metadata.create_all(bind=engine)

# Home route
@app.get("/")
def home():
    return {
        "message": "Welcome to FinGuard AI API",
        "status": "Running"
    }


# Health check route
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
