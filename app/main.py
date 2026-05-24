from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.database import connect_to_mongo, close_mongo_connection
from app.api.v1.endpoints import health, embedding, products, recs, evaluation  # Import routers
from app.services.embedding_svc import embedding_service # Import service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Khởi động DB
    await connect_to_mongo()
    
    # Load AI model vào RAM ngay khi bật server (Tránh việc user đầu tiên phải đợi lâu)
    embedding_service.load_model()
    
    yield
    
    # Tắt server
    await close_mongo_connection()

app = FastAPI(
    title=settings.PROJECT_NAME, 
    version=settings.VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Đăng ký Routers
app.include_router(health.router, prefix="/api/v1/health", tags=["Health"])
app.include_router(embedding.router, prefix="/api/v1/embedding", tags=["Embedding"])
app.include_router(products.router, prefix="/api/v1/products", tags=["Products"]) 
app.include_router(recs.router, prefix="/api/v1/recs", tags=["AI Recommendations"]) 
app.include_router(evaluation.router, prefix="/api/v1/evaluation", tags=["Evaluation"]) 