from fastapi import APIRouter
from app.models.domain import EmbeddingRequest, EmbeddingResponse
from app.services.embedding_svc import embedding_service

router = APIRouter()

@router.post("/", response_model=EmbeddingResponse)
async def create_embedding(request: EmbeddingRequest):
    """
    API biến đoạn text thành vector 384 chiều.
    """
    vector = await embedding_service.generate_embedding_async(
        text=request.text, 
        is_query=request.is_query
    )
    
    return EmbeddingResponse(
        text=request.text,
        dimension=len(vector),
        vector=vector
    )