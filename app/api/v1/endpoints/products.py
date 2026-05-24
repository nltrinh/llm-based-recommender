from fastapi import APIRouter, Query
from app.models.domain import ProductSearchResponse
from app.services.mongo_search_svc import mongo_search_svc

router = APIRouter()

@router.get("/search", response_model=ProductSearchResponse)
async def search_products(
    q: str = Query(..., description="Nhập câu tìm kiếm ngữ nghĩa"),
    limit: int = Query(5, description="Số lượng kết quả")
):
    """
    API tìm kiếm sản phẩm lai (Hybrid Search: Vector + Keyword).
    Ví dụ: 'Tôi muốn mua máy tính để học code'
    """
    results = await mongo_search_svc.hybrid_search(query=q, limit=limit)
    
    return ProductSearchResponse(
        query=q,
        results=results
    )