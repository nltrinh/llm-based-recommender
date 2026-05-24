from pydantic import BaseModel
from typing import List
from typing import Optional

class EmbeddingRequest(BaseModel):
    text: str
    is_query: bool = False

class EmbeddingResponse(BaseModel):
    text: str
    dimension: int
    vector: List[float]

class ProductItem(BaseModel):
    product_id: str
    title: str
    category: str
    price: int
    description: str
    image_url: Optional[str] = None
    score: Optional[float] = None # Độ tương đồng Cosine

class ProductSearchResponse(BaseModel):
    query: str
    results: List[ProductItem]

class RecommendationResponse(BaseModel):
    query: str
    ai_message: str # Câu trả lời của Gemini
    products: List[ProductItem] # Danh sách sản phẩm thô để NextJS vẽ UI
