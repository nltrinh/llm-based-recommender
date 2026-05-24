from sentence_transformers import SentenceTransformer
import asyncio
import logging

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.model_name = "intfloat/multilingual-e5-small"
        self.model = None

    def load_model(self):
        """Load model vào bộ nhớ. Chỉ gọi 1 lần khi khởi động app."""
        if self.model is None:
            logger.info(f"Đang tải embedding model {self.model_name} (Sẽ mất chút thời gian lần đầu)...")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Tải model thành công!")

    def generate_embedding_sync(self, text: str, is_query: bool = False) -> list[float]:
        """
        Hàm đồng bộ (sync) chuyển text thành vector.
        - MongoDB Atlas yêu cầu vector phải là list các số thực cơ bản (Python float).
        - Nếu để nguyên kiểu numpy.float32 của Pytorch, MongoDB sẽ báo lỗi khi insert.
        """
        if self.model is None:
            self.load_model()
            
        # Model E5 bắt buộc có tiền tố
        prefix = "query: " if is_query else "passage: "
        formatted_text = f"{prefix}{text}"
        
        # encode trả về mảng numpy, ta chuyển nó thành list[float]
        embedding = self.model.encode(formatted_text, normalize_embeddings=True)
        return embedding.tolist()

    async def generate_embedding_async(self, text: str, is_query: bool = False) -> list[float]:
        """
        Hàm bất đồng bộ (async). 
        Vì encode() là tác vụ tính toán nặng (CPU-bound), ta dùng asyncio.to_thread 
        để đẩy nó ra luồng khác, giúp FastAPI không bị nghẽn (không bị treo các user khác).
        """
        return await asyncio.to_thread(self.generate_embedding_sync, text, is_query)

# Khởi tạo một instance duy nhất (Singleton)
embedding_service = EmbeddingService()