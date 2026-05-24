from sentence_transformers import CrossEncoder
import logging
import asyncio

logger = logging.getLogger(__name__)

class RerankService:
    def __init__(self):
        # Sử dụng model Cross-Encoder siêu nhẹ (~17MB) chạy nhanh trên CPU
        self.model_name = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
        self.model = None
        self.is_model_loaded = False
        self._lock = asyncio.Lock()

    def load_model(self):
        """Tải mô hình CrossEncoder bất đồng bộ an toàn"""
        if not self.is_model_loaded:
            try:
                logger.info(f"Đang tải Cross-Encoder model {self.model_name}...")
                self.model = CrossEncoder(self.model_name)
                self.is_model_loaded = True
                logger.info("Tải mô hình Cross-Encoder thành công!")
            except Exception as e:
                logger.warning(f"Không thể tải CrossEncoder {self.model_name} (Lỗi: {e}). Hệ thống sẽ tự động dùng thuật toán dự phòng Profile-based Reranking.")
                self.model = None
                self.is_model_loaded = True # Đánh dấu là đã thử tải để không thử lại nữa

    async def rerank(self, query: str, products: list[dict]) -> list[dict]:
        """
        Hàm tái xếp hạng chính.
        Sử dụng Cross-Encoder nếu có, kết hợp với điểm uy tín sản phẩm.
        """
        if not products:
            return []

        # Tải mô hình nếu chưa được gọi
        if not self.is_model_loaded:
            # Chạy load trong thread để không block event loop
            await asyncio.to_thread(self.load_model)

        # 1. Chạy chấm điểm Cross-Encoder hoặc thuật toán dự phòng
        scored_products = []
        if self.model:
            try:
                # Chuẩn bị cặp (query, document) cho Cross-Encoder
                # Document ở đây là metadata_text chứa nhiều thông tin sản phẩm nhất
                pairs = [[query, p.get("metadata_text", p.get("title", ""))] for p in products]
                
                # Dự đoán điểm số tương đồng ngữ nghĩa sâu (Deep Semantic Similarity)
                scores = await asyncio.to_thread(self.model.predict, pairs)
                
                for idx, product in enumerate(products):
                    # Copy để tránh thay đổi trực tiếp DB document gốc
                    p_copy = dict(product)
                    p_copy["rerank_base_score"] = float(scores[idx])
                    scored_products.append(p_copy)
            except Exception as e:
                logger.error(f"Lỗi khi chạy Cross-Encoder: {e}. Chuyển sang thuật toán dự phòng.")
                scored_products = [dict(p) for p in products]
                for p in scored_products:
                    # Gán điểm score thô ban đầu (từ vector search) làm base
                    p["rerank_base_score"] = p.get("score", 0.5)
        else:
            # Thuật toán dự phòng (MCDA - Multi-Criteria Decision Analysis Reranking)
            scored_products = [dict(p) for p in products]
            for p in scored_products:
                p["rerank_base_score"] = p.get("score", 0.5)

        # 2. Áp dụng trọng số chất lượng sản phẩm (Popularity/Rating Bonus)
        for p in scored_products:
            final_score = p["rerank_base_score"]
            
            # Càng có điểm rating cao và nhiều đánh giá thì càng uy tín
            rating = p.get("rating_average", 0.0)
            reviews = p.get("review_count", 0)
            popularity_bonus = (rating * 0.02) + (min(reviews, 100) * 0.001)
            final_score += popularity_bonus

            p["score"] = final_score  # Cập nhật lại score chính thức dùng để sắp xếp

        # 3. Sắp xếp lại danh sách sản phẩm theo score giảm dần
        scored_products.sort(key=lambda x: x["score"], reverse=True)
        return scored_products

rerank_svc = RerankService()
