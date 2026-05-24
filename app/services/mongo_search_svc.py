from app.core.database import get_db
from app.services.embedding_svc import embedding_service
import asyncio
import logging

logger = logging.getLogger(__name__)

class MongoSearchService:
    async def semantic_search(self, query: str, limit: int = 5) -> list[dict]:
        """Tìm kiếm ngữ nghĩa (Dense Retrieval) sử dụng Vector Search"""
        db = get_db()
        if db is None:
            return []
            
        # Bước 1: Biến câu search của user thành Vector (is_query=True)
        query_vector = await embedding_service.generate_embedding_async(query, is_query=True)
        
        # Bước 2: Viết pipeline $vectorSearch
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",      # Tên index đã tạo trên Atlas
                    "path": "embedding",          # Tên cột chứa vector trong DB
                    "queryVector": query_vector,  # Vector câu hỏi
                    "numCandidates": limit * 10,  # Số ứng viên xét duyệt (Thường = limit * 10)
                    "limit": limit                # Số kết quả trả về
                }
            },
            {
                # Bước 3: Lọc bỏ cái mảng vector dài ngoằng đi cho nhẹ API, lấy thêm điểm score
                "$project": {
                    "_id": 0,
                    "embedding": 0, # Không trả về vector 384 chiều
                    "score": {"$meta": "vectorSearchScore"} # Lấy điểm tương đồng
                }
            }
        ]
        
        try:
            cursor = db["products"].aggregate(pipeline)
            results = await cursor.to_list(length=limit)
            return results
        except Exception as e:
            logger.error(f"Lỗi khi chạy Vector Search (Kiểm tra xem vector_index đã được tạo trên Atlas chưa): {e}")
            # Dự phòng trả về rỗng nếu chưa cấu hình Index Atlas Vector Search
            return []

    async def keyword_search(self, query: str, limit: int = 5) -> list[dict]:
        """Tìm kiếm từ khóa truyền thống (Sparse Retrieval) sử dụng Text Index hoặc Regex"""
        db = get_db()
        if db is None:
            return []

        results = []
        try:
            # Thử sử dụng toán tử $text (yêu cầu tạo Text Index trước)
            cursor = db["products"].find(
                {"$text": {"$search": query}},
                {"score": {"$meta": "textScore"}, "embedding": 0, "_id": 0}
            ).sort([("score", {"$meta": "textScore"})])
            results = await cursor.to_list(length=limit)
        except Exception as e:
            logger.warning(f"Lỗi truy vấn Text Index (Có thể chưa chạy seed_data): {e}")

        # Fallback sang tìm kiếm Regex trên tiêu đề nếu không ra kết quả
        if not results:
            words = [w.strip() for w in query.split() if len(w.strip()) > 1]
            if words:
                regex_pattern = "|".join(words)
                try:
                    cursor = db["products"].find(
                        {"title": {"$regex": regex_pattern, "$options": "i"}},
                        {"embedding": 0, "_id": 0}
                    )
                    results = await cursor.to_list(length=limit)
                    # Gán điểm score giả lập cho kết quả regex
                    for doc in results:
                        doc["score"] = 0.5
                except Exception as e:
                    logger.error(f"Lỗi tìm kiếm Regex: {e}")
        
        return results

    async def hybrid_search(self, query: str, limit: int = 5, k: int = 60) -> list[dict]:
        """Tìm kiếm lai (Hybrid Search) kết hợp Vector & Keyword Search bằng Reciprocal Rank Fusion (RRF)"""
        # Thu thập ứng viên rộng hơn giới hạn limit để thực hiện xếp hạng lại
        retrieval_limit = limit * 4  # Tăng lên x4 để reranker có nhiều ứng viên hơn
        
        # Chạy song song Vector Search và Keyword Search
        vector_task = self.semantic_search(query, limit=retrieval_limit)
        keyword_task = self.keyword_search(query, limit=retrieval_limit)
        
        vector_results, keyword_results = await asyncio.gather(vector_task, keyword_task)
        
        rrf_scores = {}
        document_map = {}
        
        # 1. Chấm điểm kết quả Vector Search
        for rank, doc in enumerate(vector_results, 1):
            doc_id = doc["product_id"]
            document_map[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
            
        # 2. Chấm điểm kết quả Keyword Search
        for rank, doc in enumerate(keyword_results, 1):
            doc_id = doc["product_id"]
            if doc_id not in document_map:
                document_map[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
            
        # Nếu cả 2 đều rỗng, thử trả về danh sách ngẫu nhiên hoặc rỗng
        if not rrf_scores:
            db = get_db()
            if db is not None:
                cursor = db["products"].find({}, {"_id": 0, "embedding": 0})
                return await cursor.to_list(length=limit)
            return []

        # 3. Sắp xếp giảm dần theo điểm RRF
        sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        hybrid_results = []
        seen_titles = set()  # Theo dõi title để khử trùng lặp
        for doc_id in sorted_doc_ids:
            if len(hybrid_results) >= limit:
                break
            doc = dict(document_map[doc_id])
            title = doc.get("title", "").strip().lower()
            if title in seen_titles:
                continue  # Bỏ qua sản phẩm có tên trùng
            seen_titles.add(title)
            doc["score"] = rrf_scores[doc_id]  # Ghi đè score bằng điểm lai RRF
            hybrid_results.append(doc)

        return hybrid_results

mongo_search_svc = MongoSearchService()