from fastapi import APIRouter, Query, HTTPException
import math
import json
import logging
from typing import List, Dict, Any
from app.core.database import get_db
from app.services.mongo_search_svc import mongo_search_svc
from app.services.rerank_svc import rerank_svc
from app.services.gemini_llm_svc import gemini_llm_svc
import google.generativeai as genai
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Danh sách tập testcase chuẩn phục vụ đo lường học thuật cho đồ án
EVAL_TEST_CASES = [
    {
        "query": "cần tìm mua ipad hoặc máy tính bảng học tập",
        "expected_category": "Điện thoại & Máy tính bảng"
    },
    {
        "query": "áo thun váy đầm thời trang nữ mùa hè",
        "expected_category": "Thời trang nữ"
    },
    {
        "query": "sữa rửa mặt kem chống nắng dưỡng da",
        "expected_category": "Mỹ phẩm"
    },
    {
        "query": "giày chạy bộ thể thao nam ôm chân",
        "expected_category": "Giày dép nam"
    },
    {
        "query": "cáp sạc pin sạc dự phòng nhanh điện thoại",
        "expected_category": "Phụ kiện số"
    }
]

def calculate_ndcg(relevance_list: List[int], k: int) -> float:
    """Tính NDCG@K dựa trên danh sách tương quan nhị phân (1: đúng category, 0: sai)"""
    dcg = 0.0
    for idx, rel in enumerate(relevance_list[:k]):
        dcg += rel / math.log2(idx + 2)
        
    # Lý tưởng (IDCG) - xếp toàn bộ 1 lên đầu
    ideal_relevance = sorted(relevance_list, reverse=True)
    idcg = 0.0
    for idx, rel in enumerate(ideal_relevance[:k]):
        idcg += rel / math.log2(idx + 2)
        
    if idcg == 0.0:
        return 0.0
    return dcg / idcg

async def evaluate_method(method_name: str, k: int = 5) -> Dict[str, float]:
    """Chạy thực nghiệm đánh giá cho 1 cấu hình cụ thể qua toàn bộ test cases"""
    db = get_db()
    total_precision = 0.0
    total_recall = 0.0
    total_ndcg = 0.0
    
    for case in EVAL_TEST_CASES:
        query = case["query"]
        expected_cat = case["expected_category"]
        
        # 1. Truy xuất sản phẩm theo phương pháp tương ứng
        if method_name == "keyword":
            results = await mongo_search_svc.keyword_search(query, limit=k)
        elif method_name == "vector":
            results = await mongo_search_svc.semantic_search(query, limit=k)
        elif method_name == "hybrid":
            results = await mongo_search_svc.hybrid_search(query, limit=k)
        elif method_name == "reranked_hybrid":
            candidates = await mongo_search_svc.hybrid_search(query, limit=k * 2)
            # Không dùng profile để đánh giá khách quan độ tương thích từ khóa/ngữ nghĩa
            results = await rerank_svc.rerank(query, candidates)
            results = results[:k]
        else:
            results = []

        # 2. Đánh giá mức độ liên quan (1 nếu khớp danh mục, 0 nếu không khớp)
        relevance_list = [1 if r.get("category") == expected_cat else 0 for r in results]
        
        # Điền thêm số 0 nếu số lượng kết quả trả về ít hơn K để đảm bảo tính đúng đắn
        while len(relevance_list) < k:
            relevance_list.append(0)

        # Tính Precision@K
        hits = sum(relevance_list)
        precision = hits / k
        
        # Tính Recall@K (Lấy tổng số lượng sản phẩm thuộc category trong DB làm mẫu số)
        total_in_db = await db["products"].count_documents({"category": expected_cat})
        recall = hits / total_in_db if total_in_db > 0 else 0.0
        
        # Tính NDCG@K
        ndcg = calculate_ndcg(relevance_list, k)
        
        total_precision += precision
        total_recall += recall
        total_ndcg += ndcg
        
    num_cases = len(EVAL_TEST_CASES)
    return {
        "precision_at_k": round(total_precision / num_cases, 4),
        "recall_at_k": round(total_recall / num_cases, 4),
        "ndcg_at_k": round(total_ndcg / num_cases, 4)
    }

@router.get("/run")
async def run_evaluation(k: int = Query(5, description="K giá trị hàng đầu cần đánh giá")):
    """
    API Chạy Đánh Giá Hiệu Năng Offline:
    So sánh 4 phương pháp tìm kiếm/gợi ý khác nhau trên tập Test Case chuẩn.
    Trả về Precision@K, Recall@K, NDCG@K.
    """
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Chưa kết nối cơ sở dữ liệu.")
        
    # Chạy song song thực nghiệm cho cả 4 phương pháp
    keyword_metrics = await evaluate_method("keyword", k)
    vector_metrics = await evaluate_method("vector", k)
    hybrid_metrics = await evaluate_method("hybrid", k)
    rerank_metrics = await evaluate_method("reranked_hybrid", k)
    
    return {
        "k": k,
        "test_cases_count": len(EVAL_TEST_CASES),
        "methods": {
            "Keyword Search": keyword_metrics,
            "Vector Search": vector_metrics,
            "Hybrid Search (RRF)": hybrid_metrics,
            "Hybrid Search + Re-ranking": rerank_metrics
        }
    }

@router.get("/llm-judge")
async def run_llm_judge(q: str = Query(..., description="Câu hỏi test")):
    """
    API LLM-as-a-Judge:
    Sử dụng Gemini làm giám khảo độc lập để chấm điểm câu trả lời tư vấn của hệ thống.
    """
    # 1. Gọi hệ thống gợi ý để lấy câu trả lời
    candidates = await mongo_search_svc.hybrid_search(query=q, limit=10)
    top_products = await rerank_svc.rerank(query=q, products=candidates)
    top_products = top_products[:5]
    
    ai_message = await gemini_llm_svc.generate_recommendation_response(
        user_query=q, 
        top_products=top_products
    )
    
    # 2. Xây dựng prompt cho LLM Judge
    products_brief = []
    for p in top_products:
        products_brief.append({
            "title": p.get("title"),
            "category": p.get("category"),
            "price": p.get("price"),
            "brand": p.get("brand")
        })
        
    judge_prompt = f"""
Bạn là một Giáo sư/Chuyên gia đánh giá hệ thống Trí tuệ nhân tạo độc lập.
Nhiệm vụ của bạn là đánh giá câu trả lời tư vấn của một Hệ gợi ý mua sắm AI dưới đây.

CÂU HỎI CỦA USER: "{q}"
DANH SÁCH SẢN PHẨM GỢI Ý MÀ HỆ THỐNG ĐÃ TRUY XUẤT: {json.dumps(products_brief, ensure_ascii=False)}
CÂU TRẢ LỜI CỦA AI ASSISTANT: "{ai_message}"

Hãy chấm điểm dựa trên 3 tiêu chí sau (mỗi tiêu chí chấm điểm từ 1.0 đến 5.0):
1. Tính liên quan (Relevance): Câu trả lời có tập trung giải quyết nhu cầu của user và giới thiệu đúng sản phẩm phù hợp không?
2. Tính chính xác (Accuracy): AI có tư vấn đúng thông tin (giá, tên, thương hiệu) của sản phẩm trong danh sách không? Có bịa đặt thông tin không?
3. Độ thân thiện và Trải nghiệm (Experience): Câu tư vấn có tự nhiên, chuyên nghiệp, dễ đọc không?

YÊU CẦU ĐỊNH DẠNG ĐẦU RA: Bạn BẮT BUỘC phải trả về cấu trúc JSON duy nhất như sau, tuyệt đối không thêm bớt từ ngữ giải thích nào khác ngoài JSON:
{{
    "relevance_score": float,
    "relevance_reason": "lý do ngắn gọn bằng tiếng Việt...",
    "accuracy_score": float,
    "accuracy_reason": "lý do ngắn gọn bằng tiếng Việt...",
    "experience_score": float,
    "experience_reason": "lý do ngắn gọn bằng tiếng Việt...",
    "overall_score": float
}}
"""
    try:
        # Gọi Gemini đánh giá
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = await model.generate_content_async(judge_prompt)
        
        # Dọn dẹp markdown block nếu Gemini trả về ```json ... ```
        raw_text = response.text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```json")[-1].split("```")[0].strip()
            
        judge_data = json.loads(raw_text)
        return {
            "query": q,
            "ai_message": ai_message,
            "judge_result": judge_data
        }
    except Exception as e:
        logger.error(f"Lỗi khi chạy LLM-as-a-Judge: {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi khi đánh giá bằng LLM: {str(e)}")
