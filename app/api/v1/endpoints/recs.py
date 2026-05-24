import re
from fastapi import APIRouter, Query
from app.models.domain import RecommendationResponse
from app.services.mongo_search_svc import mongo_search_svc
from app.services.gemini_llm_svc import gemini_llm_svc
from app.services.rerank_svc import rerank_svc
from app.services.query_rewrite_svc import query_rewrite_svc

router = APIRouter()


def extract_price_constraint(query: str):
    """
    Trích xuất ràng buộc giá từ câu truy vấn tiếng Việt.
    Trả về (min_price, max_price) tính bằng VND, hoặc (None, None) nếu không tìm thấy.
    
    Ví dụ hỗ trợ:
      "laptop 30 triệu"       → (21_000_000, 39_000_000)  # ±30%
      "điện thoại dưới 5tr"   → (0, 5_000_000)
      "đồng hồ trên 2 triệu"  → (2_000_000, None)
      "máy tính khoảng 15tr"  → (10_500_000, 19_500_000)  # ±30%
      "áo dưới 500k"          → (0, 500_000)
      "giày từ 300k đến 600k" → (300_000, 600_000)
    """
    q = query.lower()

    # Hệ số đơn vị tiền tệ tiếng Việt
    def to_vnd(value: float, unit: str) -> int:
        unit = unit.replace(" ", "")
        if "triệu" in unit or "tr" in unit or "trieu" in unit:
            return int(value * 1_000_000)
        if "nghìn" in unit or "ngàn" in unit or "k" in unit:
            return int(value * 1_000)
        return int(value)  # đồng hoặc không có đơn vị

    number_pattern = r"(\d+(?:[.,]\d+)?)"
    unit_pattern = r"\s*(triệu|trieu|tr\b|nghìn|ngàn|k\b|đồng|dong)?"

    # Trường hợp: "từ X đến Y" / "X - Y"
    range_match = re.search(
        number_pattern + unit_pattern + r"\s*(?:đến|den|-)\s*" + number_pattern + unit_pattern,
        q
    )
    if range_match:
        lo = float(range_match.group(1).replace(",", "."))
        lo_unit = range_match.group(2) or ""
        hi = float(range_match.group(3).replace(",", "."))
        hi_unit = range_match.group(4) or lo_unit
        return (to_vnd(lo, lo_unit), to_vnd(hi, hi_unit))

    # Trường hợp: "dưới X" / "không quá X" / "tối đa X" / "tầm X"
    upper_match = re.search(
        r"(?:dưới|duoi|không quá|khong qua|tối đa|toi da|max|dưới tầm|duoi tam)\s*" + number_pattern + unit_pattern,
        q
    )
    if upper_match:
        val = float(upper_match.group(1).replace(",", "."))
        unit = upper_match.group(2) or ""
        return (0, to_vnd(val, unit))

    # Trường hợp: "trên X" / "từ X trở lên" / "hơn X"
    lower_match = re.search(
        r"(?:trên|tren|từ|tu|hơn|hon|ít nhất|it nhat|min)\s*" + number_pattern + unit_pattern,
        q
    )
    if lower_match:
        val = float(lower_match.group(1).replace(",", "."))
        unit = lower_match.group(2) or ""
        return (to_vnd(val, unit), None)

    # Trường hợp: "khoảng X" / "tầm X" / "X triệu" / "X tr" (số đứng trước đơn vị)
    approx_match = re.search(
        r"(?:khoảng|khoang|tầm|tam|giá\s*)?\s*" + number_pattern + r"\s*(triệu|trieu|tr\b|nghìn|ngàn|k\b)",
        q
    )
    if approx_match:
        val = float(approx_match.group(1).replace(",", "."))
        unit = approx_match.group(2) or ""
        center = to_vnd(val, unit)
        # Dung sai ±30% quanh mức giá trung tâm
        return (int(center * 0.7), int(center * 1.3))

    return (None, None)


def apply_price_filter(products: list, min_price, max_price) -> list:
    """Lọc sản phẩm theo khoảng giá. Trả về danh sách đã lọc."""
    if min_price is None and max_price is None:
        return products  # Không có ràng buộc giá → giữ nguyên

    result = []
    for p in products:
        price = p.get("price", 0)
        if not isinstance(price, (int, float)) or price <= 0:
            continue  # Bỏ qua sản phẩm không có giá hợp lệ
        in_range = True
        if min_price is not None and price < min_price:
            in_range = False
        if max_price is not None and price > max_price:
            in_range = False
        if in_range:
            result.append(p)
    return result


@router.get("/chat", response_model=RecommendationResponse)
async def get_ai_recommendation(
    q: str = Query(..., description="Nhu cầu của khách hàng (VD: Tìm quà cho bạn gái)")
):
    """
    Pipeline RAG nâng cao 5 bước:
    1. [Query Rewriting]  Dùng Gemini viết lại câu hỏi thô thành câu chuẩn hóa.
    2. [Hybrid Search]   Tìm Top 10 ứng viên bằng Vector + Keyword Search (RRF).
    3. [Re-ranking]      Tái xếp hạng bằng Cross-Encoder + Rating Bonus.
    4. [Price Filter]    Lọc sản phẩm theo khoảng giá trong câu hỏi (nếu có).
    5. [LLM Generator]   Gemini sinh câu tư vấn tự nhiên dựa trên Top 5 sản phẩm.
    """
    # Bước 1: Query Rewriting - viết lại câu hỏi thô thành câu chuẩn hóa
    # Câu gốc (q) giữ lại để Gemini tư vấn tự nhiên, câu viết lại (search_query) dùng để tìm kiếm
    search_query = await query_rewrite_svc.rewrite(q)

    # Bước 2: Hybrid Search (RRF) trên câu đã được viết lại
    candidates = await mongo_search_svc.hybrid_search(query=search_query, limit=10)
    
    # Bước 3: Tái xếp hạng (Re-ranking) - Cross-Encoder trên câu gốc để đo độ khớp thực tế
    reranked_products = await rerank_svc.rerank(query=search_query, products=candidates)
    
    # Bước 4: Lọc bỏ các sản phẩm hoàn toàn không liên quan (ngưỡng Cross-Encoder < -2.5)
    filtered_products = []
    for p in reranked_products:
        is_relevant = True
        base_score = p.get("rerank_base_score")
        if base_score is not None:
            if base_score < -2.5:
                is_relevant = False
        else:
            if p.get("score", 0.5) < 0.15:
                is_relevant = False
        if is_relevant:
            filtered_products.append(p)

    # 4. Trích xuất ràng buộc giá từ câu hỏi và lọc thêm theo giá
    min_price, max_price = extract_price_constraint(q)
    price_filtered = apply_price_filter(filtered_products, min_price, max_price)

    top_products = price_filtered[:5]  # Lấy tối đa 5 sản phẩm khớp nhất

    # Bước 5: Sinh câu tư vấn tự nhiên bằng Gemini (dùng câu hỏi gốc của người dùng)
    ai_response = await gemini_llm_svc.generate_recommendation_response(
        user_query=q, 
        top_products=top_products
    )
    
    return RecommendationResponse(
        query=q,
        ai_message=ai_response,
        products=top_products
    )