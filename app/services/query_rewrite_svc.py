import google.generativeai as genai
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

genai.configure(api_key=settings.GEMINI_API_KEY)


class QueryRewriteService:
    """
    Dịch vụ viết lại và mở rộng câu truy vấn (Query Rewriting / Query Expansion).
    
    Mục tiêu: Chuyển câu hỏi thô của người dùng (có thể chứa từ viết tắt, teen code, 
    ngôn ngữ tự nhiên, lỗi chính tả...) thành một câu truy vấn chuẩn, giàu từ khóa
    để hệ thống Hybrid Search (Vector + Keyword) tìm kiếm chính xác hơn.
    
    Ví dụ:
      "dtdd màn rộng pin trâu"        → "điện thoại di động màn hình lớn pin dung lượng cao"
      "ao thun unisex giá sv"          → "áo thun unisex giá sinh viên rẻ"
      "quần bò skinny nam đen 29"      → "quần jean skinny nam màu đen size 29"
      "mua son cho gf giá 200"         → "son môi nữ giá khoảng 200000 đồng quà tặng"
      "laptop coder mạnh ram nhiều"    → "laptop lập trình viên cấu hình cao RAM lớn"
    """

    def __init__(self):
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    async def rewrite(self, raw_query: str) -> str:
        """
        Viết lại câu truy vấn thô thành câu tìm kiếm chuẩn hóa.
        Trả về câu gốc nếu Gemini gặp lỗi (fail-safe).
        """
        prompt = f"""Bạn là một hệ thống xử lý ngôn ngữ tự nhiên chuyên về thương mại điện tử Việt Nam.
Nhiệm vụ: Viết lại câu tìm kiếm sản phẩm của người dùng thành câu chuẩn hóa, đầy đủ, giàu từ khóa.

QUY TẮC QUAN TRỌNG:
1. Giải thích hết viết tắt: dtdd→điện thoại di động, sp→sản phẩm, sv→sinh viên, gf/bf→bạn gái/bạn trai, nt→nhắn tin, clb→câu lạc bộ, sz→size, đt→điện thoại, mv→music video (KHÔNG liên quan), v.v.
2. Mở rộng ngữ nghĩa sản phẩm: "pin trâu"→"pin dung lượng lớn", "màn rộng"→"màn hình lớn", "quần bò"→"quần jean", "son"→"son môi", "cồng kềnh"→"kích thước lớn".
3. Giữ lại và chuẩn hóa thông tin giá tiền: "200k"→"200000 VND", "2 tr"→"2000000 VND", "30 triệu"→"30000000 VND".
4. Giữ thông tin kích cỡ/size nếu có.
5. Nếu câu hỏi đã rõ ràng và đầy đủ, vẫn viết lại ngắn gọn theo chuẩn.
6. CHỈ trả về đúng câu tìm kiếm đã viết lại, KHÔNG giải thích, KHÔNG thêm bất kỳ gì khác.

CÂU TÌM KIẾM GỐC: "{raw_query}"

CÂU TÌM KIẾM ĐÃ VIẾT LẠI:"""

        try:
            response = await self.model.generate_content_async(prompt)
            rewritten = response.text.strip()
            # Bảo vệ: nếu kết quả rỗng hoặc quá dài bất thường → giữ câu gốc
            if not rewritten or len(rewritten) > 500:
                return raw_query
            logger.info(f"[QueryRewrite] '{raw_query}' → '{rewritten}'")
            return rewritten
        except Exception as e:
            logger.warning(f"[QueryRewrite] Lỗi khi viết lại query: {e}. Dùng câu gốc.")
            return raw_query


query_rewrite_svc = QueryRewriteService()
