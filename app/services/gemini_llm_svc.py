import google.generativeai as genai
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

# Cấu hình API Key cho Google Gemini
genai.configure(api_key=settings.GEMINI_API_KEY)

class GeminiLLMService:
    def __init__(self):
        # Sử dụng model gemini-2.5-flash cực nhanh và thông minh
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    async def generate_recommendation_response(
        self, 
        user_query: str, 
        top_products: list[dict]
    ) -> str:
        """
        Nhận câu hỏi của user, danh sách top sản phẩm (đã qua Vector/Hybrid Search & Reranking).
        Dùng LLM để phân tích và trả về câu tư vấn mua sắm tự nhiên, khách quan.
        """
        # 1. Định dạng danh sách sản phẩm thành text để LLM dễ đọc
        if top_products:
            products_text = ""
            for i, p in enumerate(top_products, 1):
                rating = p.get('rating_average', 0)
                reviews = p.get('review_count', 0)
                rating_str = f"{rating} sao ({reviews} đánh giá)" if reviews > 0 else "Chưa có đánh giá"
                products_text += (
                    f"{i}. Tên: {p.get('title')} | Thương hiệu: {p.get('brand')} "
                    f"| Giá: {p.get('price')} VND | Đánh giá: {rating_str} "
                    f"| Mô tả: {p.get('description')}\n"
                )
        else:
            products_text = "Hệ thống KHÔNG tìm thấy sản phẩm nào trong kho hàng phù hợp với yêu cầu này."

        # 3. Xây dựng Prompt chuyên nghiệp tư vấn mua sắm (Chống ảo giác + Ép lý luận)
        prompt = f"""
Bạn là một trợ lý tư vấn mua sắm AI thân thiện, chuyên nghiệp và nhiệt tình.
Nhiệm vụ của bạn là dựa vào DANH SÁCH SẢN PHẨM bên dưới để tư vấn cho khách hàng.

QUY TẮC BẮT BUỘC:
1. CHỈ ĐƯỢC PHÉP gợi ý các sản phẩm có trong DANH SÁCH SẢN PHẨM ỨNG VIÊN bên dưới. Tuyệt đối không tự bịa ra sản phẩm không có trong danh sách.
2. Nếu hệ thống báo KHÔNG tìm thấy sản phẩm phù hợp trong kho hàng của chúng tôi, hãy lịch sự thông báo cho khách hàng biết rằng cửa hàng hiện chưa kinh doanh mặt hàng này. Hãy đưa ra lời khuyên hoặc định hướng chung hữu ích và thân thiện.
3. Nếu có sản phẩm phù hợp, hãy chọn ra 1 hoặc 2 sản phẩm tốt nhất để gợi ý.
4. Giải thích rõ ràng nhưng ngắn gọn tại sao sản phẩm đó lại phù hợp (Dựa vào mô tả, thương hiệu và giá tiền của sản phẩm).
5. Viết bằng tiếng Việt tự nhiên, ngắt nghỉ rõ ràng, xưng "mình" và gọi khách hàng là "bạn".
6. **NGHIÊM CẤM** tự bịa đặt hoặc suy đoán bất kỳ thông số nào (số sao, số đánh giá, thông số kỹ thuật) không có trong danh sách sản phẩm bên dưới. Chỉ được nhắc đến rating/số đánh giá nếu thông tin đó được cung cấp rõ ràng trong danh sách.

DANH SÁCH SẢN PHẨM ỨNG VIÊN (Đã qua bộ lọc và sắp xếp):
{products_text}

NHU CẦU HIỆN TẠI CỦA KHÁCH HÀNG:
"{user_query}"

CÂU TRẢ LỜI CỦA BẠN:
"""
        try:
            # Dùng hàm async của SDK để không block server
            response = await self.model.generate_content_async(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Lỗi khi gọi Gemini API: {e}")
            return "Xin lỗi, hệ thống tư vấn AI đang gặp sự cố. Bạn vui lòng xem tạm danh sách sản phẩm bên dưới nhé."

gemini_llm_svc = GeminiLLMService()