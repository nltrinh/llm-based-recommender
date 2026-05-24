from app.services.embedding_svc import embedding_service

# Load model thủ công
embedding_service.load_model()

text = "Giày thể thao nam chạy bộ êm ái"

# Test với tư cách là dữ liệu lưu DB (passage)
vector_passage = embedding_service.generate_embedding_sync(text, is_query=False)

# Test với tư cách là câu hỏi của user (query)
vector_query = embedding_service.generate_embedding_sync(text, is_query=True)

print(f"Text gốc: {text}")
print(f"Số chiều vector: {len(vector_passage)}")
print(f"5 giá trị đầu tiên của vector passage: {vector_passage[:5]}")