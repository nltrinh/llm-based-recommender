# Ứng Dụng Mô Hình Ngôn Ngữ Lớn (LLM) Trong Hệ Gợi Ý (Conversational RecSys)

Dự án này là một **Hệ tư vấn mua sắm hội thoại (Conversational Recommender System)** ứng dụng Mô hình Ngôn ngữ Lớn (LLM) kết hợp cùng kiến trúc RAG (Retrieval-Augmented Generation) tiên tiến. 

Hệ thống cho phép người dùng tìm kiếm và nhận tư vấn sản phẩm bằng ngôn ngữ tự nhiên (VD: *"Tìm quà cho bạn gái dịp sinh nhật tầm 1 triệu"*). AI không chỉ tìm kiếm đúng sản phẩm mà còn đóng vai nhân viên tư vấn giải thích lý do tại sao sản phẩm đó phù hợp với nhu cầu của khách hàng.

---

## 🌟 Điểm nổi bật (Features)

Hệ thống sở hữu **Pipeline AI 5 bước** chuyên sâu:

1. **Query Rewriting (Viết lại truy vấn):** Sử dụng LLM (Gemini) để chuẩn hóa các câu hỏi mơ hồ hoặc phức tạp của người dùng thành từ khóa tìm kiếm tối ưu.
2. **Hybrid Search:** Truy xuất dữ liệu đa luồng kết hợp **Vector Search** (Tìm kiếm ngữ nghĩa) và **Text Search** (Tìm kiếm từ khóa) qua MongoDB Atlas. Sử dụng thuật toán RRF để gộp kết quả.
3. **Deep Re-ranking (Tái xếp hạng):** Sử dụng mô hình Cross-Encoder (`ms-marco-TinyBERT-L-2-v2`) để đo lường độ tương đồng ngữ nghĩa chính xác tuyệt đối giữa truy vấn và thông tin sản phẩm, kết hợp thuật toán cộng điểm uy tín (Rating/Review bonus).
4. **Smart Price Filtering (Bộ lọc giá thông minh):** Sử dụng Regex để đọc hiểu các mệnh giá tiền Việt Nam (VD: *"dưới 2 triệu"*, *"tầm 500k"*) ngay trong câu nói của người dùng và lọc danh sách.
5. **Anti-Hallucination LLM Generator (Chống ảo giác):** Sử dụng Gemini 2.5 Flash để sinh ra câu trả lời tư vấn bán hàng tự nhiên, nhưng bị ép buộc (Prompt Engineering) **chỉ được phép tư vấn những sản phẩm có thật** được truy xuất từ Database.

---

## 🛠️ Công nghệ sử dụng (Tech Stack)

- **Backend:** Python, FastAPI, Motor (Async MongoDB).
- **Trí tuệ nhân tạo (AI):** 
  - `google-generativeai` (Gemini API cho LLM Generator & Query Rewriting)
  - `sentence-transformers` (Tạo Vector Embedding & Cross-Encoder Reranking)
  - `PyTorch`
- **Database:** MongoDB Atlas (Lưu trữ và Vector Database).
- **Frontend:** Next.js, React, Tailwind CSS.

---

## 🚀 Cài đặt và Chạy cục bộ (Local Setup)

### 1. Yêu cầu hệ thống
- Node.js >= 18.x
- Python >= 3.10
- Tài khoản MongoDB Atlas (có cấu hình Vector Search Index)
- Gemini API Key

### 2. Thiết lập Môi trường
Tạo file `.env` ở thư mục gốc và điền các thông tin sau:
```env
PROJECT_NAME="RecSys LLM API"
VERSION="1.0.0"
MONGODB_URI="mongodb+srv://<username>:<password>@<cluster>.mongodb.net/"
DATABASE_NAME="recsys_db"
GEMINI_API_KEY="AIzaSy..."
```

### 3. Chạy Backend (FastAPI)
```bash
# Tạo môi trường ảo và cài đặt thư viện
python -m venv venv
venv\Scripts\activate      # Dành cho Windows
# source venv/bin/activate # Dành cho MacOS/Linux

pip install -r requirements.txt

# Khởi chạy server
python -m uvicorn app.main:app --reload --port 8000
```
> **Lưu ý:** Trong lần khởi chạy đầu tiên, Backend sẽ cần khoảng 1 phút để tải các trọng số (weights) của mô hình `sentence-transformers` về máy.

### 4. Chạy Frontend (Next.js)
```bash
cd frontend
npm install
npm run dev
```
Frontend sẽ chạy tại: `http://localhost:3000`

---

## 📚 Đồ án / Nghiên cứu
Dự án này là minh chứng thực tế cực kỳ hiệu quả để chứng minh sức mạnh của **LLM** khi kết hợp vào **Recommender Systems**. Nó giải quyết được bài toán Cold-start của hệ tư vấn truyền thống và loại bỏ hoàn toàn căn bệnh "Ảo giác" (bịa sản phẩm) của các Chatbot AI thông thường.
