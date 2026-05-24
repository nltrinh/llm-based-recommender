import asyncio
import logging
import os
import csv
import json
import re
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings
from app.services.embedding_svc import embedding_service

# Cấu hình log tiến trình
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BATCH_SIZE = 100

def get_data_file():
    """Lấy file Lazada từ thư mục data"""
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    if not os.path.exists(data_dir):
        logger.error("Thư mục data không tồn tại.")
        return None
    
    file_path = os.path.join(data_dir, 'LazadaProductData.json')
    if not os.path.exists(file_path):
        logger.error("Không tìm thấy file LazadaProductData.json trong thư mục data.")
        return None
    return file_path

def parse_price(val):
    """Chuyển chuỗi '31.490.000 ₫' thành 31490000"""
    if not val:
        return 0
    try:
        clean_str = str(val).replace('.', '').replace(',', '').replace('₫', '').replace(' ', '').strip()
        return int(clean_str)
    except:
        return 0

def parse_reviews(val):
    """Chuyển '45 đánh giá' thành 45, 'Không có đánh giá' thành 0"""
    if not val or 'không' in str(val).lower():
        return 0
    try:
        numbers = re.findall(r'\d+', str(val))
        if numbers:
            return int(numbers[0])
        return 0
    except:
        return 0

def fix_image_url(url):
    """Thêm https: nếu url bắt đầu bằng //"""
    if not url:
        return ""
    if str(url).startswith('//'):
        return f"https:{url}"
    return url

def read_dataset(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return [data]
    except Exception as e:
        logger.error(f"Lỗi khi đọc file JSON: {e}")
        return []

async def seed_data():
    filepath = get_data_file()
    if not filepath:
        return

    logger.info(f"Đang đọc dataset từ: {filepath}")
    raw_data = read_dataset(filepath)
    if not raw_data:
        logger.warning("Dataset rỗng hoặc lỗi!")
        return

    logger.info(f"Tổng cộng {len(raw_data)} records được tìm thấy. Bắt đầu xử lý Lazada Data...")

    logger.info("Đang kết nối MongoDB...")
    client = AsyncIOMotorClient(settings.MONGODB_URI)
    db = client[settings.DATABASE_NAME]
    collection = db["products"]

    # Xóa dữ liệu cũ
    await collection.delete_many({})
    logger.info("Đã xóa sạch dữ liệu cũ trong collection 'products'.")

    logger.info("Đang load model E5-small...")
    embedding_service.load_model()

    batch = []
    total_inserted = 0
    skipped = 0

    for idx, item in enumerate(raw_data):
        try:
            title = str(item.get("p_name", "")).strip()
            # Dữ liệu Lazada không có ID, ta tự tạo 1 ID duy nhất
            product_id = f"LAZ_{idx}"
            
            if not title:
                skipped += 1
                continue

            category = str(item.get("p_cate", "")).strip()
            brand = str(item.get("p_brand", "")).strip()
            seller_name = str(item.get("s_name", "")).strip()
            
            price = parse_price(item.get("p_price"))
            rating_average = float(item.get("p_rating", 0.0) or 0.0)
            review_count = parse_reviews(item.get("p_number_reviews"))
            image_url = fix_image_url(item.get("p_image"))

            metadata_text = f"Tên sản phẩm: {title} | Thương hiệu: {brand} | Danh mục: {category} | Nhà bán hàng: {seller_name} | Giá: {price} VND"
            
            description_ui = f"Thương hiệu: {brand} | Điểm: {rating_average} sao ({review_count} đánh giá) | Cửa hàng: {seller_name}"
            
            vector = embedding_service.generate_embedding_sync(metadata_text, is_query=False)
            
            doc = {
                "product_id": product_id,
                "title": title,
                "category": category,
                "brand": brand,
                "price": price,
                "rating_average": rating_average,
                "review_count": review_count,
                "seller_name": seller_name,
                "description": description_ui,
                "image_url": image_url,
                "metadata_text": metadata_text,
                "embedding": vector
            }

            batch.append(doc)

            if len(batch) >= BATCH_SIZE:
                await collection.insert_many(batch)
                total_inserted += len(batch)
                logger.info(f"Đã insert {total_inserted}/{len(raw_data)} sản phẩm Lazada...")
                batch = []

        except Exception as e:
            logger.warning(f"Lỗi ở record {idx}: {e}. Đã skip.")
            skipped += 1

    if batch:
        await collection.insert_many(batch)
        total_inserted += len(batch)
        logger.info(f"Đã insert {total_inserted}/{len(raw_data)} sản phẩm Lazada...")

    # Tạo chỉ mục văn bản (Text Index) phục vụ Hybrid Search
    logger.info("Đang tạo chỉ mục văn bản (text index) trên collection 'products'...")
    await collection.create_index([
        ("title", "text"),
        ("brand", "text"),
        ("category", "text"),
        ("description", "text")
    ], name="products_text_index")

    logger.info("Đã hoàn thành việc tạo các chỉ mục.")

    logger.info(f"Seed hoàn tất! Thành công: {total_inserted}. Bỏ qua: {skipped}.")
    client.close()

if __name__ == "__main__":
    asyncio.run(seed_data())