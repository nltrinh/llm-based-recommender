from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

class Database:
    client: AsyncIOMotorClient = None
    db = None

db_config = Database()

async def connect_to_mongo():
    """Hàm chạy khi khởi động server"""
    logger.info("Đang kết nối tới MongoDB Atlas...")
    try:
        db_config.client = AsyncIOMotorClient(settings.MONGODB_URI)
        db_config.db = db_config.client[settings.DATABASE_NAME]
        logger.info("Kết nối MongoDB thành công!")
    except Exception as e:
        logger.error(f"Lỗi kết nối MongoDB: {e}")

async def close_mongo_connection():
    """Hàm chạy khi tắt server"""
    if db_config.client is not None:
        db_config.client.close()
        logger.info("Đã đóng kết nối MongoDB.")

def get_db():
    """Hàm này sẽ được inject vào các API endpoint để gọi database"""
    return db_config.db
