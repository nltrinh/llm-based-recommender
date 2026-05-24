from fastapi import APIRouter, Depends
from app.core.database import get_db

router = APIRouter()

@router.get("/")
async def health_check(db = Depends(get_db)):
    """API kiểm tra trạng thái hệ thống và Database"""
    try:
        # Gửi lệnh ping tới MongoDB
        await db.command("ping")
        db_status = "Connected"
    except Exception as e:
        db_status = f"Disconnected - Error: {str(e)}"

    return {
        "status": "OK",
        "database": db_status,
        "message": "Hệ thống Hybrid RecSys API đang hoạt động tốt!"
    }