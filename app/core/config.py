from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "RecSys API"
    VERSION: str = "1.0.0"
    MONGODB_URI: str
    DATABASE_NAME: str
    GEMINI_API_KEY: str  

    class Config:
        env_file = ".env"

# Tạo một instance duy nhất để import dùng chung
settings = Settings()