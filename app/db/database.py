from sqlalchemy import create_engine
from app.core.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    pool_size=5,       
    max_overflow=10,   
    pool_pre_ping=True, 
)