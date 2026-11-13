from sqlalchemy import text
from app.db.database import engine

def test_supabase_connection():
    try:
        with engine.connect() as conn:
            # 1. Test basic connection
            result = conn.execute(text("SELECT 1")).scalar()
            print(f"✅ Connection successful! Ping returned: {result}")
            
            # 2. Verify the tables we just created in Supabase
            tables = conn.execute(text(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='public'"
            )).scalars().all()
            
            relevant_tables = [t for t in tables if t in ['documents', 'document_chunks']]
            print(f"✅ Found our tables: {', '.join(relevant_tables)}")
            
    except Exception as e:
        print(f"❌ Connection failed: {e}")

if __name__ == "__main__":
    test_supabase_connection()