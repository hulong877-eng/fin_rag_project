import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """应用配置"""
    
    # 应用配置
    APP_NAME = "金融制度问答系统"
    APP_VERSION = "1.0.2"               #版本
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    
    # 服务器配置
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8000))
    
    # LLM 配置（通义千问）
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen-turbo") 
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    
    # 向量数据库配置
    VECTOR_DIM = 1536
    FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./faiss_index")
    
    # RAG 配置
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
    TOP_K = int(os.getenv("TOP_K", 3))
    BM25_RRF_K = int(os.getenv("BM25_RRF_K", 60))
    MIN_RRF_SCORE = float(os.getenv("MIN_RRF_SCORE", 0.03))
    
    # 文件上传配置
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")          
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 限制单个文件最大10MB！
    ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}
    BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "./data/bm25_index.pkl")
    
    # PostgreSQL 配置
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASS = os.getenv("DB_PASS", "postgres")
    DB_NAME = os.getenv("DB_NAME", "fin_rag")