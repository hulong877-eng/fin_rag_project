import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """应用配置"""
    
    # 应用配置
    APP_NAME = "金融制度问答系统"
    APP_VERSION = "1.0.0"
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    
    # 服务器配置
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8000))
    
    # LLM 配置（通义千问）
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")  # 纯文本模型
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v1")  # 通义千问 embedding
    
    # 向量数据库配置
    VECTOR_DIM = 1536  # text-embedding-v1 的维度是 1536
    FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./data/faiss_index")
    
    # RAG 配置
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
    TOP_K = int(os.getenv("TOP_K", 3))
    
    # 文件上传配置
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}