import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


class Config:
    # 服务
    APP_NAME = "金融制度问答系统"
    APP_VERSION = "1.2.2"
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    HOST = os.getenv("HOST")
    PORT = int(os.getenv("PORT"))

    ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "False").lower() == "true"
    RERANKER_MODEL_PATH = os.getenv("RERANKER_MODEL_PATH", "./local_models/bge-reranker-base")
    # 模型
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
    LLM_MODEL = os.getenv("LLM_MODEL")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
    VECTOR_DIM = int(os.getenv("VECTOR_DIM"))

    # RAG
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
    TOP_K = int(os.getenv("TOP_K"))
    BM25_RRF_K = int(os.getenv("BM25_RRF_K"))
    MIN_RRF_SCORE = float(os.getenv("MIN_RRF_SCORE"))
    TAG_EMBEDDING_THRESHOLD = float(os.getenv("TAG_EMBEDDING_THRESHOLD", "0.6"))

    # 文件
    UPLOAD_DIR = os.getenv("UPLOAD_DIR")
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE"))
    ALLOWED_EXTENSIONS = set(os.getenv("ALLOWED_EXTENSIONS").split(","))

    # 存储
    FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH")
    BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH")

    # 文档切片配置（百炼专用API）
    OVERLAP_SIZE = int(os.getenv("OVERLAP_SIZE", "50"))     # 重叠字符数，默认50
  

    # 数据库
    DB_HOST = os.getenv("DB_HOST")
    DB_PORT = os.getenv("DB_PORT")
    DB_USER = os.getenv("DB_USER")
    DB_PASS = os.getenv("DB_PASS")
    DB_NAME = os.getenv("DB_NAME")

    ALIYUN_ACCESS_KEY_ID = os.getenv("ALIYUN_ACCESS_KEY_ID")
    ALIYUN_ACCESS_KEY_SECRET = os.getenv("ALIYUN_ACCESS_KEY_SECRET")

    DOCMIND_LLM_ENHANCEMENT = os.getenv("DOCMIND_LLM_ENHANCEMENT", "False").lower() == "true"
    DOCMIND_ENHANCEMENT_MODE = os.getenv("DOCMIND_ENHANCEMENT_MODE", "")

config = Config()