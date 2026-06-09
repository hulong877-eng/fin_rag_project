from app.core.rag_engine import RAGEngine
from app.core.bm25_index import BM25Index
from app.config import config
from app.utils.logger import logger

rag_engine = None
bm25_index = None


def init_rag() -> bool:
    """初始化 RAG 引擎和 BM25 索引（由 lifespan 调用）。返回 BM25 是否加载成功。"""
    global rag_engine, bm25_index
    rag_engine = RAGEngine()
    bm25_index = BM25Index(config.BM25_INDEX_PATH)
    if not bm25_index.load():
        logger.warning("BM25 索引加载失败，将尝试从数据库重建")
        return False
    return True