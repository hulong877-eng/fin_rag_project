from typing import List, Dict
import dashscope
from dashscope import TextEmbedding
from app.repository.vector_store import VectorStore
from app.config import Config
from app.utils.logger import logger

class RAGEngine:
    """RAG 检索引擎 - 使用阿里云 Embedding API"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        dashscope.api_key = Config.DASHSCOPE_API_KEY
        self.embedding_model = Config.EMBEDDING_MODEL  # 'text-embedding-v1'
        logger.info(f"使用 Embedding API: {self.embedding_model}")
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """调用阿里云 Embedding API 获取向量"""
        try:
            resp = TextEmbedding.call(
                model=self.embedding_model,
                input=texts,
                text_type="document"  # 对文档块使用 document 类型
            )
            if resp.status_code == 200:
                return [item['embedding'] for item in resp.output['embeddings']]
            else:
                raise Exception(f"API Error: {resp.code} - {resp.message}")
        except Exception as e:
            logger.error(f"Embedding API 调用失败: {e}")
            raise
    
    def add_documents(self, chunks: List[str], source: str) -> int:
        """添加文档到知识库"""
        if not chunks:
            return 0
        
        logger.info(f"正在为 {len(chunks)} 个文档块生成向量...")
        embeddings = self._get_embeddings(chunks)
        
        metadatas = [{"source": source} for _ in chunks]
        self.vector_store.add(embeddings, chunks, metadatas)
        
        logger.info(f"成功添加 {len(chunks)} 个文档块")
        return len(chunks)
    
    def retrieve(self, query: str, top_k: int = Config.TOP_K) -> List[Dict]:
        """检索相关文档"""
        if self.vector_store.count() == 0:
            return []
        
        # 查询时使用 text_type="query" 可获得更好效果
        query_embedding = self._get_embeddings([query])[0]
        results = self.vector_store.search(query_embedding, top_k)
        return results