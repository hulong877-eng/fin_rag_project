from typing import List, Dict, Optional
import dashscope
from dashscope import TextEmbedding
from app.repository.vector_store import VectorStore
from app.config import Config
from app.utils.logger import logger

class RAGEngine:
    """RAG 检索引擎 - 使用阿里云 Embedding API，适配 PostgreSQL + FAISS ID 映射"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        dashscope.api_key = Config.DASHSCOPE_API_KEY
        self.embedding_model = Config.EMBEDDING_MODEL  # 如 'text-embedding-v3'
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
    
    def add_documents_with_ids(self, chunks: List[str], chunk_ids: List[str], doc_id: str) -> List[int]:
        """
        添加文档块到知识库，返回每个 chunk 对应的 FAISS 索引（faiss_index）
        :param chunks: 文本块列表
        :param chunk_ids: 每个文本块在数据库中的 UUID（与 chunks 一一对应）
        :param doc_id: 所属文档的 UUID
        :return: 分配的 faiss_index 列表，顺序与 chunks 一致
        """
        if not chunks:
            return []
        
        logger.info(f"正在为 {len(chunks)} 个文档块生成向量...")
        embeddings = self._get_embeddings(chunks)
        
        # 调用 VectorStore.add，它会将向量加入 FAISS 并返回分配的索引列表
        faiss_indices = self.vector_store.add(embeddings, chunk_ids, doc_id)
        
        logger.info(f"成功添加 {len(chunks)} 个文档块，FAISS 索引范围: {min(faiss_indices)}~{max(faiss_indices)}")
        return faiss_indices
    
    def retrieve(self, query: str, top_k: int = Config.TOP_K, filter_doc_ids: Optional[set] = None) -> List[Dict]:
        """
        检索相关文档，返回结构：
        [{"faiss_index": int, "score": float}, ...]
        :param query: 用户问题
        :param top_k: 返回的最大数量
        :param filter_doc_ids: 可选，限制检索结果的 doc_id 集合，用于按来源/分类过滤
        """
        if self.vector_store.count() == 0:
            return []
        
        # 查询时使用 text_type="query" 可获得更好效果
        query_embedding = self._get_embeddings([query])[0]
        results = self.vector_store.search(query_embedding, top_k, filter_doc_ids)
        return results