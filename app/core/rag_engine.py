from typing import List, Dict, Optional
import time  # 1. 导入 time 模块用于控制请求间隔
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
        """分批调用阿里云 Embedding API，每批不超过 25 条"""
        batch_size = 25
        all_embeddings = []
        
        # 计算总批次，方便打印进度
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            current_batch_num = i // batch_size + 1
            logger.info(f"正在向量化第 {current_batch_num}/{total_batches} 批数据，包含 {len(batch)} 个文本块...")
            
            try:
                resp = TextEmbedding.call(
                    model=self.embedding_model,
                    input=batch,
                    text_type="document"
                )
                if resp.status_code == 200:
                    all_embeddings.extend([item['embedding'] for item in resp.output['embeddings']])
                else:
                    raise Exception(f"API Error: {resp.code} - {resp.message}")
                
                # 2. 增加短暂休眠，防止触发阿里云 API 的 QPS 限流（429 错误）
                if i + batch_size < len(texts):  # 最后一批不需要休眠
                    time.sleep(0.2)
                    
            except Exception as e:
                logger.error(f"Embedding API 调用失败: {e}")
                raise
                
        return all_embeddings
    
    def add_documents_with_ids(self, chunks: List[str], chunk_ids: List[str], doc_id: str) -> List[int]:
        """
        添加文档块到知识库，返回每个 chunk 对应的 FAISS 索引（faiss_index）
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
        检索相关文档
        """
        if self.vector_store.count() == 0:
            return []
        
        # 查询时使用 text_type="query" 可获得更好效果
        query_embedding = self._get_embeddings([query])[0]
        results = self.vector_store.search(query_embedding, top_k, filter_doc_ids)
        return results