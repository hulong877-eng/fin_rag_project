from typing import List, Dict, Optional
import asyncio
import time
import dashscope
from dashscope import TextEmbedding
from app.repository.vector_store import VectorStore
from app.config import Config
from app.utils.logger import logger

class RAGEngine:
    """RAG 检索引擎 - 使用阿里云 Embedding API,适配 PostgreSQL + FAISS ID 映射"""

    def __init__(self):
        self.vector_store = VectorStore()
        dashscope.api_key = Config.DASHSCOPE_API_KEY
        self.embedding_model = Config.EMBEDDING_MODEL
        logger.info(f"使用 Embedding API: {self.embedding_model}")

    def _get_embeddings(self, texts: List[str], text_type: str = "document") -> List[List[float]]:
        """分批调用阿里云 Embedding API,每批不超过 25 条，带频控休息"""
        batch_size = 25
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            current_batch_num = i // batch_size + 1
            logger.info(f"正在向量化第 {current_batch_num}/{total_batches} 批数据，包含 {len(batch)} 个文本块...")

            try:
                resp = TextEmbedding.call(
                    model=self.embedding_model,
                    input=batch,
                    text_type=text_type
                )
                if resp.status_code == 200:
                    all_embeddings.extend([item['embedding'] for item in resp.output['embeddings']])
                else:
                    raise Exception(f"API Error: {resp.status_code} - {resp.message}")

                # 批次间短暂休息，防止触发 QPS 限制
                if i + batch_size < len(texts):
                    time.sleep(0.2)

            except Exception as e:
                logger.error(f"Embedding API 调用失败: {e}")
                raise

        return all_embeddings

    async def add_documents_with_ids(
        self, chunks: List[str], chunk_ids: List[str], doc_id: str
    ) -> List[int]:
        """添加文档块到知识库，返回每个 chunk 对应的 FAISS 索引"""
        if not chunks:
            return []

        loop = asyncio.get_running_loop()

        logger.info(f"正在为 {len(chunks)} 个文档块生成向量...")
        embeddings = await loop.run_in_executor(None, self._get_embeddings, chunks)

        # 异步批量写入（内部会缓冲区攒批，最后 flush 确保落盘）
        faiss_indices = self.vector_store.add(embeddings, chunk_ids, doc_id)

        # 关键：强制刷盘，避免缓冲区残留
        self.vector_store.flush()

        logger.info(
            f"成功添加 {len(chunks)} 个文档块，FAISS 索引范围: "
            f"{min(faiss_indices)}~{max(faiss_indices)}"
        )
        return faiss_indices

    async def retrieve(
        self, query: str, top_k: int = Config.TOP_K,
        filter_doc_ids: Optional[set] = None
    ) -> List[Dict]:
        """检索相关文档片段"""
        if self.vector_store.count() == 0:
            return []

        # 查询时使用 text_type="query" 可获得更好效果
        loop = asyncio.get_running_loop()
        query_embedding = (await loop.run_in_executor(
            None, self._get_embeddings, [query], "query"
        ))[0]
        results = await self.vector_store.search(query_embedding, top_k, filter_doc_ids)
        return results

    def delete_document(self, doc_id: str):
        """删除文档的所有向量（逻辑删除 + 刷盘）"""
        self.vector_store.delete_by_doc_id(doc_id)
        self.vector_store.flush()
        logger.info(f"文档 {doc_id} 的向量已逻辑删除")