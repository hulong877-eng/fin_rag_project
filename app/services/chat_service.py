import time
import asyncio
from typing import Dict, List, Optional
from sqlalchemy import select
from app.core.rag_instance import rag_engine
from app.core.llm_client import LLMClient
from app.core.bm25_index import BM25Index
from app.config import Config
from app.database import AsyncSessionLocal
from app.models.orm import Chunk, Document, QaLog
from app.utils.logger import logger

class ChatService:
    
    def __init__(self):
        self.rag_engine = rag_engine
        self.llm_client = LLMClient()
        self.bm25 = BM25Index()
        if not self.bm25.load():
            logger.warning("BM25 索引未加载，将使用纯向量检索")
    
    async def _parallel_retrieve(
        self,
        question: str,
        top_k: int,
        filter_doc_ids: Optional[set] = None
    ) -> tuple:
        """
        并行执行 FAISS 向量检索和 BM25 检索。
        返回: (vector_results, bm25_results)
        - vector_results: [{"faiss_index": int, "score": float}] 列表
        - bm25_results: [(chunk_id, bm25_score), ...] 列表
        """
        # 注意：RAGEngine.retrieve 是同步方法，且内部有网络请求（embedding API），
        # 使用 asyncio.to_thread 将其放到线程池执行，避免阻塞事件循环。
        vector_task = asyncio.to_thread(
            self.rag_engine.retrieve,
            question,
            top_k * 3,   # 多取一些用于融合
            filter_doc_ids
        )
        # BM25Index.search 也是同步方法（内存操作），同样放到线程池
        bm25_task = asyncio.to_thread(
            self.bm25.search,
            question,
            top_k * 3
        )
        vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)
        return vector_results, bm25_results
    
    async def _hybrid_retrieve(
        self,
        question: str,
        top_k: int,
        filter_doc_ids: Optional[set] = None
    ) -> List[Dict]:
        # 1. 并行检索
        vector_results, bm25_results = await self._parallel_retrieve(question, top_k, filter_doc_ids)
        
        # 收集所有 faiss_index 和 chunk_id
        faiss_indices = [r['faiss_index'] for r in vector_results]
        bm25_chunk_ids = [cid for cid, _ in bm25_results]
        
        if not faiss_indices and not bm25_chunk_ids:
            return []
        
        # 2. 一次性数据库查询获取所需信息（包含 chunk.content 作为降级备用）
        async with AsyncSessionLocal() as db:
            from sqlalchemy import or_
            conditions = []
            if faiss_indices:
                conditions.append(Chunk.faiss_index.in_(faiss_indices))
            if bm25_chunk_ids:
                conditions.append(Chunk.id.in_(bm25_chunk_ids))
            if not conditions:
                return []
            stmt = (
                select(Chunk, Document.original_name)
                .join(Document, Chunk.doc_id == Document.id)
                .where(or_(*conditions))
            )
            result = await db.execute(stmt)
            rows = result.all()
        
        # 构建映射：faiss_index -> (chunk_id, parent_content, content, original_name)
        faiss_to_chunk = {}
        chunk_info = {}   # chunk_id -> (parent_content, content, original_name)
        for row in rows:
            chunk = row.Chunk
            orig_name = row.original_name
            chunk_info[chunk.id] = (chunk.parent_content, chunk.content, orig_name)
            if chunk.faiss_index != -1:
                faiss_to_chunk[chunk.faiss_index] = (chunk.id, chunk.parent_content, chunk.content, orig_name)
        
        # 3. 构建候选集：无条件加入 BM25 结果（即使 chunk_id 不在 chunk_info 中，也暂留 rank）
        candidates = {}
        # 向量结果
        for rank, v in enumerate(vector_results):
            faiss_idx = v['faiss_index']
            if faiss_idx in faiss_to_chunk:
                chunk_id, _, _, _ = faiss_to_chunk[faiss_idx]
                if chunk_id not in candidates:
                    candidates[chunk_id] = {}
                candidates[chunk_id]['vector_rank'] = rank + 1
        # BM25 结果：无条件添加，标记 bm25_rank
        for rank, (chunk_id, _) in enumerate(bm25_results):
            if chunk_id not in candidates:
                candidates[chunk_id] = {}
            candidates[chunk_id]['bm25_rank'] = rank + 1   # 即使后续查不到内容，暂时保留
        
        # 4. RRF 融合
        k = getattr(Config, 'BM25_RRF_K', 60)
        rrf_scores = {}
        for chunk_id, ranks in candidates.items():
            score = 0.0
            if 'vector_rank' in ranks:
                score += 1 / (k + ranks['vector_rank'])
            if 'bm25_rank' in ranks:
                score += 1 / (k + ranks['bm25_rank'])
            rrf_scores[chunk_id] = score
        
        # 5. 阈值过滤
        ##min_score = getattr(Config, 'MIN_RRF_SCORE', 0.03)
        ##filtered = [(cid, s) for cid, s in rrf_scores.items() if s >= min_score]
        ##if not filtered:
         ##   return []
        filtered = list(rrf_scores.items())
        
        sorted_chunks = sorted(filtered, key=lambda x: x[1], reverse=True)[:top_k]
        
        # 6. 构建上下文（此时必须从 chunk_info 中获取，缺失的丢弃）
        contexts = []
        for chunk_id, score in sorted_chunks:
            if chunk_id not in chunk_info:
                logger.warning(f"候选子块 {chunk_id} 未在数据库中查到，跳过")
                continue
            parent_content, child_content, orig_name = chunk_info[chunk_id]
            # 优先使用父块内容，若为空则降级为子块内容
            context_text = parent_content if parent_content else child_content
            if not context_text:
                logger.warning(f"子块 {chunk_id} 无任何内容，跳过")
                continue
            contexts.append({
                "content": context_text,
                "source": orig_name,
                "score": score
            })
        return contexts
    async def ask(
        self,
        question: str,
        top_k: int = Config.TOP_K,
        source: Optional[str] = None
    ) -> Dict:
        """非流式问答（支持混合检索 + 父子块映射）"""
        start_time = time.time()
        
        # 按 source 过滤文档 ID
        filter_doc_ids = None
        if source:
            async with AsyncSessionLocal() as db:
                stmt = select(Document.id).where(Document.source == source)
                result = await db.execute(stmt)
                filter_doc_ids = {row[0] for row in result.all()}
        
        contexts = await self._hybrid_retrieve(question, top_k, filter_doc_ids)
        
        if not contexts:
            answer = "抱歉，知识库中没有找到相关信息。"
        else:
            prompt, system_prompt = self.llm_client.build_rag_prompt(question, contexts)
            answer = self.llm_client.generate(prompt, system_prompt=system_prompt)
        
        processing_time = time.time() - start_time
        asyncio.create_task(self._log_qa(question, answer, contexts, processing_time))
        return {
            "question": question,
            "answer": answer,
            "sources": contexts,
            "processing_time": processing_time
        }



    async def ask_stream(self, question: str, top_k: int = Config.TOP_K, source: Optional[str] = None):
            start_time = time.time()
            
            # 修复：补充缺失的 filter_doc_ids 逻辑
            filter_doc_ids = None
            if source:
                async with AsyncSessionLocal() as db:
                    stmt = select(Document.id).where(Document.source == source)
                    result = await db.execute(stmt)
                    filter_doc_ids = {row[0] for row in result.all()}
            
            contexts = await self._hybrid_retrieve(question, top_k, filter_doc_ids)
            if not contexts:
                yield "抱歉，知识库中没有找到相关信息。"
                return
                
            prompt, system_prompt = self.llm_client.build_rag_prompt(question, contexts)
            full_answer = ""
            
            try:
                for chunk in self.llm_client.generate_stream(prompt, system_prompt=system_prompt):
                    full_answer += chunk
                    yield chunk
            except Exception as e:
                logger.error(f"流式生成中断: {e}")
            finally:
                # 确保日志记录（即使中断也记录已生成的部分）
                processing_time = time.time() - start_time
                asyncio.create_task(self._log_qa(question, full_answer, contexts, processing_time))
                
                # 发送参考资料（注意：如果客户端已断开，yield 可能再次抛出异常，可忽略）
                try:
                    yield "\n\n──────────────────\n📖 参考资料\n──────────────────\n"
                    for i, ctx in enumerate(contexts, 1):
                        source_name = ctx.get('source', '未知来源')
                        yield f"\n{i}. {source_name}\n"
                except Exception as e:
                    logger.debug(f"发送参考资料时客户端断开: {e}")



    
    
    async def _log_qa(self, question: str, answer: str, sources: List[Dict], processing_time: float):
        try:
            async with AsyncSessionLocal() as db:
                log_entry = QaLog(
                    question=question,
                    answer=answer,
                    sources=sources,
                    response_time=processing_time
                )
                db.add(log_entry)
                await db.commit()
        except Exception as e:
            logger.error(f"记录问答日志失败: {e}")
    
    def get_documents_count(self) -> int:
        return self.rag_engine.vector_store.count()