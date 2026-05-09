import time
import asyncio
from typing import Dict, List, Optional, AsyncGenerator
from sqlalchemy import select, or_
from app.core.rag_instance import rag_engine
from app.core.llm_client import LLMClient
from app.core.bm25_index import BM25Index
from app.config import Config
from app.database import AsyncSessionLocal
from app.models.orm import Chunk, Document, QaLog
from app.services.reference_extractor import ReferenceExtractor
from app.utils.logger import logger


class ChatService:

    def __init__(self):
        self.rag_engine = rag_engine
        self.llm_client = LLMClient()
        self.bm25 = BM25Index()
        if not self.bm25.load():
            logger.warning("BM25 索引未加载，将使用纯向量检索")

    # ------------------- 精确条文查询 -------------------
    async def _exact_retrieve(self, logical_id: str) -> List[Dict]:
        """根据条文编号精确检索，并扩展父块与引用条款"""
        async with AsyncSessionLocal() as db:
            # 命中目标块（优先子块，也可能是父块）
            stmt = select(Chunk).where(Chunk.logical_id == logical_id)
            result = await db.execute(stmt)
            target = result.scalar_one_or_none()
            if not target:
                return []

            chunks = [target]

            # 父块
            if target.parent_id:
                parent = await db.get(Chunk, target.parent_id)
                if parent:
                    chunks.append(parent)

            # 引用条款
            if target.references:
                ref_stmt = select(Chunk).where(Chunk.logical_id.in_(target.references))
                ref_result = await db.execute(ref_stmt)
                chunks.extend(ref_result.scalars().all())

            # 转换为 context 格式
            return await self._chunks_to_contexts(chunks)

    async def _chunks_to_contexts(self, chunks: List[Chunk]) -> List[Dict]:
        """将 Chunk 列表转换为带文档名信息的上下文列表"""
        doc_ids = list({c.doc_id for c in chunks})
        async with AsyncSessionLocal() as db:
            docs_result = await db.execute(
                select(Document.id, Document.original_name).where(Document.id.in_(doc_ids))
            )
            doc_name_map = {row[0]: row[1] for row in docs_result.all()}

        contexts = []
        for c in chunks:
            if not c.content:
                continue
            source = doc_name_map.get(c.doc_id, "未知来源")
            # 优先使用父块内容（若本块是子块且已有 parent_content 冗余字段）
            text = c.parent_content if c.parent_content else c.content
            contexts.append({
                "content": text,
                "source": source,
                "logical_id": c.logical_id,
                "score": 1.0  # 精确命中认为相关性最高
            })
        return contexts

    # ------------------- 混合检索（原有 + 引用增强）-------------------
    async def _hybrid_retrieve(
        self,
        question: str,
        top_k: int,
        filter_doc_ids: Optional[set] = None
    ) -> List[Dict]:
        # 1. 并行检索
        vector_results, bm25_results = await self._parallel_retrieve(question, top_k, filter_doc_ids)

        faiss_indices = [r['faiss_index'] for r in vector_results]
        bm25_chunk_ids = [cid for cid, _ in bm25_results]

        if not faiss_indices and not bm25_chunk_ids:
            return []

        # 2. 一次性数据库查询
        async with AsyncSessionLocal() as db:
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

        # 构建映射
        faiss_to_chunk = {}
        chunk_info = {}
        for row in rows:
            chunk = row.Chunk
            orig_name = row.original_name
            chunk_info[chunk.id] = (chunk, orig_name)
            if chunk.faiss_index != -1:
                faiss_to_chunk[chunk.faiss_index] = (chunk.id, chunk, orig_name)

        # 3. 构建候选集
        candidates = {}
        for rank, v in enumerate(vector_results):
            faiss_idx = v['faiss_index']
            if faiss_idx in faiss_to_chunk:
                chunk_id, _, _ = faiss_to_chunk[faiss_idx]
                if chunk_id not in candidates:
                    candidates[chunk_id] = {}
                candidates[chunk_id]['vector_rank'] = rank + 1
        for rank, (chunk_id, _) in enumerate(bm25_results):
            if chunk_id not in candidates:
                candidates[chunk_id] = {}
            candidates[chunk_id]['bm25_rank'] = rank + 1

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

        filtered = list(rrf_scores.items())
        sorted_chunks = sorted(filtered, key=lambda x: x[1], reverse=True)[:top_k]

        # 5. 扩展关联：收集所有候选子块及其父块、引用条款
        expanded_chunk_ids = set()
        for chunk_id, _ in sorted_chunks:
            if chunk_id in chunk_info:
                chunk, _ = chunk_info[chunk_id]
                expanded_chunk_ids.add(chunk.id)
                if chunk.parent_id:
                    expanded_chunk_ids.add(chunk.parent_id)
                if chunk.references:
                    # 稍后统一查询
                    pass

        # 收集所有需要拉取的逻辑ID（引用条款）
        ref_logical_ids = set()
        for chunk_id, _ in sorted_chunks:
            if chunk_id in chunk_info:
                chunk, _ = chunk_info[chunk_id]
                if chunk.references:
                    ref_logical_ids.update(chunk.references)

        # 批量获取引用条款
        ref_chunks = {}
        if ref_logical_ids:
            async with AsyncSessionLocal() as db:
                ref_stmt = select(Chunk).where(Chunk.logical_id.in_(list(ref_logical_ids)))
                ref_result = await db.execute(ref_stmt)
                for r in ref_result.scalars().all():
                    ref_chunks[r.id] = r

        # 6. 构建最终上下文（去重，优先父块）
        contexts = []
        seen_content = set()
        for chunk_id, score in sorted_chunks:
            if chunk_id not in chunk_info:
                continue
            chunk, orig_name = chunk_info[chunk_id]
            text = chunk.parent_content if chunk.parent_content else chunk.content
            if not text or text in seen_content:
                continue
            seen_content.add(text)
            contexts.append({
                "content": text,
                "source": orig_name,
                "score": round(score, 4),
                "logical_id": chunk.logical_id
            })

            # 加入该块的引用条款（去重）
            if chunk.references:
                for ref_id in chunk.references:
                    ref_chunk = ref_chunks.get(ref_id)
                    if not ref_chunk:
                        # 尝试用 logical_id 直接再查一次（可能已被上面的查询覆盖）
                        continue
                    ref_text = ref_chunk.parent_content or ref_chunk.content
                    if ref_text and ref_text not in seen_content:
                        seen_content.add(ref_text)
                        # 引用条款的来源依然使用原始文档名
                        contexts.append({
                            "content": ref_text,
                            "source": orig_name,  # 可考虑从引用条款本身的文档获取
                            "score": None,
                            "logical_id": ref_id,
                            "is_reference": True
                        })

        return contexts

    # ------------------- 原有并行检索 -------------------
    async def _parallel_retrieve(
        self,
        question: str,
        top_k: int,
        filter_doc_ids: Optional[set] = None
    ) -> tuple:
        vector_task = asyncio.to_thread(
            self.rag_engine.retrieve, question, top_k * 3, filter_doc_ids
        )
        bm25_task = asyncio.to_thread(
            self.bm25.search, question, top_k * 3
        )
        return await asyncio.gather(vector_task, bm25_task)

    # ------------------- 问答入口 -------------------
    async def ask(
        self,
        question: str,
        top_k: int = Config.TOP_K,
        source: Optional[str] = None
    ) -> Dict:
        start_time = time.time()

        # 筛选文档
        filter_doc_ids = None
        if source:
            async with AsyncSessionLocal() as db:
                stmt = select(Document.id).where(Document.source == source)
                result = await db.execute(stmt)
                filter_doc_ids = {row[0] for row in result.all()}

        # 1. 尝试条文编号精确检索
        logical_id = ReferenceExtractor.extract(question)
        if logical_id:
            contexts = await self._exact_retrieve(logical_id)
            # 如果精确检索未命中，回退到混合检索
            if not contexts:
                logger.info(f"精确检索 {logical_id} 未命中，回退至混合检索")
                contexts = await self._hybrid_retrieve(question, top_k, filter_doc_ids)
        else:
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

    async def ask_stream(
        self,
        question: str,
        top_k: int = Config.TOP_K,
        source: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        start_time = time.time()

        filter_doc_ids = None
        if source:
            async with AsyncSessionLocal() as db:
                stmt = select(Document.id).where(Document.source == source)
                result = await db.execute(stmt)
                filter_doc_ids = {row[0] for row in result.all()}

        logical_id = ReferenceExtractor.extract(question)
        if logical_id:
            contexts = await self._exact_retrieve(logical_id)
            if not contexts:
                logger.info(f"精确检索 {logical_id} 未命中，回退至混合检索")
                contexts = await self._hybrid_retrieve(question, top_k, filter_doc_ids)
        else:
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
            processing_time = time.time() - start_time
            asyncio.create_task(self._log_qa(question, full_answer, contexts, processing_time))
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