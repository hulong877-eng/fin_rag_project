import time
import asyncio
from typing import Dict, List, Optional
from sqlalchemy import select
from app.core.rag_instance import rag_engine   # 假设单例实例
from app.core.llm_client import LLMClient
from app.config import Config
from app.database import AsyncSessionLocal
from app.models.orm import Chunk, Document, QaLog
from app.utils.logger import logger

class ChatService:
    
    def __init__(self):
        self.rag_engine = rag_engine
        self.llm_client = LLMClient()
    
    async def ask(
        self,
        question: str,
        top_k: int = Config.TOP_K,
        source: Optional[str] = None
    ) -> Dict:
        """非流式问答（保留原逻辑）"""
        start_time = time.time()
        
        # 1. 过滤
        filter_doc_ids = None
        if source:
            async with AsyncSessionLocal() as db:
                stmt = select(Document.id).where(Document.source == source)
                result = await db.execute(stmt)
                filter_doc_ids = {row[0] for row in result.all()}
        
        # 2. 检索（返回 faiss_index + score）
        raw_results = self.rag_engine.retrieve(question, top_k, filter_doc_ids)
        
        if not raw_results:
            answer = "抱歉，知识库中没有找到相关信息。"
            contexts = []
        else:
            # 3. 从数据库获取文本块
            faiss_indices = [r["faiss_index"] for r in raw_results]
            async with AsyncSessionLocal() as db:
                stmt = (
                    select(Chunk, Document.original_name)
                    .join(Document, Chunk.doc_id == Document.id)
                    .where(Chunk.faiss_index.in_(faiss_indices))
                )
                result = await db.execute(stmt)
                rows = result.all()
                index_map = {row.Chunk.faiss_index: (row.Chunk, row.original_name) for row in rows}
                contexts = []
                for raw in raw_results:
                    idx = raw["faiss_index"]
                    if idx in index_map:
                        chunk, orig_name = index_map[idx]
                        contexts.append({
                            "content": chunk.content,
                            "source": orig_name,
                            "score": raw["score"]
                        })
                    else:
                        logger.warning(f"FAISS 索引 {idx} 未找到")
            # 4. 生成答案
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
    ):
        
        """
        流式问答 - 返回异步生成器
        支持 source 过滤、数据库查询、日志记录
        """
        start_time = time.time()
        
        # 1. 过滤
        filter_doc_ids = None
        if source:
            async with AsyncSessionLocal() as db:
                stmt = select(Document.id).where(Document.source == source)
                result = await db.execute(stmt)
                filter_doc_ids = {row[0] for row in result.all()}
        
        # 2. 检索索引
        raw_results = self.rag_engine.retrieve(question, top_k, filter_doc_ids)
        
        if not raw_results:
            yield "抱歉，知识库中没有找到相关信息。"
            return
        
        # 3. 获取文本块
        faiss_indices = [r["faiss_index"] for r in raw_results]
        async with AsyncSessionLocal() as db:
            stmt = (
                select(Chunk, Document.original_name)
                .join(Document, Chunk.doc_id == Document.id)
                .where(Chunk.faiss_index.in_(faiss_indices))
            )
            result = await db.execute(stmt)
            rows = result.all()
            index_map = {row.Chunk.faiss_index: (row.Chunk, row.original_name) for row in rows}
            contexts = []
            for raw in raw_results:
                idx = raw["faiss_index"]
                if idx in index_map:
                    chunk, orig_name = index_map[idx]
                    contexts.append({
                        "content": chunk.content,
                        "source": orig_name,
                        "score": raw["score"]
                    })
                else:
                    logger.warning(f"FAISS 索引 {idx} 未找到")
        
        # 4. 构建 prompt
        prompt, system_prompt = self.llm_client.build_rag_prompt(question, contexts)
        
        # 5. 流式生成答案并收集完整内容用于日志
        full_answer = ""
   #     async for chunk in self.llm_client.generate_stream(prompt, system_prompt=system_prompt):
        for chunk in self.llm_client.generate_stream(prompt, system_prompt=system_prompt):
            full_answer += chunk
            yield chunk
        
        # 6. 添加来源信息（美观格式）
        yield "\n\n"
        yield "──────────────────\n"
        yield "📖 参考资料\n"
        yield "──────────────────\n"
        for i, ctx in enumerate(contexts, 1):
            source_name = ctx.get('source', '未知来源')
            score = ctx.get('score', 0)
            yield f"\n{i}. {source_name}\n"
            yield f"   匹配度: {int(score * 100)}%\n"
        
        # 7. 记录日志
        processing_time = time.time() - start_time
        asyncio.create_task(self._log_qa(question, full_answer, contexts, processing_time))
    
    async def _log_qa(self, question: str, answer: str, sources: List[Dict], processing_time: float):
        """后台记录问答日志"""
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