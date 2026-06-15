from typing import Dict, AsyncGenerator, List, Any
import asyncio

import app.core.rag_instance as ri
from app.core.llm_client import LLMClient
from app.config import config
from app.utils.logger import logger
from app.models.orm import Chunk, Document
from app.database import AsyncSessionLocal
from sqlalchemy import select
import uuid


class ChatService:
    SYSTEM_PROMPT = (
        "你是金融监管专家，仅根据提供的资料严谨回答问题。\n"
        "每段资料前标注了格式：[编号] 《文件名》章节目录。\n\n"
        "回答要求：\n"
        "1. 如果涉及多条法规条文，请逐条列出分析\n"
        "2. 每条结论末尾必须用 [N] 标注引用来源编号（N 对应资料编号）\n"
        "3. 回答完毕后，独占一行只写 \"---\"（三个减号）\n"
        "4. 然后每行一条溯源，格式 [N] 《文件名》章节目录\n\n"
        "示例：\n"
        "根据规定，商业银行需遵守以下要求：\n"
        "1. 发行理财产品应进行风险评级 [1]\n"
        "2. 应当遵守资管新规相关规定 [2]\n\n"
        "---\n"
        "[1] 《商业银行理财业务监督管理办法》第三章第一节\n"
        "[2] 《关于规范金融机构资产管理业务的指导意见》第二条\n\n"
        "如果资料中无相关信息，请只回复：未找到相关监管依据。不要输出\"---\"和溯源。"
    )
    USER_TEMPLATE = "资料：\n{context}\n\n用户问题：{question}"

    def __init__(self):
        self.llm = LLMClient()

        from app.services.reranker_service import RerankerService
        self.reranker = RerankerService()

    @staticmethod
    def _build_messages(context: str, question: str) -> list:
        return [
            {"role": "system", "content": ChatService.SYSTEM_PROMPT},
            {"role": "user", "content": ChatService.USER_TEMPLATE.format(
                context=context, question=question
            )}
        ]

    def _format_context_with_citations(self, chunks: List[Dict]) -> str:
        """
        为每个 chunk 添加编号、文档名和条款位置，供 LLM 溯源引用。
        格式：[1] 《文件名》第七章第八十二条
        内容：用人单位自用工之日起...
        """
        formatted = []
        for idx, c in enumerate(chunks, start=1):
            doc_name = c.get("doc_name", "未知文档")
            headings = c.get("extra_metadata", {}).get("headings", [])
            clause = "".join(headings) if headings else ""
            prefix = f"[{idx}] 《{doc_name}》{clause}" if clause else f"[{idx}] 《{doc_name}》"
            formatted.append(f"{prefix}\n{c['content']}")
        return "\n\n".join(formatted)

    async def _hybrid_search(self, input_data: Dict) -> List[Dict[str, Any]]:
        question = input_data.get("question")
        top_k = input_data.get("top_k", config.TOP_K)
        search_k = max(top_k * 2, 10)  # 扩大候选池，保证 RRF 融合后有足够多样性
        if not question:
            return []
        try:
            # 独立错误处理：FAISS 和 BM25 互不影响
            vec_results, bm25_results = [], []
            try:
                vec_results = await ri.rag_engine.retrieve(question, search_k)
            except Exception as e:
                logger.error(f"向量检索失败: {e}")
            try:
                bm25_results = await asyncio.to_thread(ri.bm25_index.search, question, search_k)
            except Exception as e:
                logger.error(f"BM25 检索失败: {e}")

            if not vec_results and not bm25_results:
                return []

            # RRF 融合：公平合并向量和 BM25 结果
            rrf_k = config.BM25_RRF_K
            rrf_scores = {}
            chunk_map = {}
            for rank, item in enumerate(vec_results):
                cid = item.get("id")
                if cid:
                    rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
                    chunk_map[cid] = item
            for rank, item in enumerate(bm25_results):
                cid = item.get("id")
                if cid:
                    rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
                    if cid not in chunk_map:
                        chunk_map[cid] = item

            merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            # 先过滤再截断，避免漏掉低分但有效的结果
            merged_chunks = [
                {**chunk_map[cid], "score": round(score, 4)}
                for cid, score in merged
                if score >= config.MIN_RRF_SCORE
            ][:search_k]

            # 批量补全元数据：extra_metadata（BM25缺失的） + 文档名称
            all_ids = [uuid.UUID(c["id"]) for c in merged_chunks]
            async with AsyncSessionLocal() as db:
                stmt = (
                    select(Chunk.id, Chunk.extra_metadata, Document.original_name)
                    .join(Document, Chunk.doc_id == Document.id)
                    .where(Chunk.id.in_(all_ids))
                )
                res = await db.execute(stmt)
                row_map = {str(row[0]): row for row in res.all()}
            for c in merged_chunks:
                row = row_map.get(c["id"])
                if row:
                    if not c.get("extra_metadata"):
                        c["extra_metadata"] = row[1] or {}
                    c["doc_name"] = row[2] or "未知文档"
                else:
                    c["doc_name"] = "未知文档"

            if getattr(config, "ENABLE_RERANKER", False):
                logger.info(f"重排序已启用，候选结果数: {len(merged_chunks)}")
                merged_chunks = await self.reranker.rerank(question, merged_chunks, top_k)
            else:
                logger.info(f"重排序未启用 (ENABLE_RERANKER={getattr(config, 'ENABLE_RERANKER', False)})")
            return merged_chunks[:top_k]
        except Exception as e:
            logger.error(f"混合检索失败: {str(e)}", exc_info=True)
            return []

    async def _retrieve(self, input_data: Dict) -> Dict:
        chunks = await self._hybrid_search(input_data)
        if chunks:
            context = self._format_context_with_citations(chunks)
            sources = [
                {
                    "content": c["content"],
                    "score": c.get("score", 0),
                    "doc_name": c.get("doc_name", "未知文档"),
                    "headings": c.get("extra_metadata", {}).get("headings", [])
                }
                for c in chunks
            ]
        else:
            context = "未找到相关监管依据"
            sources = []
        return {"context": context, "sources": sources}

    async def _ask_with_sources(self, input_data: Dict) -> Dict:
        retrieve_result = await self._retrieve(input_data)
        context = retrieve_result["context"]
        sources = retrieve_result["sources"]

        messages = self._build_messages(context, input_data["question"])
        answer = await asyncio.to_thread(self.llm.generate_from_messages, messages)

        return {
            "question": input_data["question"],
            "answer": answer.strip() if answer else "未找到相关监管依据",
            "sources": sources
        }

    async def ask(self, question: str, top_k: int = None) -> Dict:
        try:
            input_data = {"question": question, "top_k": top_k or config.TOP_K}
            result = await self._ask_with_sources(input_data)
            logger.info(f"问答成功 | 问题: {question} | 命中{len(result.get('sources', []))}条结果")
            return result
        except Exception as e:
            logger.error(f"问答处理失败: {str(e)}", exc_info=True)
            return {
                "question": question,
                "answer": "服务暂时异常，请稍后重试",
                "sources": []
            }

    async def ask_stream(self, question: str, top_k: int = None) -> AsyncGenerator[str, None]:
        try:
            input_data = {"question": question, "top_k": top_k or config.TOP_K}
            chunks = await self._hybrid_search(input_data)
            if not chunks:
                yield "未找到相关监管依据"
                return
            context = self._format_context_with_citations(chunks)
            messages = self._build_messages(context, question)

            # 真正流式：用 asyncio.Queue 桥接同步生成器和异步消费
            token_queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def run_stream():
                try:
                    for token in self.llm.generate_stream_from_messages(messages):
                        loop.call_soon_threadsafe(token_queue.put_nowait, token)
                    loop.call_soon_threadsafe(token_queue.put_nowait, None)
                except Exception as e:
                    logger.error(f"流式生成失败: {e}")
                    loop.call_soon_threadsafe(token_queue.put_nowait, e)

            asyncio.create_task(asyncio.to_thread(run_stream))

            while True:
                token = await token_queue.get()
                if token is None:
                    break
                if isinstance(token, Exception):
                    yield "服务异常，请稍后重试"
                    break
                yield token
        except Exception as e:
            logger.error(f"流式问答失败: {str(e)}", exc_info=True)
            yield "服务异常，请稍后重试"