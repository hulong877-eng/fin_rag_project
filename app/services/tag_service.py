import asyncio
import json
import re
from typing import List, Dict
import numpy as np
from sqlalchemy import select
import dashscope
from dashscope import TextEmbedding
from app.database import AsyncSessionLocal
from app.models.orm import Tag, Chunk, ChunkTag
from app.core.llm_client import LLMClient
from app.config import config
from app.utils.logger import logger


class TagService:
    def __init__(self):
        dashscope.api_key = config.DASHSCOPE_API_KEY
        self.llm = LLMClient()              # 保留为降级方案
        self.tag_embeddings: Dict[str, np.ndarray] = {}  # 标签向量缓存

    def _get_embeddings(self, texts: List[str], text_type: str = "document") -> List[np.ndarray]:
        """轻量 Embedding API 调用（不依赖 RAGEngine，避免重复加载 FAISS）"""
        batch_size = 25
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = TextEmbedding.call(
                model=config.EMBEDDING_MODEL,
                input=batch,
                text_type=text_type
            )
            if resp.status_code == 200:
                all_embeddings.extend([np.array(item['embedding']) for item in resp.output['embeddings']])
            else:
                raise Exception(f"Embedding API Error: {resp.status_code} - {resp.message}")
        return all_embeddings

    async def auto_tag_chunks(self, chunk_ids: List[str]) -> Dict:
        """对指定 chunk 批量自动打标签（Embedding 相似度匹配，并发优化，每个任务独立 session）"""
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Tag))
            all_tags = result.scalars().all()
            tag_list = [t.name for t in all_tags]
            tag_map = {t.name: t.id for t in all_tags}

        if not tag_list:
            logger.warning("标签库为空，跳过自动打标")
            return {"total": len(chunk_ids), "tagged": 0}

        # 预计算/缓存所有标签的向量（增量，已有标签跳过）
        await self._ensure_tag_embeddings(tag_list)

        semaphore = asyncio.Semaphore(10)

        async def process_one_chunk(chunk_id):
            async with semaphore:
                async with AsyncSessionLocal() as session:
                    chunk = await session.get(Chunk, chunk_id)
                    if not chunk:
                        return 0
                    matched_tags = await self._classify_chunk(chunk.content, tag_list)
                    added = 0
                    for tag_name in matched_tags:
                        tag_id = tag_map.get(tag_name)
                        if tag_id:
                            exist = await session.execute(
                                select(ChunkTag).where(
                                    ChunkTag.chunk_id == chunk_id,
                                    ChunkTag.tag_id == tag_id
                                )
                            )
                            if not exist.scalar_one_or_none():
                                session.add(ChunkTag(
                                    chunk_id=chunk_id,
                                    tag_id=tag_id,
                                    confidence=0.8
                                ))
                                added += 1
                    if added:
                        await session.commit()
                    return added

        results = await asyncio.gather(*[process_one_chunk(cid) for cid in chunk_ids])
        total_added = sum(results)
        logger.info(f"自动打标完成: {len(chunk_ids)} 个片段, 新增 {total_added} 个标签关联")
        return {"total": len(chunk_ids), "tagged": total_added}

    async def _ensure_tag_embeddings(self, tag_list: List[str]):
        """增量向量化新标签并缓存（已有标签跳过，内存常驻）"""
        missing = [t for t in tag_list if t not in self.tag_embeddings]
        if not missing:
            return
        logger.info(f"正在向量化 {len(missing)} 个新标签...")
        try:
            embeddings = await asyncio.to_thread(
                self._get_embeddings, missing, "document"
            )
            for tag, emb in zip(missing, embeddings):
                self.tag_embeddings[tag] = emb
        except Exception as e:
            logger.error(f"标签向量化失败: {e}")

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        dot = np.dot(a, b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(dot / norm) if norm > 0 else 0.0

    async def _classify_chunk(self, text: str, tag_list: List[str]) -> List[str]:
        """Embedding 相似度分类（失败时自动降级到 LLM）"""
        if not tag_list:
            return []
        try:
            chunk_embs = await asyncio.to_thread(
                self._get_embeddings, [text], "document"
            )
            chunk_emb = chunk_embs[0]
        except Exception as e:
            logger.error(f"片段向量化失败，降级 LLM 打标: {e}")
            return await self._classify_chunk_llm(text, tag_list)

        threshold = config.TAG_EMBEDDING_THRESHOLD
        scores = []
        for tag in tag_list:
            tag_emb = self.tag_embeddings.get(tag)
            if tag_emb is None:
                continue
            sim = self._cosine_similarity(chunk_emb, tag_emb)
            scores.append((tag, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        top3 = scores[:3]
        logger.info(f"片段分类 Top3: {[(t, round(s, 4)) for t, s in top3]} | 阈值={threshold} | 文本前50字: {text[:50]}")
        return [t for t, s in top3 if s >= threshold]

    async def _classify_chunk_llm(self, text: str, tag_list: List[str]) -> List[str]:
        """LLM 降级方案（Embedding API 不可用时回退）"""
        system_prompt = "你是金融监管知识分类专家。仅返回JSON数组，不要额外解释。"
        prompt = (
            f"从候选标签中选择最相关的标签（最多3个），仅返回JSON列表。若无合适标签，返回空列表。\n\n"
            f"候选标签：{', '.join(tag_list)}\n"
            f"文档片段：{text[:1000]}"
        )
        try:
            response = await asyncio.to_thread(
                self.llm.generate, prompt, system_prompt
            )
            json_match = re.search(r'\[.*?\]', response, re.DOTALL)
            if json_match:
                tags = json.loads(json_match.group())
                return [t for t in tags if t in tag_list]
        except Exception as e:
            logger.error(f"LLM 降级打标失败: {e}")
        return []

    def clear_embedding_cache(self):
        """清空标签向量缓存（标签变更后调用）"""
        self.tag_embeddings.clear()
        logger.info("标签向量缓存已清空")