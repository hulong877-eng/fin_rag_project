import os
import hashlib
import json
from typing import Dict, Optional
from sqlalchemy import select
from app.core.document_processor import DocumentProcessor
from app.core.rag_engine import RAGEngine
from app.utils.text_splitter import SmartRegulatorySplitter
from app.config import Config
from app.database import AsyncSessionLocal
from app.models.orm import Document, Chunk
from app.utils.logger import logger
from app.core.bm25_index import BM25Index


class DocumentService:

    def __init__(
        self,
        enable_context_enhance: bool = True,
        context_enhance_len: int = 80,
    ):
        self.processor = DocumentProcessor()
        self.text_splitter = SmartRegulatorySplitter(
            enable_parent_merge=False,
            max_parent_chars=2000,
            enable_sub_split=True,
            definition_min_len=50,
            enable_header_footer_strip=True,
        )
        self.enable_context_enhance = enable_context_enhance
        self.context_enhance_len = context_enhance_len

        from app.core.rag_instance import rag_engine
        self.rag_engine = rag_engine

    async def process_document(
        self,
        file_path: str,
        original_filename: str,
        source: Optional[str] = None,
        category: Optional[str] = None
    ) -> Dict:
        """
        处理上传的文档：完整父子块映射 + 逻辑坐标 + 引用 + 公文元信息 + 向量语义增强
        """
        # 1. 提取文本
        text = self.processor.extract_text(file_path)
        if not text or not text.strip():
            raise ValueError("无法从文档中提取文本内容")

        # 2. 分割文本
        split_result = self.text_splitter.split(text)
        parent_blocks = split_result["parents"]
        child_blocks = split_result.get("children", [])
        meta_info = split_result.get("meta", {})

        if not parent_blocks:
            raise ValueError("文本分割后没有父块")

        # 3. 计算文件哈希与大小
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        file_size = os.path.getsize(file_path)

        async with AsyncSessionLocal() as db:
            # 检查重复
            stmt = select(Document).where(Document.file_hash == file_hash)
            result = await db.execute(stmt)
            existing = result.scalar_one_or_none()
            if existing:
                raise ValueError(f"文件已存在，重复上传: {existing.original_name}")

            # 4. 插入 Document 记录
            doc = Document(
                file_name=os.path.basename(file_path),
                original_name=original_filename,
                file_hash=file_hash,
                source=source,
                category=category,
                total_chunks=0,
                file_size=file_size,
                extra_metadata={
                    "header": meta_info.get("header", ""),
                    "intro": meta_info.get("intro", ""),
                    "footer": meta_info.get("footer", ""),
                }
            )
            db.add(doc)
            await db.flush()

            # 5. 存储父块
            parent_records = []
            for parent_block in parent_blocks:
                parent_chunk = Chunk(
                    doc_id=doc.id,
                    chunk_index=-1,
                    content=parent_block.text,
                    faiss_index=-1,
                    is_parent=True,
                    level=parent_block.level.value if parent_block.level else None,
                    block_number=parent_block.number,
                    raw_number=parent_block.raw_number,
                    logical_id=parent_block.logical_id,
                    references=parent_block.references or [],
                    parent_id=None,
                    parent_content=None
                )
                db.add(parent_chunk)
                parent_records.append(parent_chunk)
            await db.flush()

            # 6. 插入子块，准备向量化文本
            child_records = []
            child_texts_for_vector = []

            for p_idx, parent_block in enumerate(parent_blocks):
                parent_chunk = parent_records[p_idx]

                if self.enable_context_enhance:
                    parent_prefix = f"{parent_chunk.raw_number or ''}{parent_chunk.content[:self.context_enhance_len]}"
                else:
                    parent_prefix = ""

                for child_block in parent_block.children:
                    child_chunk = Chunk(
                        doc_id=doc.id,
                        chunk_index=len(child_records),
                        content=child_block.text,
                        faiss_index=-1,
                        is_parent=False,
                        parent_id=parent_chunk.id,
                        parent_content=parent_chunk.content,
                        level=child_block.level.value if child_block.level else None,
                        block_number=child_block.number,
                        raw_number=child_block.raw_number,
                        logical_id=child_block.logical_id,
                        references=child_block.references or [],
                    )
                    db.add(child_chunk)
                    child_records.append(child_chunk)

                    vector_text = f"{parent_prefix}\n{child_block.text}" if parent_prefix else child_block.text
                    child_texts_for_vector.append(vector_text)

            await db.flush()
            child_ids = [str(c.id) for c in child_records]

            if not child_texts_for_vector:
                raise ValueError("文本分割后没有可用于检索的子块")

            doc.total_chunks = len(parent_records) + len(child_records)

            # 8. 向量化（内部已刷盘，此处再显式 flush 一次确保安全）
            faiss_indices = self.rag_engine.add_documents_with_ids(
                chunks=child_texts_for_vector,
                chunk_ids=child_ids,
                doc_id=str(doc.id)
            )
            for child_chunk, faiss_idx in zip(child_records, faiss_indices):
                child_chunk.faiss_index = faiss_idx

            # 双保险：强制刷入向量存储
            self.rag_engine.vector_store.flush()

            # 9. 提交数据库事务
            await db.commit()

        logger.info(
            f"文档 {original_filename} 处理完成，"
            f"父块: {len(parent_records)}，子块: {len(child_records)}，"
            f"doc_id={doc.id}"
        )

        return {
            "parent_chunks_count": len(parent_records),
            "child_chunks_count": len(child_records),
            "total_chunks": doc.total_chunks,
            "text_length": len(text),
            "doc_id": str(doc.id)
        }

    async def delete_document(self, doc_id: str) -> bool:
        """
        删除文档：数据库记录删除 + FAISS 向量逻辑删除
        """
        async with AsyncSessionLocal() as db:
            stmt = select(Document).where(Document.id == doc_id)
            result = await db.execute(stmt)
            doc = result.scalar_one_or_none()
            if not doc:
                logger.warning(f"尝试删除不存在的文档: {doc_id}")
                return False

            # 1. 删除数据库中的 chunks（级联）
            await db.execute(
                Chunk.__table__.delete().where(Chunk.doc_id == doc_id)
            )
            # 2. 删除 Document 记录
            await db.delete(doc)

            # 3. 向量逻辑删除
            self.rag_engine.delete_document(doc_id)
            # 确保删除标记持久化
            self.rag_engine.vector_store.flush()

            await db.commit()
            logger.info(f"文档 {doc_id} 及其向量已删除")
            return True


async def rebuild_bm25_index():
    """从数据库重建 BM25 索引（仅子块）"""
    from app.core.bm25_index import BM25Index
    from app.database import AsyncSessionLocal
    from app.models.orm import Chunk
    from sqlalchemy import select
    import asyncio
    from app.utils.logger import logger

    bm25 = BM25Index()
    async with AsyncSessionLocal() as db:
        stmt = select(Chunk.id, Chunk.content).where(Chunk.is_parent == False)
        result = await db.execute(stmt)
        rows = result.all()
        if not rows:
            logger.info("没有子块，不重建 BM25 索引")
            return
        chunk_ids = [str(row[0]) for row in rows]
        texts = [row[1] for row in rows]
        await asyncio.to_thread(bm25.build, texts, chunk_ids)
    logger.info("BM25 索引重建完成并已持久化")