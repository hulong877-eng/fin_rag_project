from typing import Dict
import hashlib
import os
from sqlalchemy import select, delete
from app.database import AsyncSessionLocal
from app.models.orm import Document, Chunk
import app.core.rag_instance as ri
from app.services.docmind_processor import DocMindProcessor
from app.services.tag_service import TagService      # 自动打标服务
from app.utils.logger import logger


class DocumentService:
    def __init__(self):
        self.docmind = DocMindProcessor()
        self.bm25 = ri.bm25_index
        self.tag_service = TagService()               # 初始化打标服务

    async def process_document(
        self,
        file_path: str,
        original_filename: str,
        source: str = None,
        category: str = None
    ) -> Dict:
        # 1. 文件哈希去重
        with open(file_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        async with AsyncSessionLocal() as db:
            # 查重
            exists = await db.execute(
                select(Document).where(Document.file_hash == file_hash)
            )
            if exists.scalar_one_or_none():
                raise Exception("文档已存在")

            # 2. Docmind 解析并分块
            chunks_data = await self.docmind.process(file_path)

            # 3. 保存文档元数据
            doc = Document(
                file_name=original_filename,
                original_name=original_filename,
                file_hash=file_hash,
                source=source,
                category=category,
                file_size=os.path.getsize(file_path),
                total_chunks=len(chunks_data)
            )
            db.add(doc)
            await db.flush()

            # 4. 保存所有分块（id 已由 DoclingProcessor 生成为字符串形式）
            db_chunks = [Chunk(**chunk, doc_id=doc.id) for chunk in chunks_data]
            db.add_all(db_chunks)
            await db.commit()

            # 5. 向量化（使用自定义 ID，不依赖 faiss_index）
            texts = [c["content"] for c in chunks_data]
            chunk_ids = [str(c["id"]) for c in chunks_data]
            await ri.rag_engine.add_documents_with_ids(texts, chunk_ids, str(doc.id))

            # 6. 增量更新 BM25 索引（不覆盖，保留已有文档）
            try:
                # 假设 BM25Index 支持 add 方法
                if hasattr(self.bm25, 'add'):
                    import asyncio
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, self.bm25.add, texts, chunk_ids)
                else:
                    # 降级：全局重建（如果 add 不存在）
                    logger.warning("BM25Index 无 add 方法，使用全局重建（性能较低）")
                    await rebuild_bm25_index()
            except Exception as e:
                logger.error(f"BM25 索引更新失败，尝试全局重建: {e}")
                await rebuild_bm25_index()

            # 7. 自动打标（非阻塞，失败不影响文档入库）
            try:
                await self.tag_service.auto_tag_chunks(chunk_ids)
            except Exception as e:
                logger.error(f"自动打标失败，文档 {doc.id} 的标签未生成: {e}")

            return {"total_chunks": len(chunks_data)}

    async def delete_document(self, doc_id: str):
        async with AsyncSessionLocal() as db:
            # 级联删除分块（chunk_tags 会因外键 CASCADE 自动清除）
            await db.execute(delete(Chunk).where(Chunk.doc_id == doc_id))
            await db.execute(delete(Document).where(Document.id == doc_id))
            await db.commit()

        # 从向量引擎移除
        ri.rag_engine.delete_document(doc_id)

        # 重建 BM25 索引（删除文档时无法增量移除，必须全局重建）
        await rebuild_bm25_index()
        return True


async def rebuild_bm25_index():
    """从数据库全量重建 BM25 索引（用于删除操作或降级修复）"""
    from sqlalchemy import select
    from app.models.orm import Chunk
    from app.database import AsyncSessionLocal
    from app.utils.logger import logger
    import asyncio

    bm25 = ri.bm25_index

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Chunk.content, Chunk.id))
        rows = result.fetchall()

    if rows:
        texts = [row.content for row in rows]
        chunk_ids = [str(row.id) for row in rows]
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, bm25.build, texts, chunk_ids)
        logger.info(f"BM25 索引重建完成，共 {len(rows)} 条数据")
    else:
        # 如果库中已无任何分块，则清空索引
        bm25.build([], [])
        logger.info("数据库无分块，BM25 索引已清空")