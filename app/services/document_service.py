import os
import hashlib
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
    
    def __init__(self):
        self.processor = DocumentProcessor()
        self.text_splitter = SmartRegulatorySplitter(
            enable_parent_merge=False,   # 保持父块完整（通常设为False）
            max_parent_chars=2000,       # 如果开启合并，最大字符数
            enable_sub_split=True,       # 开启子块切分（这是新切分器的核心）
            definition_min_len=50        # 定义块最小长度
        )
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
        处理上传的文档：父子块映射完整实现
        """
        # 1. 提取文本
        text = self.processor.extract_text(file_path)
        if not text or not text.strip():
            raise ValueError("无法从文档中提取文本内容")
        
        # 2. 分割文本（返回 {"parents": [Block], "children": [Block]}）
        split_result = self.text_splitter.split(text)
        parent_blocks = split_result["parents"]   # 父块列表（每个父块包含其 children）
        
        if not parent_blocks:
            raise ValueError("文本分割后没有父块")
        
        # 收集所有子块（非导航子块，而是真正的文本子块）
        # 注意：split_result["children"] 已经是所有子块的扁平列表，可以直接使用
        child_blocks = split_result.get("children", [])
        if not child_blocks:
            raise ValueError("文本分割后没有子块")
        
        # 3. 计算文件哈希（用于去重）
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        
        # 4. 获取文件大小
        file_size = os.path.getsize(file_path)
        
        async with AsyncSessionLocal() as db:
            # 检查文件是否已存在
            stmt = select(Document).where(Document.file_hash == file_hash)
            result = await db.execute(stmt)
            existing = result.scalar_one_or_none()
            if existing:
                raise ValueError(f"文件已存在，重复上传: {existing.original_name}")
            
            # 5. 插入 Document 记录
            doc = Document(
                file_name=os.path.basename(file_path),
                original_name=original_filename,
                file_hash=file_hash,
                source=source,
                category=category,
                total_chunks=0,          # 稍后更新
                file_size=file_size
            )
            db.add(doc)
            await db.flush()  # 获取 doc.id
            
            # 6. 插入父块和子块，建立关联
            parent_records = []   # 存储父块 ORM 对象
            child_records = []    # 存储子块 ORM 对象
            child_texts = []      # 子块文本（用于向量化）
            child_ids = []        # 子块 UUID（用于 FAISS 映射）
            
            # 6.1 先插入所有父块（获取 parent.id）
            for parent_block in parent_blocks:
                parent_chunk = Chunk(
                    doc_id=doc.id,
                    chunk_index=-1,      # 父块不参与向量检索
                    content=parent_block.text,
                    faiss_index=-1,
                    is_parent=True,
                    level=parent_block.level.value if parent_block.level else None,
                    block_number=parent_block.number,
                    raw_number=parent_block.raw_number,
                    parent_id=None,
                    parent_content=None
                )
                db.add(parent_chunk)
                parent_records.append(parent_chunk)
            await db.flush()   # 刷新以获得父块 ID
            
            # 6.2 建立父块文本到父块记录的映射（用于子块关联）
            #parent_map = {p.content: p for p in parent_records}
            
            # 6.3 插入子块，并关联到对应父块
            for child_block in child_blocks:
                # 查找子块所属的父块
                # 注意：SmartRegulatorySplitter 返回的 children 中不直接包含 parent 引用，
                # 但我们可以通过 child_block 的元数据（如 parent_id）或者通过位置来判断。
                # 为简化，采用基于文本包含的启发式匹配：子块文本应当包含在某个父块中
                # 更可靠的方法：修改 splitter 让 children 携带 parent_index，但这里我们做一次简单匹配
                parent_chunk = None
                for p in parent_records:
                    if child_block.text in p.content:
                        parent_chunk = p
                        break
                if not parent_chunk:
                    # 如果找不到，跳过（理论上不应该发生）
                    logger.warning(f"子块未能匹配父块: {child_block.text[:50]}...")
                    continue
                
                child_chunk = Chunk(
                    doc_id=doc.id,
                    chunk_index=len(child_records),   # 全局递增索引
                    content=child_block.text,
                    faiss_index=-1,
                    is_parent=False,
                    parent_id=parent_chunk.id,
                    parent_content=parent_chunk.content,   # 冗余存储父块完整文本
                    level=child_block.level.value if child_block.level else None,
                    block_number=child_block.number,
                    raw_number=child_block.raw_number
                )
                db.add(child_chunk)
                child_records.append(child_chunk)
                child_texts.append(child_block.text)
            await db.flush()   # 获取子块 ID
            child_ids = [str(c.id) for c in child_records]
            
            if not child_texts:
                raise ValueError("文本分割后没有可用于检索的子块")
            
            # 7. 更新 Document 的 total_chunks（父块数 + 子块数）
            doc.total_chunks = len(parent_records) + len(child_records)
            
            # 8. 调用 RAGEngine 生成向量并存入 FAISS（仅对子块）
            faiss_indices = self.rag_engine.add_documents_with_ids(
                chunks=child_texts,
                chunk_ids=child_ids,
                doc_id=str(doc.id)
            )
            
            # 9. 更新子块的 faiss_index
            for child_chunk, faiss_idx in zip(child_records, faiss_indices):
                child_chunk.faiss_index = faiss_idx
            
            # 10. 提交事务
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
    

async def rebuild_bm25_index():
    """从数据库重建 BM25 索引（仅子块）"""
    from app.core.bm25_index import BM25Index
    from app.database import AsyncSessionLocal
    from app.models.orm import Chunk
    from sqlalchemy import select
    import asyncio
    from app.utils.logger import logger

    bm25 = BM25Index()  # 可使用 Config.BM25_INDEX_PATH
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