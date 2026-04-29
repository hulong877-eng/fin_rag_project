import os
import hashlib
from typing import Dict, Optional
from sqlalchemy import select
from app.core.document_processor import DocumentProcessor
from app.core.rag_engine import RAGEngine
from app.utils.text_splitter import TextSplitter
from app.config import Config
from app.database import AsyncSessionLocal
from app.models.orm import Document, Chunk
from app.utils.logger import logger

class DocumentService:
    
    def __init__(self):
        self.processor = DocumentProcessor()
        self.text_splitter = TextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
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
        处理上传的文档
        """
        # 1. 提取文本
        text = self.processor.extract_text(file_path)
        if not text or not text.strip():
            raise ValueError("无法从文档中提取文本内容")
        
        # 2. 分割文本
        chunks = self.text_splitter.split_text(text)
        if not chunks:
            raise ValueError("文本分割后没有内容")
        
        # 3. 计算文件哈希（用于去重）
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        
        # 4. 获取文件大小
        file_size = os.path.getsize(file_path)
        
        async with AsyncSessionLocal() as db:
            # 检查是否已存在
            stmt = select(Document).where(Document.file_hash == file_hash)
            result = await db.execute(stmt)
            existing = result.scalar_one_or_none()
            if existing:
                raise ValueError(f"文件已存在，重复上传: {existing.original_name}")
            
            # 插入文档记录（包含 file_size）
            doc = Document(
                file_name=os.path.basename(file_path),
                original_name=original_filename,
                file_hash=file_hash,
                source=source,
                category=category,
                total_chunks=len(chunks),
                file_size=file_size   
            )
            db.add(doc)
            await db.flush()  # 获取 doc.id
            
            # 暂时插入 chunks 记录（faiss_index 先设为 -1）
            chunk_records = []
            for i, chunk_text in enumerate(chunks):
                chunk = Chunk(
                    doc_id=doc.id,
                    chunk_index=i,
                    content=chunk_text,
                    faiss_index=-1
                )
                db.add(chunk)
                chunk_records.append(chunk)
            await db.flush()  # 获取每个 chunk.id
            
            chunk_ids = [str(c.id) for c in chunk_records]
            
            # 调用 RAGEngine 生成向量并存入 FAISS
            faiss_indices = self.rag_engine.add_documents_with_ids(
                chunks=chunks,
                chunk_ids=chunk_ids,
                doc_id=str(doc.id)
            )
            
            # 更新 chunks 表中的 faiss_index 字段
            for chunk, faiss_idx in zip(chunk_records, faiss_indices):
                chunk.faiss_index = faiss_idx
            
            await db.commit()
        
        logger.info(f"文档 {original_filename} 处理完成，共 {len(chunks)} 个块，doc_id={doc.id}")
        
        return {
            "chunks_count": len(chunks),
            "text_length": len(text),
            "doc_id": str(doc.id)
        }