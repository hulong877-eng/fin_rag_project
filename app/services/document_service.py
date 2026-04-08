import os
from typing import List, Dict
from app.core.document_processor import DocumentProcessor
from app.core.rag_engine import RAGEngine
from app.utils.text_splitter import TextSplitter
from app.config import Config

class DocumentService:
    """文档处理服务"""
    
    def __init__(self):
        self.processor = DocumentProcessor()
        self.text_splitter = TextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        self.rag_engine = RAGEngine()
    
    async def process_document(self, file_path: str, original_filename: str) -> Dict:
        """处理上传的文档"""
        
        # 1. 提取文本
        text = self.processor.extract_text(file_path)
        
        if not text or not text.strip():
            raise ValueError("无法从文档中提取文本内容")
        
        # 2. 分割文本
        chunks = self.text_splitter.split_text(text)
        
        if not chunks:
            raise ValueError("文本分割后没有内容")
        
        # 3. 添加到向量数据库
        chunks_count = self.rag_engine.add_documents(chunks, original_filename)
        
        # 4. 清理临时文件（可选，保留用于调试）
        # os.remove(file_path)

        print(f"当前向量库文档数: {self.rag_engine.vector_store.count()}")
        
        return {
            "chunks_count": chunks_count,
            "text_length": len(text)
        }