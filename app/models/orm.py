import uuid
from sqlalchemy import Column, String, Integer, DateTime, Text, Float, JSON, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from app.database import Base

class Document(Base):
    __tablename__ = "documents"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_name = Column(String(255), nullable=False)          # 保存的文件名（带时间戳）
    original_name = Column(String(255), nullable=False)      # 原始文件名
    file_hash = Column(String(64), unique=True, nullable=False)
    source = Column(String(128))      # 如 "上海监管局"
    category = Column(String(64))     # 如 "银行类"
    upload_time = Column(DateTime(timezone=True), server_default=func.now())
    total_chunks = Column(Integer, default=0)
    file_size = Column(Integer, nullable=False, default=0)   

class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"))
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    faiss_index = Column(Integer, nullable=False)  # FAISS 中的索引位置
    extra_metadata = Column(JSON, default={})

    __table_args__ = (
        Index("idx_chunks_doc_id", "doc_id"),
        Index(
            "unique_faiss_index_except_neg1",
            faiss_index,
            unique=True,
            postgresql_where=faiss_index != -1
        ),
    )

class QaLog(Base):
    __tablename__ = "qa_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(Text)
    answer = Column(Text)
    sources = Column(JSON)          # 存储引用来源的 chunk_id 列表及相似度
    response_time = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())