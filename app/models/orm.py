import uuid
from sqlalchemy import Column, String, Integer, DateTime, Text, Float, JSON, ForeignKey, Index, Boolean
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.sql import func
from app.database import Base


class Document(Base):
    __tablename__ = "documents"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_name = Column(String(255), nullable=False)
    original_name = Column(String(255), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=False)
    source = Column(String(128))
    category = Column(String(64))
    upload_time = Column(DateTime(timezone=True), server_default=func.now())
    total_chunks = Column(Integer, default=0)
    file_size = Column(Integer, nullable=False, default=0)
    extra_metadata = Column(JSON, default={})          # 新增：存储 header/intro/footer 等


class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"))
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    faiss_index = Column(Integer, nullable=False)
    extra_metadata = Column(JSON, default={})

    # 修改 1：可空，默认 None
    logical_id = Column(String(128), nullable=True, default=None)
    references = Column(ARRAY(String(128)), default=[])

    # 父子块映射
    parent_id = Column(UUID(as_uuid=True), ForeignKey("chunks.id"), nullable=True)
    parent_content = Column(Text, nullable=True)
    is_parent = Column(Boolean, default=False)
    level = Column(String(64), nullable=True)
    block_number = Column(String(128), nullable=True)
    raw_number = Column(String(128), nullable=True)

    __table_args__ = (
        Index("idx_chunks_doc_id", "doc_id"),
        Index("idx_chunks_faiss_index", "faiss_index"),
        Index("idx_chunks_parent_id", "parent_id"),
        Index("unique_faiss_index_except_neg1", faiss_index, unique=True,
              postgresql_where=faiss_index != -1),
        # 修改 2：部分唯一索引，只对非空 logical_id 约束
        Index("uq_doc_logical_non_null", "doc_id", "logical_id",
              unique=True,
              postgresql_where=(logical_id != None)),
        Index("idx_chunks_references", "references", postgresql_using="gin"),
    )


class QaLog(Base):
    __tablename__ = "qa_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(Text)
    answer = Column(Text)
    sources = Column(JSON)
    response_time = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())