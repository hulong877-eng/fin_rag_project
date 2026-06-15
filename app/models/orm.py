import uuid
from sqlalchemy.orm import relationship
from sqlalchemy import (
    Column, String, Integer, DateTime, Text, Float, JSON,
    ForeignKey, Index, Boolean
)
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
    extra_metadata = Column(JSON, default={})


class Chunk(Base):
    __tablename__ = "chunks"

    # === 核心标识 ===
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"))
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)

    # === 版面分类（来自阿里云 API） ===
    api_type = Column(String(32), nullable=True)         # title / text / table / formula / figure
    api_subtype = Column(String(64), nullable=True)      # doc_subtitle / para_title / picture 等
    api_level = Column(Integer, nullable=True)           # API 原始层级 0~6

    # === 法规溯源（独立字段，便于查询和展示） ===
    chapter_title = Column(String(256), nullable=True)   # 章标题
    section_title = Column(String(256), nullable=True)   # 节标题
    clause_title = Column(String(256), nullable=True)    # 条标题

    # === 溯源与质量辅助 ===
    api_unique_ids = Column(JSON, nullable=True)         # 合并前的所有 uniqueId 列表
    confidence = Column(Float, default=1.0)              # 解析置信度（取合并块中的最小值）
    api_index_start = Column(Integer, nullable=True)     # 合并块中最小原始 index

    # === 保留字段 ===
    level = Column(String(64), nullable=True)            # 兼容旧版 title_level_1 / body
    extra_metadata = Column(JSON, default={})            # 扩展信息（headings 等）

    # === 关联 ===
    tags = relationship("ChunkTag", back_populates="chunk", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_chunks_doc_id", "doc_id"),
        Index("idx_chunks_chapter_title", "chapter_title"),  # 按章溯源
        Index("idx_chunks_clause_title", "clause_title"),    # 按条款溯源
    )


class QaLog(Base):
    __tablename__ = "qa_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(Text)
    answer = Column(Text)
    sources = Column(JSON)
    response_time = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Tag(Base):
    __tablename__ = "tags"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(64), unique=True, nullable=False)

    chunk_tags = relationship("ChunkTag", back_populates="tag", cascade="all, delete-orphan")
    document_tags = relationship("DocumentTag", back_populates="tag", cascade="all, delete-orphan")


class DocumentTag(Base):
    """文档级别的标签关联（保留备用）"""
    __tablename__ = "document_tags"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"))
    tag_id = Column(UUID(as_uuid=True), ForeignKey("tags.id", ondelete="CASCADE"))

    tag = relationship("Tag", back_populates="document_tags")


class ChunkTag(Base):
    """分块级别的知识点标签关联（核心功能）"""
    __tablename__ = "chunk_tags"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="CASCADE"))
    tag_id = Column(UUID(as_uuid=True), ForeignKey("tags.id", ondelete="CASCADE"))
    confidence = Column(Float, default=1.0)   # 自动打标置信度（人工标记为 1.0）

    chunk = relationship("Chunk", back_populates="tags")
    tag = relationship("Tag", back_populates="chunk_tags")

    __table_args__ = (
        Index("uq_chunk_tag", "chunk_id", "tag_id", unique=True),
        Index("ix_chunk_tags_chunk_id", "chunk_id"),
    )