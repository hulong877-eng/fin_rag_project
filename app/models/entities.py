from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel


class KnowledgeChunk(BaseModel):
    """知识块实体"""
    id: str
    content: str
    source: str
    embedding: Optional[List[float]] = None
    metadata: dict = {}
    created_at: datetime = datetime.now()


class Document(BaseModel):
    """文档实体"""
    id: str
    filename: str
    file_type: str
    file_path: str
    file_size: int
    chunks_count: int = 0
    uploaded_at: datetime = datetime.now()
    processed: bool = False


class Question(BaseModel):
    """问题实体"""
    id: str
    content: str
    timestamp: datetime = datetime.now()


class Answer(BaseModel):
    """答案实体"""
    id: str
    question_id: str
    content: str
    sources: List[str] = []
    confidence_score: float = 0.0
    response_time: float = 0.0
    created_at: datetime = datetime.now()


class Conversation(BaseModel):
    """对话实体"""
    id: str
    messages: List[dict] = []
    created_at: datetime = datetime.now()
    updated_at: datetime = datetime.now()


class Tag(BaseModel):
    """标签实体（用于知识点分类）"""
    id: str
    name: str
    description: Optional[str] = None
    parent_id: Optional[str] = None
    created_at: datetime = datetime.now()