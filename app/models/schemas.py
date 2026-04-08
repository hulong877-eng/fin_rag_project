from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    timestamp: datetime


class QuestionRequest(BaseModel):
    """提问请求"""
    question: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceInfo(BaseModel):
    """答案来源信息"""
    content: str
    source: str
    score: float


class QuestionResponse(BaseModel):
    """提问响应"""
    question: str
    answer: str
    sources: List[SourceInfo]
    processing_time: float  # 处理时间（秒）


class FileUploadResponse(BaseModel):
    """文件上传响应"""
    filename: str
    file_type: str
    chunks_count: int
    status: str
    message: str