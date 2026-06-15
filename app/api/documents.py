import os
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Request, Depends
from typing import List, Optional
from datetime import datetime
from app.config import Config
from app.services.document_service import DocumentService, rebuild_bm25_index
from app.models.schemas import FileUploadResponse
from sqlalchemy import select, delete, func
from app.database import AsyncSessionLocal
from app.models.orm import Document, Chunk, ChunkTag, Tag
from uuid import UUID
from app.utils.logger import logger

router = APIRouter(prefix="/api/documents", tags=["文档管理"])

os.makedirs(Config.UPLOAD_DIR, exist_ok=True)


def get_document_service(request: Request) -> DocumentService:
    return request.app.state.document_service


@router.post("/upload", response_model=FileUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    source: Optional[str] = Query(None, description="文档来源，如'上海监管局'"),
    category: Optional[str] = Query(None, description="文档分类，如'银行类'"),
    document_service: DocumentService = Depends(get_document_service),
):
    """上传文档（支持 PDF、Word、TXT、图片），可指定来源和分类"""
    # 检查文件类型
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型。支持的类型: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )
    
    # 检查文件大小
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size > Config.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大。最大支持 {Config.MAX_FILE_SIZE // 1024 // 1024}MB"
        )
    
    # 保存文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = os.path.join(Config.UPLOAD_DIR, safe_filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        result = await document_service.process_document(
            file_path, 
            file.filename,
            source=source,
            category=category
        )
        
        return FileUploadResponse(
            filename=file.filename,
            file_type=file_ext[1:],
            chunks_count=result.get("total_chunks", 0),
            status="success",
            message=f"文档处理成功，共 {result.get('total_chunks', 0)} 个文本块"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"文档处理失败: {file.filename}")
        if os.path.exists(file_path):
            os.remove(file_path)
        msg = str(e)
        if "文档已存在" in msg:
            raise HTTPException(status_code=409, detail="该文件已上传过，请勿重复上传")
        raise HTTPException(status_code=500, detail=f"文档处理失败: {msg}")
@router.get("/list")
async def list_documents():
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Document).order_by(Document.upload_time.desc()))
        docs = result.scalars().all()

    return {
        "documents": [
            {
                "id": str(doc.id),
                "filename": doc.file_name,
                "original_name": doc.original_name,
                "chunks_count": doc.total_chunks
            }
            for doc in docs
        ],
        "total": len(docs)
    }


@router.get("/{doc_id}/chunks")
async def list_document_chunks(doc_id: UUID, page: int = 1, page_size: int = 200):
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Chunk).where(Chunk.doc_id == doc_id).order_by(Chunk.chunk_index)
        )
        chunks = result.scalars().all()
        chunk_ids = [c.id for c in chunks]
        tag_result = await db.execute(
            select(ChunkTag.chunk_id, Tag.name, Tag.id)
            .join(Tag, ChunkTag.tag_id == Tag.id)
            .where(ChunkTag.chunk_id.in_(chunk_ids))
        )
        tag_map = {}
        for cid, tname, tid in tag_result.all():
            tag_map.setdefault(cid, []).append({"name": tname, "id": str(tid)})
    return {
        "chunks": [
            {
                "id": str(c.id),
                "chunk_index": c.chunk_index,
                "content": c.content,
                "content_preview": c.content[:200] + "..." if len(c.content) > 200 else c.content,
                "chapter_title": c.chapter_title,
                "section_title": c.section_title,
                "clause_title": c.clause_title,
                "api_type": c.api_type,
                "breadcrumb": " > ".join(filter(None, [c.chapter_title, c.section_title, c.clause_title])),
                "tags": tag_map.get(c.id, [])
            }
            for c in chunks
        ],
        "total": len(chunks)
    }



@router.delete("/{filename}")
async def delete_document(
    filename: str,
    document_service: DocumentService = Depends(get_document_service),
):
    """
    删除文档：同时删除磁盘文件、数据库记录、向量存储中的向量
    """
    # 磁盘文件可能带时间戳前缀，glob 匹配
    import glob as _glob
    for _fp in _glob.glob(os.path.join(Config.UPLOAD_DIR, f"*_{filename}")):
        if os.path.exists(_fp):
            os.remove(_fp)
    
    
    doc_id = None
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Document).where(Document.file_name == filename)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="文档不存在")
        doc_id = str(doc.id)
    
    # 2. 通过 DocumentService 删除（数据库记录 + 向量）
    try:
        success = await document_service.delete_document(doc_id)
        if not success:
            raise HTTPException(status_code=500, detail="删除文档失败")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档时出错: {str(e)}")
    
    return {"message": f"文档 {filename} 已删除", "doc_id": doc_id}


@router.post("/upload-batch")
async def upload_batch(
    files: List[UploadFile] = File(...),
    document_service: DocumentService = Depends(get_document_service),
):
    """批量上传文档（支持同时上传多个文件）"""
    results = []
    success_count = 0
    fail_count = 0
    
    for file in files:
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in Config.ALLOWED_EXTENSIONS:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": f"不支持的文件类型。支持的类型: {', '.join(Config.ALLOWED_EXTENSIONS)}"
            })
            fail_count += 1
            continue
        
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
        
        if file_size > Config.MAX_FILE_SIZE:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": f"文件过大。最大支持 {Config.MAX_FILE_SIZE // 1024 // 1024}MB"
            })
            fail_count += 1
            continue
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_filename = f"{timestamp}_{file.filename}"
        file_path = os.path.join(Config.UPLOAD_DIR, safe_filename)
        
        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            # 批量上传暂不支持指定 source/category，可根据需要扩展
            result = await document_service.process_document(file_path, file.filename, skip_bm25=True)
            
            results.append({
                "filename": file.filename,
                "status": "success",
                "chunks_count": result.get("total_chunks", 0)
            })
            success_count += 1
            
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": str(e)
            })
            fail_count += 1
            # 批量上传完成后，统一重建 BM25
    if success_count > 0:
        await rebuild_bm25_index()
    return {
        "results": results,
        "summary": {
            "total": len(files),
            "success": success_count,
            "failed": fail_count
        }
    }