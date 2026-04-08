import os
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from datetime import datetime

from app.config import Config
from app.services.document_service import DocumentService
from app.models.schemas import FileUploadResponse

router = APIRouter(prefix="/api/documents", tags=["文档管理"])
document_service = DocumentService()

# 确保上传目录存在
os.makedirs(Config.UPLOAD_DIR, exist_ok=True)


@router.post("/upload", response_model=FileUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """上传文档（支持 PDF、Word、TXT、图片）"""
    
    # 检查文件类型
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型。支持的类型: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )
    
    # 检查文件大小
    file.file.seek(0, 2)  # 移动到文件末尾
    file_size = file.file.tell()
    file.file.seek(0)  # 回到开头
    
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
    
    # 处理文档（解析、分割、向量化、存储）
    try:
        result = await document_service.process_document(file_path, file.filename)

        
        return FileUploadResponse(
            filename=file.filename,
            file_type=file_ext[1:],
            chunks_count=result["chunks_count"],
            status="success",
            message=f"文档处理成功，共 {result['chunks_count']} 个文本块"
        )
        
    except Exception as e:
        # 处理失败时删除已保存的文件
        os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")


@router.get("/list")
async def list_documents():
    """列出已上传的文档"""
    documents = []
    
    for filename in os.listdir(Config.UPLOAD_DIR):
        file_path = os.path.join(Config.UPLOAD_DIR, filename)
        if os.path.isfile(file_path):
            stat = os.stat(file_path)
            documents.append({
                "filename": filename,
                "size": stat.st_size,
                "upload_time": datetime.fromtimestamp(stat.st_ctime).isoformat()
            })
    
    return {"documents": documents, "total": len(documents)}


@router.delete("/{filename}")
async def delete_document(filename: str):
    """删除文档"""
    file_path = os.path.join(Config.UPLOAD_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="文档不存在")
    
    os.remove(file_path)
    
    return {"message": f"文档 {filename} 已删除"}