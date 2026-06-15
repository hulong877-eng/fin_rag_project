from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select, func, delete
from sqlalchemy.orm import joinedload, selectinload
from app.database import AsyncSessionLocal
from app.models.orm import Tag, Chunk, ChunkTag, DocumentTag, Document
from uuid import UUID

router = APIRouter(prefix="/api", tags=["标签管理"])

# 请求体模型
class TagCreate(BaseModel):
    name: str

class TagAssign(BaseModel):
    tag_name: str

# ==================== 标签字典接口 ====================
@router.get("/tags")
async def list_tags():
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Tag))
        tags = result.scalars().all()
    return {"tags": [{"id": str(t.id), "name": t.name} for t in tags]}

@router.post("/tags")
async def create_tag(payload: TagCreate):
    async with AsyncSessionLocal() as db:
        existing = await db.execute(select(Tag).where(Tag.name == payload.name))# 检查是否已存在同名标签
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="标签名称已存在")
        tag = Tag(name=payload.name)
        db.add(tag)
        await db.commit()
        return {"id": str(tag.id), "name": tag.name}

@router.delete("/tags/{tag_id}")
async def delete_tag(tag_id: UUID):
    async with AsyncSessionLocal() as db:
        tag = await db.get(Tag, tag_id)
        if not tag:
            raise HTTPException(status_code=404, detail="标签不存在")
        await db.delete(tag)
        await db.commit()
    return {"status": "deleted"}

# ==================== Chunk 标签关联接口 ====================
@router.get("/chunks/{chunk_id}/tags")
async def get_chunk_tags(chunk_id: UUID):
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Tag.name, ChunkTag.confidence)
            .join(ChunkTag, Tag.id == ChunkTag.tag_id)
            .where(ChunkTag.chunk_id == chunk_id)
        )
        rows = result.all()
    return [{"name": row[0], "confidence": row[1]} for row in rows]

@router.post("/chunks/{chunk_id}/tags")
async def add_chunk_tag(chunk_id: UUID, payload: TagAssign):
    async with AsyncSessionLocal() as db:
        # 查找或创建标签
        tag = await db.execute(select(Tag).where(Tag.name == payload.tag_name))
        tag = tag.scalar_one_or_none()
        if not tag:
            # 自动创建新标签
            tag = Tag(name=payload.tag_name)
            db.add(tag)
            await db.flush()

        # 检查是否已关联
        existing = await db.execute(
            select(ChunkTag).where(
                ChunkTag.chunk_id == chunk_id,
                ChunkTag.tag_id == tag.id
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="标签已关联")

        ct = ChunkTag(chunk_id=chunk_id, tag_id=tag.id, confidence=1.0)
        db.add(ct)
        await db.commit()
    return {"status": "ok", "tag_name": tag.name}

@router.delete("/chunks/{chunk_id}/tags/{tag_id}")
async def remove_chunk_tag(chunk_id: UUID, tag_id: UUID):
    async with AsyncSessionLocal() as db:
        ct = await db.execute(
            select(ChunkTag).where(
                ChunkTag.chunk_id == chunk_id,
                ChunkTag.tag_id == tag_id
            )
        )
        ct = ct.scalar_one_or_none()
        if not ct:
            raise HTTPException(status_code=404, detail="未找到该标签关联")
        await db.delete(ct)
        await db.commit()
    return {"status": "deleted"}

# ==================== 文档块查询接口（用于前端标签管理） ====================
@router.get("/documents/{doc_id}/chunks")
async def get_document_chunks(
    doc_id: UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200)
):
    async with AsyncSessionLocal() as db:
        # 总数
        total = await db.scalar(
            select(func.count(Chunk.id)).where(Chunk.doc_id == doc_id)
        )
        # 分页查询（selectinload 避免 joinedload 导致的分页计数错误）
        result = await db.execute(
            select(Chunk)
            .options(selectinload(Chunk.tags).selectinload(ChunkTag.tag))
            .where(Chunk.doc_id == doc_id)
            .order_by(Chunk.chunk_index)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        chunks = result.unique().scalars().all()

        chunks_data = []
        for c in chunks:
            tags = [
                {"id": str(ct.tag.id), "name": ct.tag.name, "confidence": ct.confidence}
                for ct in c.tags
            ] if c.tags else []

            # 构建溯源路径: "章 > 节 > 条"
            breadcrumb = " > ".join(
                h for h in [c.chapter_title, c.section_title, c.clause_title] if h
            ) or None

            chunks_data.append({
                "id": str(c.id),
                "chunk_index": c.chunk_index,
                "content": c.content if c.content else "",
                "content_preview": c.content[:200] if c.content else "",
                "content_length": len(c.content) if c.content else 0,
                "api_type": c.api_type,
                "api_subtype": c.api_subtype,
                "chapter_title": c.chapter_title,
                "section_title": c.section_title,
                "clause_title": c.clause_title,
                "breadcrumb": breadcrumb,
                "confidence": c.confidence,
                "tags": tags
            })

    return {
        "chunks": chunks_data,
        "total": total,
        "page": page,
        "page_size": page_size
    }


@router.get("/chunks/all")
async def get_all_chunks(
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500)
):
    """获取所有文档的全部 chunk，含文档名和标签"""
    from app.models.orm import Document

    async with AsyncSessionLocal() as db:
        total = await db.scalar(select(func.count(Chunk.id)))

        result = await db.execute(
            select(Chunk, Document.original_name)
            .join(Document, Chunk.doc_id == Document.id)
            .options(selectinload(Chunk.tags).selectinload(ChunkTag.tag))
            .order_by(Document.original_name, Chunk.chunk_index)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = result.unique().all()

        chunks_data = []
        for c, doc_name in rows:
            tags = [{"name": ct.tag.name, "id": str(ct.tag.id)} for ct in c.tags] if c.tags else []
            chunks_data.append({
                "id": str(c.id),
                "chunk_index": c.chunk_index,
                "content": c.content if c.content else "",
                "doc_name": doc_name,
                "breadcrumb": " > ".join(
                    [h for h in (c.extra_metadata or {}).get("headings", []) if h]
                ) if c.extra_metadata else "",
                "tags": tags
            })

    return {
        "chunks": chunks_data,
        "total": total,
        "page": page,
        "page_size": page_size
    }


@router.get("/chunks/by-tag/{tag_id}")
async def get_chunks_by_tag_id(
    tag_id: UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500)
):
    """按标签 ID 筛选所有 chunk"""
    from app.models.orm import Document

    async with AsyncSessionLocal() as db:
        tag = await db.get(Tag, tag_id)
        if not tag:
            raise HTTPException(status_code=404, detail="标签不存在")

        total = await db.scalar(
            select(func.count(ChunkTag.id)).where(ChunkTag.tag_id == tag.id)
        )

        result = await db.execute(
            select(Chunk, Document.original_name)
            .join(Document, Chunk.doc_id == Document.id)
            .join(ChunkTag, Chunk.id == ChunkTag.chunk_id)
            .options(selectinload(Chunk.tags).selectinload(ChunkTag.tag))
            .where(ChunkTag.tag_id == tag.id)
            .order_by(Document.original_name, Chunk.chunk_index)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = result.unique().all()

        chunks_data = []
        for c, doc_name in rows:
            tags = [{"name": ct.tag.name, "id": str(ct.tag.id)} for ct in c.tags] if c.tags else []
            chunks_data.append({
                "id": str(c.id),
                "chunk_index": c.chunk_index,
                "content": c.content if c.content else "",
                "doc_name": doc_name,
                "breadcrumb": " > ".join(
                    [h for h in (c.extra_metadata or {}).get("headings", []) if h]
                ) if c.extra_metadata else "",
                "tags": tags
            })

    return {
        "chunks": chunks_data,
        "total": total,
        "page": page,
        "page_size": page_size
    }


@router.get("/chunks/by-tag")
async def get_chunks_by_tag(
    tag_name: str = Query(...),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200)
):
    """按标签名筛选 chunk（用于前端标签筛选）"""
    async with AsyncSessionLocal() as db:
        tag = await db.scalar(select(Tag).where(Tag.name == tag_name))
        if not tag:
            raise HTTPException(status_code=404, detail="标签不存在")

        total = await db.scalar(
            select(func.count(ChunkTag.id)).where(ChunkTag.tag_id == tag.id)
        )
        result = await db.execute(
            select(Chunk, ChunkTag.confidence)
            .join(ChunkTag, Chunk.id == ChunkTag.chunk_id)
            .where(ChunkTag.tag_id == tag.id)
            .order_by(ChunkTag.confidence.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = result.all()

        chunks_data = [{
            "id": str(c.id),
            "chunk_index": c.chunk_index,
            "content_preview": c.content[:200] if c.content else "",
            "content_length": len(c.content) if c.content else 0,
            "chapter_title": c.chapter_title,
            "section_title": c.section_title,
            "clause_title": c.clause_title,
            "breadcrumb": " > ".join(
                h for h in [c.chapter_title, c.section_title, c.clause_title] if h
            ) or None,
            "api_type": c.api_type,
            "tag_confidence": confidence
        } for c, confidence in rows]

    return {
        "chunks": chunks_data,
        "total": total,
        "page": page,
        "page_size": page_size
    }


@router.get("/chunks/by-tags")
async def get_chunks_by_tags(
    tag_names: str = Query(..., description="逗号分隔的标签名"),
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500)
):
    names = [n.strip() for n in tag_names.split(",") if n.strip()]
    if not names:
        raise HTTPException(400, "至少需要一个标签名")

    async with AsyncSessionLocal() as db:
        # 找到所有标签 ID
        tags_result = await db.execute(select(Tag).where(Tag.name.in_(names)))
        tag_ids = [t.id for t in tags_result.scalars().all()]
        if len(tag_ids) < len(names):
            return {"chunks": [], "total": 0, "page": page, "page_size": page_size}

        # 子查询：chunk_id 同时关联所有 tag_id 的
        sub = (
            select(ChunkTag.chunk_id)
            .where(ChunkTag.tag_id.in_(tag_ids))
            .group_by(ChunkTag.chunk_id)
            .having(func.count(func.distinct(ChunkTag.tag_id)) == len(tag_ids))
        ).subquery()

        total = await db.scalar(
            select(func.count()).select_from(sub)
        )

        result = await db.execute(
            select(Chunk, Document.original_name)
            .join(Document, Chunk.doc_id == Document.id)
            .options(selectinload(Chunk.tags).selectinload(ChunkTag.tag))
            .where(Chunk.id.in_(select(sub.c.chunk_id)))
            .order_by(Document.original_name, Chunk.chunk_index)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = result.unique().all()

    return {
        "chunks": [
            {
                "id": str(chunk.id),
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "content_preview": chunk.content[:200] if chunk.content else "",
                "doc_name": doc_name,
                "breadcrumb": " > ".join(
                    [h for h in (chunk.extra_metadata or {}).get("headings", []) if h]
                ) if chunk.extra_metadata else "",
                "tags": [
                    {"name": ct.tag.name, "id": str(ct.tag.id), "confidence": ct.confidence}
                    for ct in (chunk.tags or [])
                ]
            }
            for chunk, doc_name in rows
        ],
        "total": total,
        "page": page,
        "page_size": page_size
    }