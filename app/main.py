import os
from fastapi.staticfiles import StaticFiles
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config
from app.api import chat, documents, tags
from app.utils.logger import setup_logger, logger
from app.database import engine, Base
import app.core.rag_instance as ri
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService, rebuild_bm25_index

setup_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

    bm25_ok = ri.init_rag()
    if not bm25_ok:
        logger.info("BM25 索引加载失败，尝试从数据库重建...")
        try:
            await rebuild_bm25_index()
        except Exception as e:
            logger.error(f"BM25 索引重建失败，服务将以纯向量检索模式运行: {e}")

    app.state.rag_engine = ri.rag_engine
    app.state.chat_service = ChatService()
    app.state.document_service = DocumentService()
    import jieba
    jieba.initialize()
    logger.info("所有服务初始化完成")

    yield
    await engine.dispose()

app = FastAPI(
    title=Config.APP_NAME,
    version=Config.APP_VERSION,
    description="基于 RAG 的金融制度知识问答系统",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(tags.router)

static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.middleware("http")
async def add_process_time_header(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.DEBUG
    )