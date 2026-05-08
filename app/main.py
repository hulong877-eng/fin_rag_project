import os
from fastapi.staticfiles import StaticFiles
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config
from app.api import chat, documents
from app.utils.logger import setup_logger, logger   # 只导入一次，同时导入 logger
from app.database import engine, Base
from app.core.bm25_index import BM25Index
from app.services.document_service import rebuild_bm25_index

setup_logger()
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    # 确保 data 目录存在
    os.makedirs("data", exist_ok=True)
    
    bm25 = BM25Index(persist_path=Config.BM25_INDEX_PATH)
    if not bm25.load():
        logger.info("BM25 持久化文件未找到，开始重建索引...")
        await rebuild_bm25_index()
    else:
        logger.info("BM25 索引从磁盘加载成功")
    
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