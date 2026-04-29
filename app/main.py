
import os
from fastapi.staticfiles import StaticFiles
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
#FastAPI 框架内部内置了自动生成 API 文档的能力
#而Swagger UI专门用来读取 FastAPI 生成的那份 OpenAPI 文档，并将其渲染成我们在浏览器里看到的、可以交互测试的精美网页界面
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config
from app.api import chat, documents
from app.utils.logger import setup_logger
from app.database import engine, Base

# 设置日志
setup_logger()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时创建数据库表
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    # 关闭时清理连接
    await engine.dispose()

# 创建应用
app = FastAPI(
    title=Config.APP_NAME,
    version=Config.APP_VERSION,
    description="基于 RAG 的金融制度知识问答系统",
    lifespan=lifespan
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(chat.router)
app.include_router(documents.router)

# 挂载静态文件服务
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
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