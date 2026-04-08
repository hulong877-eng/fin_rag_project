from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time

from app.config import Config
from app.api import chat, document
from app.utils.logger import setup_logger

# 设置日志
setup_logger()

# 创建应用
app = FastAPI(
    title=Config.APP_NAME,
    version=Config.APP_VERSION,
    description="基于 RAG 的金融制度知识问答系统"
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
app.include_router(document.router)


@app.middleware("http")
async def add_process_time_header(request, call_next):
    """添加处理时间中间件"""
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