import sys
from loguru import logger
from app.config import Config

# 移除默认处理器
logger.remove()

# 添加控制台处理器
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="DEBUG" if Config.DEBUG else "INFO",
    colorize=True
)

# 添加文件处理器（保存到文件）
logger.add(
    "logs/app_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    compression="zip",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} - {message}",
    level="INFO"
)

# 导出 logger
__all__ = ["logger"]
def setup_logger():
    """配置日志（已自动配置）"""
    pass