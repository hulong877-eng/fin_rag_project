import sys
sys.path.append('.')  # 确保能找到 app 模块

from app.core.llm_client import LLMClient
from app.config import Config

print("配置检查:")
print(f"  API Key: {Config.DASHSCOPE_API_KEY[:20]}..." if Config.DASHSCOPE_API_KEY else "  API Key: ❌ 未设置")
print(f"  LLM 模型: {Config.LLM_MODEL}")
print()

client = LLMClient()
response = client.generate("你好，请简单介绍一下你自己")

print("回答:", response)