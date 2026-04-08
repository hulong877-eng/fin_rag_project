from typing import Dict, List
from app.core.rag_engine import RAGEngine
from app.core.llm_client import LLMClient
from app.config import Config
from app.utils.logger import logger

class ChatService:
    """聊天服务"""
    
    def __init__(self):
        self.rag_engine = RAGEngine()
        self.llm_client = LLMClient()
    
    async def ask(self, question: str, top_k: int = Config.TOP_K) -> Dict:
        """回答问题"""
        # 1. 检索相关文档
        contexts = self.rag_engine.retrieve(question, top_k)
        
        if not contexts:
            return {
                "question": question,
                "answer": "抱歉，知识库中没有找到相关信息。",
                "sources": []
            }
        
        # 2. 构建提示词
        prompt, system_prompt = self.llm_client.build_rag_prompt(question, contexts)
        answer = self.llm_client.generate(prompt, system_prompt=system_prompt)
        
        # 4. 返回结果
        return {
            "question": question,
            "answer": answer,
            "sources": contexts
        }
    
    def get_documents_count(self) -> int:
        """获取知识库文档数量"""
        return self.rag_engine.vector_store.count()