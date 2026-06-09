
#pytest测试

import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import tempfile
import json

from app.core.rag_engine import RAGEngine
from app.core.llm_client import LLMClient
from app.core.document_processor import DocumentProcessor
from app.utils.text_splitter import TextSplitter
from app.config import Config


class TestTextSplitter:
    """文本分割器测试"""
    
    def test_split_text(self):
        """测试文本分割"""
        splitter = TextSplitter(chunk_size=100, chunk_overlap=20)
        
        text = "这是一段测试文本。" * 20
        chunks = splitter.split_text(text)
        
        assert len(chunks) > 0
        assert all(len(chunk) <= 120 for chunk in chunks)  # 允许一些偏差
    
    def test_split_empty_text(self):
        """测试空文本分割"""
        splitter = TextSplitter()
        chunks = splitter.split_text("")
        assert chunks == []
        
        chunks = splitter.split_text("   ")
        assert chunks == []
    
    def test_split_short_text(self):
        """测试短文本分割"""
        splitter = TextSplitter(chunk_size=100)
        text = "短文本"
        chunks = splitter.split_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text


class TestDocumentProcessor:
    """文档处理器测试"""
    
    @classmethod
    def setup_class(cls):
        cls.processor = DocumentProcessor()
    
    def test_extract_txt(self):
        """测试提取 TXT 文本"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("测试文本内容")
            temp_path = f.name
        
        try:
            text = self.processor.extract_text(temp_path)
            assert text == "测试文本内容"
        finally:
            os.unlink(temp_path)
    
    def test_extract_nonexistent_file(self):
        """测试不存在的文件"""
        text = self.processor.extract_text("nonexistent.pdf")
        # 应该返回 None 或空字符串，取决于实现
        assert text is None or text == ""
    
    def test_unsupported_format(self):
        """测试不支持的文件格式"""
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            text = self.processor.extract_text(temp_path)
            assert text is None
        finally:
            os.unlink(temp_path)


class TestRAGEngine:
    """RAG 引擎测试（需要 API Key）"""
    
    @pytest.mark.skipif(
        not Config.DASHSCOPE_API_KEY or Config.DASHSCOPE_API_KEY == "your-api-key-here",
        reason="需要配置 DASHSCOPE_API_KEY"
    )
    @pytest.mark.asyncio
    async def test_add_and_retrieve(self):
        """测试添加和检索"""
        engine = RAGEngine()
        
        # 添加测试文档
        chunks = ["这是关于资本充足率的测试内容。", "这是关于反洗钱的测试内容。"]
        engine.add_documents(chunks, "test_source")
        
        # 检索
        results = await engine.retrieve("资本充足率", top_k=1)
        
        assert len(results) > 0
        assert "资本充足率" in results[0]["content"] or "资本" in results[0]["content"]


class TestLLMClient:
    """LLM 客户端测试（需要 API Key）"""
    
    @pytest.mark.skipif(
        not Config.DASHSCOPE_API_KEY or Config.DASHSCOPE_API_KEY == "your-api-key-here",
        reason="需要配置 DASHSCOPE_API_KEY"
    )
    def test_generate_response(self):
        """测试生成响应"""
        client = LLMClient()
        
        response = client.generate("你好，请简单介绍一下自己")
        
        assert response is not None
        assert len(response) > 0
        assert isinstance(response, str)
    
    def test_build_rag_prompt(self):
        """测试构建 RAG 提示词"""
        client = LLMClient()
        
        contexts = [
            {"content": "资本充足率是银行核心指标。", "source": "test1"},
            {"content": "反洗钱是金融机构义务。", "source": "test2"}
        ]
        
        prompt, system_prompt = client.build_rag_prompt("什么是资本充足率？", contexts)
        
        assert "资本充足率" in prompt
        assert "test1" in prompt or "test1" in system_prompt
        assert len(prompt) > 0


class TestVectorStore:
    """向量存储测试"""
    
    def test_empty_search(self):
        """测试空搜索"""
        from app.repository.vector_store import VectorStore
        
        # 使用临时路径
        original_path = Config.FAISS_INDEX_PATH
        Config.FAISS_INDEX_PATH = "./test_faiss_index"
        
        try:
            store = VectorStore()
            results = store.search([0.0] * Config.VECTOR_DIM, top_k=3)
            assert results == []
        finally:
            Config.FAISS_INDEX_PATH = original_path


if __name__ == "__main__":
    pytest.main([__file__, "-v"])