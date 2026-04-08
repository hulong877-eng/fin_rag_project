"""
API 接口测试
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient
from app.main import app


class TestHealthAPI:
    """健康检查接口测试"""
    
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)
    
    def test_health_check(self):
        """测试健康检查"""
        response = self.client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "service" in data
        assert "version" in data
    
    def test_ready_check(self):
        """测试就绪检查"""
        response = self.client.get("/api/health/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
    
    def test_live_check(self):
        """测试存活检查"""
        response = self.client.get("/api/health/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"


class TestChatAPI:
    """聊天接口测试"""
    
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)
    
    def test_ask_question(self):
        """测试提问接口"""
        response = self.client.post(
            "/api/chat/ask",
            json={"question": "什么是资本充足率？", "top_k": 3}
        )
        
        # 即使没有 API Key，也应该返回响应
        assert response.status_code == 200
        data = response.json()
        assert "question" in data
        assert "answer" in data
        assert "sources" in data
        assert "processing_time" in data
    
    def test_ask_empty_question(self):
        """测试空问题"""
        response = self.client.post(
            "/api/chat/ask",
            json={"question": "", "top_k": 3}
        )
        assert response.status_code == 422  # 验证错误
    
    def test_ask_long_question(self):
        """测试超长问题"""
        long_question = "测试" * 300  # 超过 500 字符
        response = self.client.post(
            "/api/chat/ask",
            json={"question": long_question, "top_k": 3}
        )
        assert response.status_code == 422


class TestDocumentAPI:
    """文档管理接口测试"""
    
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)
    
    def test_list_documents(self):
        """测试列出文档"""
        response = self.client.get("/api/documents/list")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert "total" in data
    
    def test_upload_invalid_file(self):
        """测试上传无效文件类型"""
        # 创建一个测试文件
        files = {"file": ("test.txt", b"test content", "text/plain")}
        response = self.client.post("/api/documents/upload", files=files)
        
        # 根据配置，可能允许 .txt，这里只是示例
        assert response.status_code in [200, 400]
    
    def test_delete_nonexistent_document(self):
        """测试删除不存在的文档"""
        response = self.client.delete("/api/documents/nonexistent.pdf")
        assert response.status_code == 404


class TestRootAPI:
    """根路径测试"""
    
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)
    
    def test_root_endpoint(self):
        """测试根路径"""
        response = self.client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data or "msg" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])