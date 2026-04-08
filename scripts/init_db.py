#!/usr/bin/env python
"""
初始化数据库脚本
创建必要的目录和文件结构
"""

import os
import sys
import json
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Config


def init_directories():
    """创建必要的目录"""
    directories = [
        "./data",
        Config.UPLOAD_DIR,
        "./data/faiss_index",
        "./data/knowledge_base",
        "./logs",
        "./data/uploads"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ 创建目录: {directory}")


def init_knowledge_base():
    """初始化知识库文件"""
    kb_path = "./data/knowledge_base/knowledge.json"
    
    if not os.path.exists(kb_path):
        initial_data = {
            "knowledge_items": [],
            "tags": [],
            "created_at": None,
            "last_updated": None
        }
        
        with open(kb_path, 'w', encoding='utf-8') as f:
            json.dump(initial_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 创建知识库文件: {kb_path}")
    else:
        print(f"⚠️ 知识库文件已存在: {kb_path}")


def init_env_file():
    """检查 .env 文件是否存在"""
    env_path = ".env"
    
    if not os.path.exists(env_path):
        sample_env = """# 应用配置
DEBUG=True
HOST=127.0.0.1
PORT=8000

# 通义千问 API Key（需要申请）
DASHSCOPE_API_KEY=your-api-key-here
LLM_MODEL=qwen-plus
EMBEDDING_MODEL=text-embedding-v1

# RAG 配置
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=3

# 文件上传
UPLOAD_DIR=./data/uploads
MAX_FILE_SIZE=10485760
ALLOWED_EXTENSIONS=.pdf,.docx,.txt,.png,.jpg,.jpeg

# FAISS 配置
FAISS_INDEX_PATH=./data/faiss_index
VECTOR_DIM=1536
"""
        with open(env_path, 'w', encoding='utf-8') as f:
            f.write(sample_env)
        
        print(f"✅ 创建 .env 文件（请填写 API Key）")
        print(f"⚠️ 警告: 请编辑 .env 文件，填写你的 DASHSCOPE_API_KEY")
    else:
        print(f"✅ .env 文件已存在")


def check_dependencies():
    """检查依赖是否安装"""
    required_packages = [
        'fastapi',
        'uvicorn',
        'langchain',
        'faiss',
        'dashscope',
        'pydantic',
        'python_dotenv'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ 缺少依赖: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
    else:
        print("✅ 所有依赖已安装")


def main():
    print("=" * 50)
    print("初始化金融制度问答系统")
    print("=" * 50)
    
    # 1. 创建目录
    print("\n1. 创建目录...")
    init_directories()
    
    # 2. 初始化知识库
    print("\n2. 初始化知识库...")
    init_knowledge_base()
    
    # 3. 检查 .env 文件
    print("\n3. 检查配置文件...")
    init_env_file()
    
    # 4. 检查依赖
    print("\n4. 检查依赖...")
    check_dependencies()
    
    print("\n" + "=" * 50)
    print("✅ 初始化完成！")
    print("=" * 50)
    print("\n下一步:")
    print("1. 编辑 .env 文件，填写 DASHSCOPE_API_KEY")
    print("2. 运行: python -m app.main")
    print("3. 访问: http://127.0.0.1:8000/docs")


if __name__ == "__main__":
    main()