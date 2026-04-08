#!/usr/bin/env python
"""
加载初始数据脚本
批量导入金融制度文档
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Config
from app.services.document_service import DocumentService
from app.utils.logger import logger


# 示例金融制度知识点（可作为种子数据）
SEED_KNOWLEDGE = [
    {
        "content": "《商业银行资本管理办法》要求商业银行核心一级资本充足率不得低于5%，一级资本充足率不得低于6%，资本充足率不得低于8%。",
        "tags": ["银行监管", "资本管理", "商业银行"],
        "source": "银保监会"
    },
    {
        "content": "根据《证券法》规定，证券公司应当建立健全内部控制制度，防范和控制风险。证券公司不得为其股东或者股东的关联方提供融资或者担保。",
        "tags": ["证券监管", "证券公司", "内部控制"],
        "source": "证监会"
    },
    {
        "content": "《保险法》规定，保险公司应当按照监管规定提取各项责任准备金。保险公司的资金运用必须稳健，遵循安全性原则。",
        "tags": ["保险监管", "保险公司", "资金运用"],
        "source": "银保监会"
    },
    {
        "content": "《金融消费者权益保护实施办法》要求金融机构应当建立健全金融消费者权益保护机制，保障金融消费者财产安全权、知情权、自主选择权、公平交易权等八项基本权利。",
        "tags": ["消费者保护", "金融机构", "权益保护"],
        "source": "人民银行"
    },
    {
        "content": "《反洗钱法》规定，金融机构应当建立健全反洗钱内部控制制度，履行客户身份识别、大额交易和可疑交易报告、客户身份资料和交易记录保存等义务。",
        "tags": ["反洗钱", "合规管理", "金融机构"],
        "source": "人民银行"
    }
]


class DataLoader:
    """数据加载器"""
    
    def __init__(self):
        self.document_service = DocumentService()
        self.knowledge_base_path = "./data/knowledge_base/knowledge.json"
    
    def load_seed_knowledge(self):
        """加载种子知识数据"""
        print(f"加载 {len(SEED_KNOWLEDGE)} 条初始知识点...")
        
        # 加载现有知识库
        existing = self._load_knowledge_base()
        
        # 获取已有的知识点内容（去重）
        existing_contents = {item["content"] for item in existing.get("knowledge_items", [])}
        
        # 添加新知识点
        new_count = 0
        for item in SEED_KNOWLEDGE:
            if item["content"] not in existing_contents:
                existing.setdefault("knowledge_items", []).append({
                    "id": f"kb_{len(existing['knowledge_items']) + 1}",
                    **item,
                    "created_at": None
                })
                new_count += 1
        
        # 保存
        if new_count > 0:
            self._save_knowledge_base(existing)
            print(f"✅ 添加了 {new_count} 条新知识点")
        else:
            print("⚠️ 没有新知识点需要添加")
    
    def load_documents_from_directory(self, directory: str = "./data/uploads"):
        """从目录加载文档"""
        if not os.path.exists(directory):
            print(f"⚠️ 目录不存在: {directory}")
            return
        
        files = os.listdir(directory)
        if not files:
            print(f"⚠️ 目录为空: {directory}")
            return
        
        print(f"从 {directory} 加载 {len(files)} 个文档...")
        
        # 这里可以批量处理文档
        # 实际使用时可以根据需要实现
    
    def load_tags(self, tags_file: str = None):
        """加载标签数据"""
        if tags_file and os.path.exists(tags_file):
            with open(tags_file, 'r', encoding='utf-8') as f:
                tags = json.load(f)
            
            existing = self._load_knowledge_base()
            existing["tags"] = tags
            self._save_knowledge_base(existing)
            print(f"✅ 加载了 {len(tags)} 个标签")
    
    def _load_knowledge_base(self) -> Dict:
        """加载知识库"""
        if os.path.exists(self.knowledge_base_path):
            with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"knowledge_items": [], "tags": []}
    
    def _save_knowledge_base(self, data: Dict):
        """保存知识库"""
        os.makedirs(os.path.dirname(self.knowledge_base_path), exist_ok=True)
        with open(self.knowledge_base_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_statistics(self):
        """获取数据统计"""
        kb = self._load_knowledge_base()
        
        print("\n" + "=" * 50)
        print("知识库统计")
        print("=" * 50)
        print(f"知识点数量: {len(kb.get('knowledge_items', []))}")
        print(f"标签数量: {len(kb.get('tags', []))}")
        print("=" * 50)


def main():
    print("=" * 50)
    print("加载金融制度数据")
    print("=" * 50)
    
    loader = DataLoader()
    
    # 1. 加载种子知识
    print("\n1. 加载初始知识点...")
    loader.load_seed_knowledge()
    
    # 2. 显示统计
    print("\n2. 统计信息...")
    loader.get_statistics()
    
    print("\n✅ 数据加载完成！")
    print("\n下一步:")
    print("1. 运行: python -m app.main")
    print("2. 测试接口: POST /api/chat/ask")


if __name__ == "__main__":
    main()