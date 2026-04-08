import json
import os
from typing import List, Dict, Optional
from datetime import datetime
from app.config import Config


class KnowledgeBase:
    """知识库管理 - 存储结构化知识和标签"""
    
    def __init__(self, db_path: str = "./data/knowledge_base.json"):
        self.db_path = db_path
        self.knowledge_items = []
        self.tags = []
        
        # 确保目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # 加载已有数据
        self._load()
    
    def add_knowledge(self, content: str, source: str, tags: List[str] = None) -> str:
        """添加知识点"""
        knowledge_id = f"kb_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        item = {
            "id": knowledge_id,
            "content": content,
            "source": source,
            "tags": tags or [],
            "created_at": datetime.now().isoformat()
        }
        
        self.knowledge_items.append(item)
        self._save()
        
        return knowledge_id
    
    def add_tags(self, tag_names: List[str]) -> None:
        """添加标签"""
        for name in tag_names:
            if not any(t["name"] == name for t in self.tags):
                self.tags.append({
                    "id": f"tag_{len(self.tags) + 1}",
                    "name": name,
                    "created_at": datetime.now().isoformat()
                })
        self._save()
    
    def get_knowledge_by_tags(self, tags: List[str]) -> List[Dict]:
        """根据标签检索知识点"""
        results = []
        for item in self.knowledge_items:
            if any(tag in item["tags"] for tag in tags):
                results.append(item)
        return results
    
    def search_knowledge(self, keyword: str) -> List[Dict]:
        """关键词搜索知识点"""
        keyword_lower = keyword.lower()
        results = []
        
        for item in self.knowledge_items:
            if keyword_lower in item["content"].lower():
                results.append(item)
        
        return results
    
    def get_all_tags(self) -> List[Dict]:
        """获取所有标签"""
        return self.tags
    
    def get_statistics(self) -> Dict:
        """获取知识库统计信息"""
        return {
            "total_knowledge_items": len(self.knowledge_items),
            "total_tags": len(self.tags),
            "last_updated": datetime.now().isoformat()
        }
    
    def _save(self):
        """保存到文件"""
        data = {
            "knowledge_items": self.knowledge_items,
            "tags": self.tags,
            "last_saved": datetime.now().isoformat()
        }
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def _load(self):
        """从文件加载"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.knowledge_items = data.get("knowledge_items", [])
                    self.tags = data.get("tags", [])
            except (json.JSONDecodeError, FileNotFoundError):
                self.knowledge_items = []
                self.tags = []