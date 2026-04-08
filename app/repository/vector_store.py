import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Optional
from app.config import Config
from app.utils.logger import logger

class VectorStore:
    """FAISS 向量数据库"""
    
    def __init__(self, dimension: int = Config.VECTOR_DIM):
        self.dimension = dimension
        self.index_path = Config.FAISS_INDEX_PATH
        
        # 初始化索引
        self.index = faiss.IndexFlatL2(dimension)
        self.documents: List[str] = []
        self.metadatas: List[Dict] = []
        
        # 加载已有数据
        self._load()
    
    def add(self, embeddings: List[np.ndarray], documents: List[str], metadatas: List[Dict]):
        """添加向量和文档"""
        if not embeddings:
            return
        
        # 转换为 float32
        embeddings = np.array(embeddings).astype('float32')
        
        # 添加到 FAISS
        self.index.add(embeddings)
        
        # 存储文档
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        
        # 持久化
        self._save()
        
        logger.info(f"已添加 {len(documents)} 个文档块")
    
    def search(self, query_embedding: np.ndarray, top_k: int = Config.TOP_K) -> List[Dict]:
        """搜索相似文档"""
        if self.index.ntotal == 0:
            return []
        
        query_embedding = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.documents):
                results.append({
                    "content": self.documents[idx],
                    "source": self.metadatas[idx].get("source", "unknown"),
                    "score": float(1 / (1 + distances[0][i])),  # 距离转相似度
                    "distance": float(distances[0][i])
                })
        
        return results
    
    def count(self) -> int:
        """返回文档数量"""
        return len(self.documents)
    
    def _save(self):
        """持久化保存"""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # 保存 FAISS 索引
        faiss.write_index(self.index, f"{self.index_path}.faiss")
        
        # 保存元数据
        with open(f"{self.index_path}.meta", 'wb') as f:
            pickle.dump({
                "documents": self.documents,
                "metadatas": self.metadatas
            }, f)
    
    def _load(self):
        """加载持久化数据"""
        if os.path.exists(f"{self.index_path}.faiss"):
            self.index = faiss.read_index(f"{self.index_path}.faiss")
            with open(f"{self.index_path}.meta", 'rb') as f:
                data = pickle.load(f)
                self.documents = data["documents"]
                self.metadatas = data["metadatas"]
            logger.info(f"已加载 {self.count()} 个文档块")