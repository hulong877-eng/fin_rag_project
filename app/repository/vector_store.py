import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Optional, Tuple
from app.config import Config
from app.utils.logger import logger

class VectorStore:
    def __init__(self, dimension: int = Config.VECTOR_DIM):
        self.dimension = dimension
        self.index_path = Config.FAISS_INDEX_PATH

        # 使用带 ID 映射的索引
        base_index = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIDMap(base_index)
        self.id_to_meta = {}          # faiss_index -> {"chunk_id": str, "doc_id": str}
        self.next_id = 0

        self._load()

    def add(self, embeddings: List[np.ndarray], chunk_ids: List[str], doc_id: str) -> List[int]:
        """
        添加向量，返回每个向量分配的 faiss_index 列表
        """
        if not embeddings:
            return []
        embeddings = np.array(embeddings).astype('float32')
        ids = np.arange(self.next_id, self.next_id + len(embeddings)).astype(np.int64)
        self.index.add_with_ids(embeddings, ids)

        assigned_indices = []
        for idx, chunk_id in zip(ids, chunk_ids):
            self.id_to_meta[int(idx)] = {"chunk_id": chunk_id, "doc_id": doc_id}
            assigned_indices.append(int(idx))

        self.next_id += len(embeddings)
        self._save()
        logger.info(f"已添加 {len(embeddings)} 个向量到 FAISS，索引范围 {min(assigned_indices)}-{max(assigned_indices)}")
        return assigned_indices

    def search(self, query_embedding: np.ndarray, top_k: int, filter_doc_ids: set = None) -> List[Dict]:
        """
        返回: [{"faiss_index": int, "score": float}, ...]
        """
        if self.index.ntotal == 0:
            return []
        query_vec = np.array([query_embedding]).astype('float32')
        # 多取一些以便过滤
        distances, indices = self.index.search(query_vec, min(top_k * 3, self.index.ntotal))

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            meta = self.id_to_meta.get(int(idx))
            if not meta:
                continue
            if filter_doc_ids is not None and meta["doc_id"] not in filter_doc_ids:
                continue
            results.append({
                "faiss_index": int(idx),
                "score": float(1 / (1 + dist))
            })
            if len(results) >= top_k:
                break
        return results

    def count(self) -> int:
        return self.index.ntotal

    def _save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, f"{self.index_path}.faiss")
        with open(f"{self.index_path}.meta", 'wb') as f:
            pickle.dump({
                "id_to_meta": self.id_to_meta,
                "next_id": self.next_id
            }, f)

    def _load(self):
        if os.path.exists(f"{self.index_path}.faiss"):
            self.index = faiss.read_index(f"{self.index_path}.faiss")
            with open(f"{self.index_path}.meta", 'rb') as f:
                data = pickle.load(f)
                self.id_to_meta = data["id_to_meta"]
                self.next_id = data["next_id"]
            logger.info(f"已加载 FAISS 索引，共 {self.count()} 条向量")