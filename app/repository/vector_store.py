import faiss
import numpy as np
import pickle
import os
import json
from typing import List, Dict, Optional, Set
from sqlalchemy import select
from app.database import AsyncSessionLocal
from app.models.orm import Chunk
from app.config import Config
from app.utils.logger import logger

class VectorStore:
    """
    高可用向量存储：
    - 批量写入 + 预写日志 (WAL) 保障崩溃安全
    - 反向索引实现 O(1) 删除
    - 逻辑删除 + 外部重建，避免内存爆炸
    - 搜索前自动刷入缓冲区，保证实时性
    """

    def __init__(self, dimension: int = Config.VECTOR_DIM, batch_size: int = 1000):
        self.dimension = dimension
        self.index_path = Config.FAISS_INDEX_PATH
        self.batch_size = batch_size
        
        # 索引：初期使用 FlatL2 + IDMap，精度 100%
        base_index = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIDMap(base_index)
        
        # 缓冲区（攒满 batch_size 后批量写入）
        self.buffer_embeddings = []
        self.buffer_ids = []
        self.buffer_meta = []          # 临时元数据，写入索引后移入 id_to_meta
        
        # 主元数据：faiss_id -> {"chunk_id": str, "doc_id": str}
        self.id_to_meta: Dict[int, Dict] = {}
        
        # 反向索引：doc_id -> Set[faiss_id]（加速删除）
        self.doc_to_faiss: Dict[str, Set[int]] = {}
        
        self.next_id = 0
        
        # 逻辑删除集合（搜索时过滤）
        self.deleted_ids: Set[int] = set()
        
        # 预写日志路径
        self.wal_path = f"{self.index_path}.wal"
        
        self._load()

    # ---------- 添加向量（加入缓冲区） ----------
    def add(self, embeddings: List[np.ndarray], chunk_ids: List[str], doc_id: str) -> List[int]:
        """
        将向量加入缓冲区，返回预分配的 faiss_index 列表。
        当缓冲区满时自动批量写入 FAISS。
        """
        if not embeddings:
            return []

        assigned_indices = []
        for emb, chunk_id in zip(embeddings, chunk_ids):
            faiss_id = self.next_id
            self.buffer_embeddings.append(emb)
            self.buffer_ids.append(faiss_id)
            self.buffer_meta.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "faiss_id": faiss_id
            })
            assigned_indices.append(faiss_id)
            self.next_id += 1

        # 达到批次阈值，写入 FAISS
        if len(self.buffer_embeddings) >= self.batch_size:
            self.flush()

        logger.debug(f"缓冲区累积 {len(self.buffer_embeddings)} 条向量")
        return assigned_indices

    # ---------- 强制刷盘（批量写入） ----------
    def flush(self):
        """将缓冲区数据批量写入 FAISS 索引，并持久化到磁盘"""
        if not self.buffer_embeddings:
            return

        # 1. 元数据先记入 WAL
        self._write_wal(self.buffer_meta)

        # 2. 批量写入 FAISS
        embeddings = np.array(self.buffer_embeddings).astype('float32')
        ids = np.array(self.buffer_ids).astype(np.int64)
        self.index.add_with_ids(embeddings, ids)

        # 3. 更新内存映射（id_to_meta + 反向索引）
        for meta in self.buffer_meta:
            faiss_id = meta['faiss_id']
            doc_id = meta['doc_id']
            chunk_id = meta['chunk_id']
            self.id_to_meta[faiss_id] = {
                "chunk_id": chunk_id,
                "doc_id": doc_id
            }
            # 维护反向索引
            if doc_id not in self.doc_to_faiss:
                self.doc_to_faiss[doc_id] = set()
            self.doc_to_faiss[doc_id].add(faiss_id)

        added_count = len(self.buffer_meta)
        self.buffer_embeddings.clear()
        self.buffer_ids.clear()
        self.buffer_meta.clear()

        # 4. 落盘完整索引和元数据
        self._save()

        # 5. WAL 已完成使命，清除
        self._clear_wal()
        logger.info(f"批量写入 {added_count} 条向量，FAISS 索引总数 {self.index.ntotal}")

    # ---------- 搜索（自动 flush 保证最新数据可见） ----------
    # 异步方法 + 查询数据库返回 id + content
    # ---------- 搜索（优化：批量查询替换 N+1） ----------
    async def search(self, query_embedding: np.ndarray, top_k: int,
            filter_doc_ids: set = None) -> List[Dict]:
        self.flush()

        if self.index.ntotal == 0:
            return []

        query_vec = np.array([query_embedding]).astype('float32')
        search_k = min(top_k * 5, self.index.ntotal)#xianglang检索数量
        distances, indices = self.index.search(query_vec, search_k)

        # 收集有效 chunk_id 及对应分数
        chunk_score_map = {}  # chunk_id -> 最高分
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            faiss_id = int(idx)
            if faiss_id in self.deleted_ids:
                continue
            meta = self.id_to_meta.get(faiss_id)
            if not meta:
                continue
            if filter_doc_ids is not None and meta["doc_id"] not in filter_doc_ids:
                continue
            chunk_id = meta["chunk_id"]
            score = float(1 / (1 + dist))
            # 保留最高分（同一 chunk 可能被多次命中）
            if chunk_id not in chunk_score_map or score > chunk_score_map[chunk_id]:
                chunk_score_map[chunk_id] = score

        if not chunk_score_map:
            return []

        # 批量查询数据库
        async with AsyncSessionLocal() as db:
            stmt = select(Chunk.id, Chunk.content, Chunk.extra_metadata).where(
                Chunk.id.in_(list(chunk_score_map.keys()))
            )
            res = await db.execute(stmt)
            rows = res.all()

        # 组装结果，保留原始 top_k 并排序
        results = []
        for row in rows:
            chunk_id = str(row[0])
            score = chunk_score_map.get(chunk_id, 0)
            results.append({
                "id": chunk_id,
                "content": row[1],
                "score": score,
                "extra_metadata": row[2] or {}
            })

        # 按分数降序排列，取 top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    # ---------- 删除（逻辑删除） ----------
    def delete_by_doc_id(self, doc_id: str):
        """逻辑删除整个文档的所有向量（通过反向索引 O(1) 查找）"""
        faiss_ids = self.doc_to_faiss.get(doc_id, set())
        if not faiss_ids:
            logger.warning(f"文档 {doc_id} 下无数据，跳过删除")
            return
        self.deleted_ids.update(faiss_ids)
        logger.info(f"逻辑删除文档 {doc_id} 的 {len(faiss_ids)} 条向量")

    # ---------- 索引重建（安全方式，由外部控制避免内存爆炸） ----------
    def reset(self):
        """
        清空整个向量库，准备重新构建。
        所有内存状态和磁盘文件将被重置。
        """
        base_index = faiss.IndexFlatL2(self.dimension)
        self.index = faiss.IndexIDMap(base_index)
        self.id_to_meta.clear()
        self.doc_to_faiss.clear()
        self.deleted_ids.clear()
        self.next_id = 0
        self.buffer_embeddings.clear()
        self.buffer_ids.clear()
        self.buffer_meta.clear()
        # 删除磁盘文件
        for ext in ['.faiss', '.meta', '.wal']:
            if os.path.exists(self.index_path + ext):
                os.remove(self.index_path + ext)
        logger.info("向量库已清空，可重新导入数据")

    # ---------- 持久化 ----------
    def _save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, f"{self.index_path}.faiss")
        with open(f"{self.index_path}.meta", 'wb') as f:
            pickle.dump({
                "id_to_meta": self.id_to_meta,
                "doc_to_faiss": self.doc_to_faiss,
                "next_id": self.next_id,
                "deleted_ids": self.deleted_ids
            }, f)

    def _load(self):
        faiss_file = f"{self.index_path}.faiss"
        meta_file = f"{self.index_path}.meta"
        if os.path.exists(faiss_file) and os.path.exists(meta_file):
            self.index = faiss.read_index(faiss_file)
            with open(meta_file, 'rb') as f:
                data = pickle.load(f)
                self.id_to_meta = data.get("id_to_meta", {})
                self.doc_to_faiss = data.get("doc_to_faiss", {})
                self.next_id = data.get("next_id", 0)
                self.deleted_ids = data.get("deleted_ids", set())
            logger.info(f"已加载 FAISS 索引，共 {self.index.ntotal} 条向量")
        # 从 WAL 恢复未写入的元数据
        self._recover_from_wal()

    # ---------- 预写日志 (WAL) ----------
    def _write_wal(self, meta_list):
        with open(self.wal_path, 'a', encoding='utf-8') as f:
            for meta in meta_list:
                f.write(json.dumps(meta) + '\n')

    def _clear_wal(self):
        if os.path.exists(self.wal_path):
            os.remove(self.wal_path)

    def _recover_from_wal(self):
        if not os.path.exists(self.wal_path):
            return
        recovered = 0
        with open(self.wal_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    meta = json.loads(line.strip())
                    faiss_id = meta['faiss_id']
                    if faiss_id not in self.id_to_meta:
                        self.id_to_meta[faiss_id] = {
                            "chunk_id": meta["chunk_id"],
                            "doc_id": meta["doc_id"]
                        }
                        # 维护反向索引
                        doc_id = meta["doc_id"]
                        if doc_id not in self.doc_to_faiss:
                            self.doc_to_faiss[doc_id] = set()
                        self.doc_to_faiss[doc_id].add(faiss_id)
                        self.next_id = max(self.next_id, faiss_id + 1)
                        recovered += 1
                except json.JSONDecodeError as e:
                    logger.warning(f"WAL恢复时遇到无效JSON行: {line.strip()}, 错误: {e}")
                except KeyError as e:
                    logger.warning(f"WAL恢复时缺少必要字段: {line.strip()}, 错误: {e}")
                except Exception as e:
                    logger.error(f"WAL恢复时遇到未知错误: {line.strip()}, 错误: {e}")
        if recovered > 0:
            self._save()
            self._clear_wal()
            logger.warning(f"从 WAL 恢复了 {recovered} 条元数据，索引已重建")
        else:
            logger.debug("WAL 文件无有效数据")

    def count(self) -> int:
        """返回当前已持久化的向量数量（FAISS 索引中的实际条目数）"""
        return self.index.ntotal + len(self.buffer_embeddings)