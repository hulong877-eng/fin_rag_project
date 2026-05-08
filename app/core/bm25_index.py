import os
import pickle
import jieba
from rank_bm25 import BM25Okapi
from typing import List, Tuple
from app.utils.logger import logger

class BM25Index:
    def __init__(self, persist_path: str = "./data/bm25_index.pkl"):
        """
        初始化 BM25 索引
        :param persist_path: 持久化文件路径，默认为项目根目录下的 data/bm25_index.pkl
        """
        self.persist_path = persist_path
        self.bm25 = None
        self.corpus = []          # 原始子块文本列表
        self.chunk_ids = []       # 对应的 chunk.uuid 列表

    def build(self, texts: List[str], chunk_ids: List[str]):
        """从文本列表构建 BM25 索引"""
        if not texts:
            self.bm25 = None
            self.corpus = []
            self.chunk_ids = []
            return
        tokenized_corpus = [list(jieba.cut(text)) for text in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.corpus = texts
        self.chunk_ids = chunk_ids
        self._persist()
        logger.info(f"BM25 索引构建完成，共 {len(texts)} 个子块")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        检索最相关的 top_k 个子块
        返回: [(chunk_id, bm25_score), ...] 按分数降序
        """
        if not self.bm25 or not self.corpus:
            return []
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        # 获取 top_k 索引
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append((self.chunk_ids[idx], float(scores[idx])))
        return results

    def _persist(self):
        """持久化 BM25 对象和元数据到磁盘"""
        # 确保存储目录存在
        dir_name = os.path.dirname(self.persist_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(self.persist_path, 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'corpus': self.corpus,
                'chunk_ids': self.chunk_ids
            }, f)
        logger.debug(f"BM25 索引已持久化至 {self.persist_path}")

    def load(self) -> bool:
        """从磁盘加载持久化的 BM25 索引，成功返回 True，失败返回 False"""
        if not os.path.exists(self.persist_path):
            return False
        try:
            with open(self.persist_path, 'rb') as f:
                data = pickle.load(f)
                self.bm25 = data['bm25']
                self.corpus = data['corpus']
                self.chunk_ids = data['chunk_ids']
            logger.info(f"BM25 索引加载成功，共 {len(self.corpus)} 个子块")
            return True
        except Exception as e:
            logger.error(f"BM25 索引文件加载失败 (可能已损坏): {e}，将触发重建。")
            return False