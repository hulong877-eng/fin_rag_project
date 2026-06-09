import os
import pickle
import jieba
from rank_bm25 import BM25Okapi
from typing import List, Dict  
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


    def add(self, texts: List[str], chunk_ids: List[str]):
        """添加文档到 BM25 索引（BM25Okapi 不支持真增量，需全量重建）"""
        if not texts:
            return

        if self.bm25 is None:
            self.build(texts, chunk_ids)
            return

        self.corpus.extend(texts)
        self.chunk_ids.extend(chunk_ids)
        if len(self.corpus) > 10000:
            logger.warning(f"BM25 全量重建中，当前共 {len(self.corpus)} 条，可能耗时较长...")
        all_tokenized = [list(jieba.cut(text)) for text in self.corpus]
        self.bm25 = BM25Okapi(all_tokenized)
        self._persist()
        logger.info(f"BM25 索引已重建（新增 {len(texts)} 条），当前共 {len(self.corpus)} 条")


    def search(self, query: str, top_k: int) -> List[Dict]:
        """
        检索最相关的 top_k 个子块
        返回: [{"id": chunk_id, "content": 文本, "score": bm25_score}, ...] 按分数降序
        """
        if not self.bm25 or not self.corpus:
            return []
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        # 获取 top_k 索引
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "id": self.chunk_ids[idx],
                "content": self.corpus[idx],  # 直接从corpus取文本，不用查库
                "score": float(scores[idx])
            })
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
            logger.warning(f"BM25 持久化文件不存在: {self.persist_path}")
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
            logger.warning(f"BM25 索引文件存在但加载失败（pickle 版本不兼容或文件损坏）: {e}")
            return False