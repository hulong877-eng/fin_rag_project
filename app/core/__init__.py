from app.config import config

class BM25Index:
    def __init__(self, persist_path: str = None):
        self.persist_path = persist_path or config.BM25_INDEX_PATH
        # 从实际的bm25_index模块导入实现
        from app.core.bm25_index import BM25Index as ActualBM25Index
        self.actual_bm25 = ActualBM25Index(self.persist_path)
        
    def build(self, texts, chunk_ids):
        return self.actual_bm25.build(texts, chunk_ids)
        
    def search(self, query, top_k):
        return self.actual_bm25.search(query, top_k)
        
    def _persist(self):
        return self.actual_bm25._persist()
        
    def load(self):
        return self.actual_bm25.load()