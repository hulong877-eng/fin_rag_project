from app.config import Config

class BM25Index:
    def __init__(self, persist_path: str = Config.BM25_INDEX_PATH):
        self.persist_path = persist_path
        ...