from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List

class TextSplitter:
    """文本分割器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            length_function=len,
        )
    
    def split_text(self, text: str) -> List[str]:
        """分割文本"""
        if not text or not text.strip():
            return []
        return self.splitter.split_text(text)