from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Optional, Callable, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextSplitter:
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        length_function: Optional[Callable[[str], int]] = None,
        strip_whitespace: bool = True,
        validate_chunks: bool = True,
        enable_logging: bool = False
    ):
        default_separators = [
            "\n\n",
            "\n",
            "。", "！", "？", "；", "：",
            "，", "、",
            " ",
            ""
        ]
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or default_separators
        self.length_function = length_function or len
        self.strip_whitespace = strip_whitespace
        self.validate_chunks = validate_chunks
        self.enable_logging = enable_logging
        
        self._validate_params()
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=self.length_function,
            keep_separator=True,
        )
        
        if self.enable_logging:
            logger.info(f"初始化分割器: chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def _validate_params(self):
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size 必须大于0，当前值: {self.chunk_size}")
        
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap 不能为负数，当前值: {self.chunk_overlap}")
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) 不能大于或等于 "
                f"chunk_size ({self.chunk_size})"
            )
        
        if not self.separators:
            raise ValueError("separators 不能为空列表")
    
    def split_text(self, text: str) -> List[str]:
        if not text or not isinstance(text, str):
            if self.enable_logging:
                logger.warning("输入文本为空或类型错误")
            return []
        
        text = text.strip()
        if not text:
            return []
        
        original_length = self.length_function(text)
        
        if original_length <= self.chunk_size:
            if self.strip_whitespace:
                text = text.strip()
            return [text] if text else []
        
        try:
            chunks = self.splitter.split_text(text)
        except Exception as e:
            logger.error(f"分割文本时发生错误: {e}")
            chunks = self._fallback_split(text)
        
        if self.strip_whitespace:
            chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
        
        if self.validate_chunks:
            chunks = self._validate_and_fix(chunks)
        
        if self.enable_logging:
            logger.info(
                f"分割完成: {len(chunks)} 个块 | "
                f"原文本长度: {original_length} | "
                f"平均块大小: {sum(self.length_function(c) for c in chunks) / len(chunks):.1f}"
            )
        
        return chunks
    
    def _fallback_split(self, text: str) -> List[str]:
        chunks = []
        start = 0
        text_length = self.length_function(text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        
        return chunks
    
    def _validate_and_fix(self, chunks: List[str]) -> List[str]:
        if not chunks:
            return chunks
        
        validated = []
        max_allowed = self.chunk_size + self.chunk_overlap
        
        for i, chunk in enumerate(chunks):
            chunk_len = self.length_function(chunk)
            
            if chunk_len > max_allowed:
                if self.enable_logging:
                    logger.warning(
                        f"块 {i} 长度 ({chunk_len}) 超过限制 ({max_allowed})，"
                        f"将进行二次分割"
                    )
                sub_chunks = self._fallback_split(chunk)
                validated.extend(sub_chunks)
            else:
                validated.append(chunk)
        
        return validated
    
    def split_with_metadata(self, text: str) -> List[Dict[str, Any]]:
        chunks = self.split_text(text)
        result = []
        char_position = 0
        
        for i, chunk in enumerate(chunks):
            start_pos = text.find(chunk, char_position)
            if start_pos == -1:
                start_pos = char_position
            
            end_pos = start_pos + self.length_function(chunk)
            char_position = end_pos - self.chunk_overlap if i < len(chunks) - 1 else end_pos
            
            result.append({
                "index": i,
                "text": chunk,
                "length": self.length_function(chunk),
                "start_pos": start_pos,
                "end_pos": end_pos,
                "is_last": i == len(chunks) - 1
            })
        
        return result
    
    def get_stats(self, text: str) -> Dict[str, Any]:
        if not text:
            return {"error": "文本为空"}
        
        chunks = self.split_text(text)
        
        lengths = [self.length_function(chunk) for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "total_characters": self.length_function(text),
            "avg_chunk_size": sum(lengths) / len(lengths) if lengths else 0,
            "min_chunk_size": min(lengths) if lengths else 0,
            "max_chunk_size": max(lengths) if lengths else 0,
            "chunk_size_std": self._std_deviation(lengths),
            "original_chars": len(text),
            "effective_chars": sum(lengths),
        }
    
    @staticmethod
    def _std_deviation(values: List[float]) -> float:
        if len(values) <= 1:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def batch_split(self, texts: List[str]) -> List[List[str]]:
        return [self.split_text(text) for text in texts]


if __name__ == "__main__":
    splitter = TextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        enable_logging=True
    )
    
    test_text = """
    这是第一段内容。这里包含一些详细的描述信息。
    
    这是第二段内容。这里还有更多内容需要处理。
    这句话会在合适的位置被分割。
    """
    
    chunks = splitter.split_text(test_text)
    print(f"分割成 {len(chunks)} 块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i}: {chunk[:50]}...")
    
    chunks_with_meta = splitter.split_with_metadata(test_text)
    print(f"\n第一个块的信息: {chunks_with_meta[0]}")
    
    stats = splitter.get_stats(test_text)
    print(f"\n统计信息: {stats}")
    
    batch_texts = ["文本1", "文本2"]
    batch_results = splitter.batch_split(batch_texts)