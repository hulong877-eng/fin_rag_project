from typing import List, Dict
import asyncio
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from app.config import config
from app.utils.logger import logger
import os

class RerankerService:
    """
    生产级重排序（BGE中文专用）
    ✅ 纯内存运算 | ✅ 无数据库交互 | ✅ 单例加载 | ✅ 异步非阻塞
    作用：给混合检索结果精排，过滤无效内容，提升问答精度
    """
    _instance = None
    _model = None
    _tokenizer = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True

    def _ensure_loaded(self) -> bool:
        """首次调用时加载模型（延迟加载，避免 import 阶段触发）。返回 True 表示模型可用。"""
        if not getattr(config, "ENABLE_RERANKER", False):
            return False
        if self._model is not None:
            return True
        try:
            self._load_model()
            return True
        except Exception:
            return False

    def _load_model(self):
        """懒加载模型（全局只加载1次）"""
        local_path = os.path.abspath(config.RERANKER_MODEL_PATH)
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"重排序模型未找到: {local_path}")
        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # 加载分词器+模型
            self._tokenizer = AutoTokenizer.from_pretrained(local_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(local_path)
            self._model = self._model.to(self._device).eval()

            logger.info(f"✅ 重排序模型加载完成 | 设备：{self._device}")
        except Exception as e:
            logger.error(f"❌ 重排序模型加载失败：{str(e)}")
            raise

    async def rerank(self, query: str, chunks: List[Dict], top_n: int) -> List[Dict]:
        """
        异步重排序
        :param query: 用户问题
        :param chunks: 混合检索后的结果列表
        :param top_n: 最终返回数量
        :return: 排序后的高质量块
        """
        # 无内容 → 直接返回
        if len(chunks) == 0:
            return chunks

        if not self._ensure_loaded():
            return chunks

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._sync_rerank, query, chunks, top_n
        )

    def _sync_rerank(self, query: str, chunks: List[Dict], top_n: int) -> List[Dict]:
        """同步推理（GPU/CPU运算）"""
        # 构造问题-文本对
        pairs = [[query, chunk["content"]] for chunk in chunks]

        with torch.no_grad():
            inputs = self._tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self._device)
            # 计算相关性分数
            scores = self._model(**inputs).logits.squeeze().cpu().numpy()
            if scores.ndim == 0:
                scores = scores.reshape(1)

        # 绑定分数 → 排序 → 取TopN
        for idx, chunk in enumerate(chunks):
            chunk["rerank_score"] = float(scores[idx])
        
        chunks_sorted = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
        return chunks_sorted[:top_n]