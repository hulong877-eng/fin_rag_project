import json
import requests
from typing import Dict, Optional, List
from app.utils.logger import logger
from app.config import config

class AliyunDocumentSplitter:
    """阿里云百炼专用文档切片服务（支持 idp 格式）"""

    def __init__(self):
        self.api_key = config.DASHSCOPE_API_KEY   # 复用 DashScope API Key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/indices/component/configed_transformations/spliter"

    def split_idp_document(self, idp_json: dict, chunk_size: int = None, overlap_size: int = None) -> Optional[Dict]:
        """
        专用切片：输入为文档智能 API 返回的完整 JSON（dict）
        :param idp_json: 文档智能返回的 data 字段（包含 layouts, markdown 等）
        :param chunk_size: 切片字符长度（默认从 config 读取）
        :param overlap_size: 重叠字符数（默认从 config 读取）
        :return: 切片 API 返回的完整响应
        """
        if chunk_size is None:
            chunk_size = config.CHUNK_SIZE
        if overlap_size is None:
            overlap_size = config.OVERLAP_SIZE

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "text": json.dumps(idp_json, ensure_ascii=False),
            "input_type": "idp",
            "chunk_size": chunk_size,
            "overlap_size": overlap_size
        }
        try:
            resp = requests.post(self.base_url, data=json.dumps(payload), headers=headers, timeout=120)
            if resp.status_code == 200:
                return resp.json()
            else:
                logger.error(f"专用切片API调用失败: {resp.status_code} {resp.text}")
                return None
        except Exception as e:
            logger.error(f"专用切片API异常: {e}")
            return None

    # 可选：保留旧版 split_text 方法以兼容其他调用（若未使用可删除）
    def split_text(self, text: str, max_chunk_size: int = 300, need_sentence: bool = False) -> Optional[Dict]:
        """通用文本切片（不推荐用于溯源场景）"""
        # 实现略（若无需使用可注释或删除）
        logger.warning("调用了不推荐的通用切片方法，建议使用 split_idp_document")
        return None