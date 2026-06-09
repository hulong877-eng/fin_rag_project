import asyncio
import uuid
import time
import os
import re
from typing import List, Dict, Optional, Set
from alibabacloud_docmind_api20220711.client import Client as DocMindClient
from alibabacloud_docmind_api20220711 import models as docmind_models
from alibabacloud_tea_openapi import models as open_api_models
from alibabacloud_tea_util import models as util_models
from app.config import config
from app.utils.logger import logger
from app.services.document_splitter import AliyunDocumentSplitter


class DocMindProcessor:
    """使用阿里云文档智能（大模型版）+ 百炼专用切片 API"""

    def __init__(self):
        self.access_key_id = config.ALIYUN_ACCESS_KEY_ID
        self.access_key_secret = config.ALIYUN_ACCESS_KEY_SECRET
        self.endpoint = "docmind-api.cn-hangzhou.aliyuncs.com"
        self.llm_enhancement = getattr(config, "DOCMIND_LLM_ENHANCEMENT", False)
        self.enhancement_mode = getattr(config, "DOCMIND_ENHANCEMENT_MODE", "")
        self._client = None

    def _get_client(self):
        if self._client is None:
            cfg = open_api_models.Config(
                access_key_id=self.access_key_id,
                access_key_secret=self.access_key_secret,
                endpoint=self.endpoint,
            )
            self._client = DocMindClient(cfg)
        return self._client
       

    async def process(self, file_path: str) -> List[Dict]:
        """解析文档，返回标准 chunk 列表（已适配数据库模型）"""
        loop = asyncio.get_running_loop()

        # 1. 提交任务
        task_id = await loop.run_in_executor(None, self._submit_task, file_path)
        if not task_id:
            raise Exception("提交文档智能任务失败")

        # 2. 等待任务完成
        if not await loop.run_in_executor(None, self._wait_for_completion, task_id):
            raise Exception("文档智能任务未成功完成")

        # 3. 获取完整结果（包含 layouts, logics.docTree 等）
        full_data = await loop.run_in_executor(None, self._fetch_full_result, task_id)
        if not full_data:
            raise Exception("获取文档智能结果失败")

        # 4. 调用百炼专用切片 API
        splitter = AliyunDocumentSplitter()
        slice_result = splitter.split_idp_document(full_data)
        if not slice_result or "chunkService" not in slice_result:
            raise Exception("文档切片API返回无效")

        # 5. 转换为 Chunk 字典（使用 docTree 构建路径缓存）
        chunks = self._convert_slice_result_to_chunks(slice_result, full_data)
        logger.info(f"文档智能处理完成：{file_path}，生成块数={len(chunks)}")
        return chunks

    # ---------- 提交与等待（保持不变） ----------
    def _submit_task(self, file_path: str) -> Optional[str]:
        try:
            client = self._get_client()
            with open(file_path, "rb") as f:
                request = docmind_models.SubmitDocParserJobAdvanceRequest(
                    file_url_object=f,
                    file_name=os.path.basename(file_path),
                    llm_enhancement=self.llm_enhancement,
                    enhancement_mode=self.enhancement_mode if self.llm_enhancement else None,
                )
                runtime = util_models.RuntimeOptions()
                response = client.submit_doc_parser_job_advance(request, runtime)
                if response.body and response.body.data:
                    return response.body.data.id
                else:
                    logger.error("提交任务返回空ID")
                    return None
        except Exception as e:
            logger.error(f"提交任务异常: {e}")
            return None

    def _wait_for_completion(self, task_id: str, poll_interval: int = 5) -> bool:
        client = self._get_client()
        while True:
            try:
                request = docmind_models.QueryDocParserStatusRequest(id=task_id)
                response = client.query_doc_parser_status(request)
                if response.body and response.body.data:
                    status = response.body.data.status
                    if status == "success":
                        return True
                    elif status == "fail":
                        logger.error(f"任务失败: {response.body.message}")
                        return False
                    else:
                        time.sleep(poll_interval)
                else:
                    time.sleep(poll_interval)
            except Exception as e:
                logger.error(f"查询状态异常: {e}")
                time.sleep(poll_interval)

    def _fetch_full_result(self, task_id: str, step_size: int = 100) -> Optional[Dict]:
        client = self._get_client()
        all_layouts = []
        layout_num = 0
        full_data = None

        while True:
            request = docmind_models.GetDocParserResultRequest(
                id=task_id,
                layout_step_size=step_size,
                layout_num=layout_num,
            )
            try:
                response = client.get_doc_parser_result(request)
                if response.body and response.body.data:
                    if response.body.code and response.body.code != "0":
                        logger.error(f"获取解析结果失败: code={response.body.code}, message={response.body.message}")
                        break
                    data = response.body.data
                    if layout_num == 0:
                        # 第一次请求拿到完整结构（包含 logics 等）
                        full_data = self._to_dict(data)
                    # 提取 layouts（可能分页）
                    if isinstance(data, dict):
                        layouts = data.get('layouts', [])
                    if not layouts:
                        break
                    all_layouts.extend(layouts)
                    layout_num += len(layouts)
                    if len(layouts) < step_size:
                        break
                else:
                    break
            except Exception as e:
                logger.error(f"获取结果异常: {e}")
                break

        if full_data is None:
            return None
        full_data['layouts'] = all_layouts
        return full_data

    def _to_dict(self, obj):
        """将 API 返回的对象转为 dict（兼容 SDK 对象）"""
        if hasattr(obj, 'to_map'):
            return obj.to_map()
        if isinstance(obj, dict):
            return obj
        logger.warning(f"_to_dict 收到非预期类型: {type(obj)}")
        return {}

    # ---------- 核心：构建 uniqueId -> 标题路径 的缓存（基于 docTree） ----------
    def _build_path_cache_from_doctree(self, full_data: Dict) -> Dict[str, List[str]]:
        """
        使用 logics.docTree 构建每个 uniqueId 对应的标题路径列表。
        返回: { uniqueId: ["章标题", "节标题", "条标题"] }
        """
        logics = full_data.get('logics')
        if not logics:
            logger.warning("full_data 中缺少 logics 字段，无法使用 docTree 构建标题路径")
            return {}
        doc_tree = logics.get('docTree')
        if not doc_tree:
            logger.warning("logics 中缺少 docTree 字段")
            return {}

        # 构建一个快速查找 layout 文本的映射（用于从 layoutId 获取标题文本）
        layouts = full_data.get('layouts', [])
        layout_text_map = {}
        for lay in layouts:
            uid = lay.get('uniqueId')
            if uid:
                text = lay.get('text') or lay.get('markdownContent') or ''
                layout_text_map[uid] = text

        path_cache = {}
        # 深度优先遍历 docTree（限制递归深度防止栈溢出）
        def traverse(node: dict, current_path: List[str], depth: int = 0):
            if depth > 20:
                return
            node_id = node.get('id')          # 这是节点 id，可能对应 layoutId
            node_type = node.get('type')
            layout_id = node.get('layoutId')   # 对应 layout 的 uniqueId

            # 确定标题文本：优先用 node 自带的标题，否则从 layout 中取
            node_title = node.get('title')     # docTree 节点可能自带标题
            title_text = node_title if node_title else layout_text_map.get(layout_id, '')

            # 如果当前节点是标题（type 可能为 'Title'）且标题非空，则加入路径
            new_path = current_path.copy()
            if title_text and node_type in ('Title', 'title', 'heading', '段落标题'):
                new_path.append(title_text)

            # 将路径记录到所有关联的 layoutId（如果存在）
            if layout_id:
                path_cache[layout_id] = new_path

            # 递归处理子节点
            for child in node.get('children', []):
                traverse(child, new_path, depth + 1)

        traverse(doc_tree, [])
        return path_cache

    # ---------- 备选方案：基于 layouts 的 level 构建缓存（当 docTree 缺失时） ----------
    def _build_path_cache_from_layouts(self, full_data: Dict) -> Dict[str, List[str]]:
        """
        当 docTree 不可用时，通过遍历 layouts 的 level 构建路径缓存（降级方案）。
        """
        layouts = full_data.get('layouts', [])
        if not layouts:
            return {}
        # 按 index 排序保证顺序
        sorted_layouts = sorted(
            [l for l in layouts if l.get('index') is not None],
            key=lambda x: x.get('index', 0)
        )
        path_cache = {}
        current_path = []          # 当前标题栈内容
        current_level_stack = []   # 当前标题栈对应的 level

        for lay in sorted_layouts:
            uid = lay.get('uniqueId')
            if not uid:
                continue
            typ = lay.get('type')
            level = lay.get('level', 0)
            text = lay.get('text') or lay.get('markdownContent') or ''

            if typ == 'title' and text:
                # 维护标题栈：弹出所有 level >= 当前 level 的标题
                while current_level_stack and current_level_stack[-1] >= level:
                    current_level_stack.pop()
                    if current_path:
                        current_path.pop()
                # 推入当前标题
                current_path.append(text)
                current_level_stack.append(level)

            # 当前 layout 的路径就是 current_path 的副本
            path_cache[uid] = current_path.copy()

        return path_cache

    # ---------- 将切片结果转换为 Chunk 字典 ----------
    def _convert_slice_result_to_chunks(self, slice_result: Dict, full_data: Dict) -> List[Dict]:
        """
        使用 docTree 构建的路径缓存为每个切片填充章节/条款信息。
        如果 docTree 不可用，自动降级到基于 layouts 的方案。
        """
        # 优先尝试 docTree 方案
        path_cache = self._build_path_cache_from_doctree(full_data)
        if not path_cache:
            logger.warning("docTree 路径构建失败，降级使用 layouts 方案")
            path_cache = self._build_path_cache_from_layouts(full_data)

        chunks_out = []
        chunk_index = 0
        slice_list = slice_result.get('chunkService', {}).get('chunkResult', [])
        for slice_item in slice_list:
            content = slice_item.get('content', '')
            nid = slice_item.get('nid', '')
            unique_ids = nid.split('|') if nid else []

            # 收集该切片涉及的所有标题路径（去重且保持文档顺序）
            seen_texts = set()
            ordered_headings = []
            for uid in unique_ids:
                path = path_cache.get(uid, [])
                for heading in path:
                    if heading not in seen_texts:
                        seen_texts.add(heading)
                        ordered_headings.append(heading)

            # 从路径中提取章、节、条（兼容多种法规文档格式）
            chapter = None
            section = None
            clause = None
            for h in ordered_headings:
                if not chapter and ('章' in h and re.match(r'^(第.*章|总则|分则|附则)', h)):
                    chapter = h
                if not section and ('节' in h and re.match(r'^第.*节', h)):
                    section = h
                if not clause and ('条' in h and re.match(r'^第.*条', h)):
                    clause = h

            # 如果没有匹配到任何章/节/条，尝试用第一个和最后一个作为降级
            if not chapter and ordered_headings:
                chapter = ordered_headings[0]
            if not clause and ordered_headings:
                clause = ordered_headings[-1]

            chunk_out = {
                "id": str(uuid.uuid4()),
                "chunk_index": chunk_index,
                "content": content,
                "level": "body",
                "api_type": "text",
                "api_subtype": "api_sliced",
                "api_level": 0,
                "chapter_title": chapter,
                "section_title": section,
                "clause_title": clause,
                "api_unique_ids": unique_ids,
                "confidence": 1.0,
                "api_index_start": 0,
                "extra_metadata": {
                    "headings": ordered_headings,
                    "source_tool": "aliyun_docmind_and_split",
                    "nid": nid,
                },
            }
            chunks_out.append(chunk_out)
            chunk_index += 1

        return chunks_out