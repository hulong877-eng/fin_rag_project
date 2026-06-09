# tests/test_docling_processor.py
# 运行命令：pytest tests/test_docling_processor.py -v -s

import os
import pytest
import asyncio
from app.services.docmind_processor import DoclingProcessor

# 标记所有测试为异步
pytestmark = pytest.mark.asyncio


class TestDoclingProcessor:
    """测试 Docling 文档解析与分块效果"""

    @pytest.fixture(scope="class")
    def processor(self):
        """初始化 DoclingProcessor 实例（整个测试类复用，节省模型加载时间）"""
        return DoclingProcessor()

    @pytest.fixture
    def sample_file(self, tmp_path):
        """
        准备测试用文档文件（支持 PDF、DOCX 等）。
        请将真实测试文件放在 tests/fixtures/ 目录下，命名为 sample_regulation.pdf 或 .docx。
        """
        # 优先查找 PDF，其次 DOCX
        for ext in ('.pdf', '.docx'):
            test_file = os.path.join("tests", "fixtures", f"sample_regulation{ext}")
            if os.path.exists(test_file):
                return test_file
        # 若文件不存在，跳过所有测试
        pytest.skip("测试文件不存在，请放置 tests/fixtures/sample_regulation.pdf 或 .docx")

    async def test_process_returns_list_of_dicts(self, processor, sample_file):
        """测试正常解析：返回值为非空列表，且每个元素为字典"""
        chunks = await processor.process(sample_file)
        assert isinstance(chunks, list)
        assert len(chunks) > 0, "应至少生成一个块"
        for chunk in chunks:
            assert isinstance(chunk, dict)

    async def test_chunk_fields_completeness(self, processor, sample_file):
        """测试每个块包含所有必要字段，且类型正确"""
        chunks = await processor.process(sample_file)
        required_fields = {
            "id": str,              # 已显式转为字符串
            "chunk_index": int,
            "content": str,
            "faiss_index": int,
            "level": str,
            "extra_metadata": dict,
        }
        for chunk in chunks:
            for field, expected_type in required_fields.items():
                assert field in chunk, f"缺少字段 {field}"
                assert isinstance(chunk[field], expected_type), \
                    f"字段 {field} 类型错误：期望 {expected_type}，实际 {type(chunk[field])}"

    async def test_headings_in_extra_metadata(self, processor, sample_file):
        """测试 extra_metadata 中必须包含 'headings' 列表，用于溯源"""
        chunks = await processor.process(sample_file)
        headings_count = 0
        for chunk in chunks:
            meta = chunk["extra_metadata"]
            assert "headings" in meta, "extra_metadata 中缺少 headings 字段"
            headings = meta["headings"]
            assert isinstance(headings, list)
            if headings:
                headings_count += 1
        print(f"\n共有 {len(chunks)} 个块，其中 {headings_count} 个包含非空标题层级")
        # 至少应有一个块带有标题信息（取决于文档结构）
        # 如果文档确实无标题，可改为 assert True 或跳过

    async def test_chunk_content_not_empty(self, processor, sample_file):
        """测试所有块的 content 字段非空且长度 >= 10"""
        chunks = await processor.process(sample_file)
        for chunk in chunks:
            content = chunk["content"]
            assert content and len(content.strip()) >= 10, \
                f"块 {chunk['chunk_index']} 内容过短或为空"

    async def test_chunk_level_matches_headings(self, processor, sample_file):
        """测试 level 字段与 headings 的第一个元素一致"""
        chunks = await processor.process(sample_file)
        for chunk in chunks:
            headings = chunk["extra_metadata"]["headings"]
            expected_level = headings[0] if headings else "body"
            assert chunk["level"] == expected_level, \
                f"块 {chunk['chunk_index']} level 不匹配"

    async def test_process_nonexistent_file_raises(self, processor):
        """测试处理不存在的文件应抛出异常"""
        with pytest.raises(Exception):
            await processor.process("/nonexistent/path.pdf")

    async def test_table_content_presence(self, processor, sample_file):
        """
        如果文档包含表格，验证分块内容中是否保留了表格文本。
        该测试依赖于实际的文档内容，这里仅做示例性检查。
        """
        chunks = await processor.process(sample_file)
        # 统计包含表格特征的内容（例如包含“|”或“表”字）
        table_chunks = [c for c in chunks if "表" in c["content"] or "|" in c["content"]]
        print(f"\n可能包含表格的块数量：{len(table_chunks)}")


# 独立运行（非必须）
if __name__ == "__main__":
    asyncio.run(pytest.main([__file__, "-v", "-s"]))

#pytest tests/test_docling_processor.py -v -s