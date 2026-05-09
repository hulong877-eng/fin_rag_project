import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


# ================== 枚举与数据类 ==================
class BlockLevel(Enum):
    CHAPTER = "chapter"
    SECTION = "section"
    ARTICLE = "article"
    CLAUSE_1 = "clause_1"      # 一、
    CLAUSE_2 = "clause_2"      # （一）
    CLAUSE_3 = "clause_3"      # 1.
    CLAUSE_4 = "clause_4"      # (1)
    SENTENCE = "sentence"
    DEFINITION = "definition"


@dataclass
class Block:
    text: str
    level: BlockLevel
    number: Optional[str] = None
    raw_number: Optional[str] = None
    start_char: int = 0
    end_char: int = 0
    children: List['Block'] = field(default_factory=list)
    logical_id: Optional[str] = None          # 逻辑坐标，如 "a9_2"
    references: List[str] = field(default_factory=list)  # 引用的其他条款ID


# ================== 核心分割器 ==================
class SmartRegulatorySplitter:
    """针对监管文书的智能层次化分割器（通用增强版）

    功能：
    - 自动剥离公文头尾（文号、主送、落款）
    - 父块仅按章/节/条切分，无则回退为“一、”层级
    - 智能子块切分：仅对存在子层级的 ARTICLE/SECTION 执行子切分，不产生孤岛引导块
    - 为每个块生成逻辑坐标（logical_id）
    - 自动提取条文引用（references）
    - 正文引言（前缀）存入 meta.intro，不污染父块列表
    - 回退正则增加行首锚点，避免误切正文内部列表
    """

    # 父块匹配：仅章、节、条
    PARENT_PATTERNS = [
        (BlockLevel.CHAPTER, r'第[一二三四五六七八九十百零\d]+章'),
        (BlockLevel.SECTION, r'第[一二三四五六七八九十百零\d]+节'),
        (BlockLevel.ARTICLE, r'第[一二三四五六七八九十百零\d]+条'),
    ]

    # 回退父块匹配（无章/节/条时使用，仅匹配行首的“X、”）
    FALLBACK_PARENT_PATTERN = (
        BlockLevel.CLAUSE_1,
        r'^[一二三四五六七八九十百零]+、',
        re.MULTILINE
    )

    # 子块匹配（仅用于明确存在子层级的 ARTICLE/SECTION 内部）
    SUB_PATTERNS = [
        (BlockLevel.CLAUSE_2, r'[（(][一二三四五六七八九十百零]+[）)]'),
        (BlockLevel.CLAUSE_3, r'\d+[、.]'),
        (BlockLevel.CLAUSE_4, r'[（(]\d+[）)]'),
        (BlockLevel.CLAUSE_4, r'[①-⑩]'),
    ]

    # 定义识别关键词
    DEFINITION_KEYWORDS = ['包括', '是指', '定义为', '含义如下', '指以下']

    # 条文引用提取正则
    REF_PATTERNS = [
        re.compile(r'第([一二三四五六七八九十百零\d]+)条'),
        re.compile(r'第([一二三四五六七八九十百零\d]+)章'),
        re.compile(r'第([一二三四五六七八九十百零\d]+)节'),
    ]

    def __init__(
        self,
        enable_parent_merge: bool = False,
        max_parent_chars: int = 2000,
        enable_sub_split: bool = True,
        definition_min_len: int = 50,
        enable_header_footer_strip: bool = True,
    ):
        self.enable_parent_merge = enable_parent_merge
        self.max_parent_chars = max_parent_chars
        self.enable_sub_split = enable_sub_split
        self.definition_min_len = definition_min_len
        self.enable_header_footer_strip = enable_header_footer_strip

    # ------------- 中文数字转阿拉伯数字 -------------
    @staticmethod
    def _cn_to_arabic(cn: str) -> int:
        """中文数字（一～九十九）转阿拉伯数字，支持数字原样返回"""
        CN_NUM_MAP = {
            '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
        }
        if cn.isdigit():
            return int(cn)
        if cn in CN_NUM_MAP and cn != '十':
            return CN_NUM_MAP[cn]
        # 处理“十N”
        if cn.startswith('十'):
            suffix = cn[1:]
            return 10 + (CN_NUM_MAP.get(suffix, 0) if suffix else 0)
        # 处理“N十M”
        if '十' in cn:
            parts = cn.split('十', 1)
            left = CN_NUM_MAP.get(parts[0], 0)
            right = CN_NUM_MAP.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
            return left * 10 + right
        return 0  # fallback

    # ------------- 公文头尾剥离 -------------
    def _extract_document_body(self, text: str) -> Tuple[str, str, str]:
        """剥离公文头尾，返回 (header, body, footer)

        正文开始：匹配“一、”或“第X条”或“（一）”
        正文结束：匹配尾部最后一个日期（XXXX年X月X日）
        """
        if not self.enable_header_footer_strip:
            return "", text, ""

        # 正文开始
        body_start_match = re.search(
            r'(?:^|\n)(?:一、|第[一二三四五六七八九十\d]+条|（一）)',
            text
        )
        if not body_start_match:
            return "", text, ""
        header = text[:body_start_match.start()].strip()
        body = text[body_start_match.start():].strip()

        # 正文尾部日期
        date_pattern = r'\d{4}年\s*\d{1,2}月\s*\d{1,2}日'
        date_match = None
        for m in re.finditer(date_pattern, body):
            date_match = m  # 取最后一个
        if date_match:
            footer_start = date_match.start()
            footer = body[footer_start:].strip()
            body = body[:footer_start].strip()
        else:
            footer = ""
        return header, body, footer

    # ------------- 编号提取 -------------
    @staticmethod
    def _extract_number(num_text: str) -> str:
        cleaned = re.sub(r'[、.]|[（(]|[）)]|章|条|节', '', num_text).strip()
        if '①' <= cleaned <= '⑩':
            return str(ord(cleaned) - ord('①') + 1)
        return cleaned

    # ------------- 引用提取 -------------
    def _extract_references(self, text: str) -> List[str]:
        refs = []
        for pattern in self.REF_PATTERNS:
            for m in pattern.finditer(text):
                num_cn = m.group(1)
                try:
                    arab = self._cn_to_arabic(num_cn)
                    refs.append(f"a{arab}")
                except Exception:
                    pass
        return list(set(refs))

    # ------------- 生成逻辑坐标 -------------
    def _make_logical_id(self, level: BlockLevel, number: str,
                         parent_id: Optional[str] = None) -> str:
        try:
            num_arab = self._cn_to_arabic(number)
        except Exception:
            num_arab = number  # 非数字保留原样

        prefix_map = {
            BlockLevel.CHAPTER: "ch",
            BlockLevel.SECTION: "sec",
            BlockLevel.ARTICLE: "a",
            BlockLevel.CLAUSE_1: "c1",
            BlockLevel.CLAUSE_2: "c2",
            BlockLevel.CLAUSE_3: "c3",
            BlockLevel.CLAUSE_4: "c4",
        }
        prefix = prefix_map.get(level, "")
        own_id = f"{prefix}{num_arab}" if prefix else str(num_arab)
        if parent_id:
            return f"{parent_id}_{own_id}"
        return own_id

    # ------------- 父块匹配逻辑 -------------
    def _get_parent_matches(self, text: str) -> Tuple[List[Tuple[BlockLevel, str, int, int]], str]:
        """返回 (匹配列表, 引言文本)

        引言文本 = 正文中第一个匹配项之前的所有内容。
        """
        matches = []
        for level, pattern in self.PARENT_PATTERNS:
            for m in re.finditer(pattern, text):
                matches.append((level, m.group(), m.start(), m.end()))
        if matches:
            matches.sort(key=lambda x: x[2])
            intro = text[:matches[0][2]].strip() if matches[0][2] > 0 else ""
            return matches, intro

        # 回退：行首的“X、”
        fallback = []
        pat_level, pat_str, flags = self.FALLBACK_PARENT_PATTERN
        for m in re.finditer(pat_str, text, flags=flags):
            fallback.append((pat_level, m.group(), m.start(), m.end()))
        fallback.sort(key=lambda x: x[2])
        intro = text[:fallback[0][2]].strip() if fallback and fallback[0][2] > 0 else ""
        return fallback, intro

    # ------------- 父块切分（不再产生 preamble 块） -------------
    def _split_parent_blocks(self, text: str) -> Tuple[List[Block], str]:
        """返回 (父块列表, intro_text)"""
        matches, intro = self._get_parent_matches(text)
        if not matches:
            # 完全无结构，整个正文作为一个 SENTENCE 块，intro为空
            return [Block(
                text=text.strip(),
                level=BlockLevel.SENTENCE,
                logical_id="doc"
            )], ""

        blocks = []
        for i, (level, num_text, start, end) in enumerate(matches):
            next_start = matches[i + 1][2] if i + 1 < len(matches) else len(text)
            block_text = text[start:next_start].strip()
            if not block_text:
                continue
            number = self._extract_number(num_text)
            logical_id = self._make_logical_id(level, number)
            refs = self._extract_references(block_text)
            blocks.append(Block(
                text=block_text,
                level=level,
                number=number,
                raw_number=num_text,
                start_char=start,
                end_char=next_start,
                logical_id=logical_id,
                references=refs,
            ))
        return blocks, intro

    # ------------- 子块切分（修复：不产生独立引导语块） -------------
    def _split_sub_blocks(self, parent_block: Block) -> List[Block]:
        """仅切分子层级条款，不提取引导语为独立块。

        若没有发现任何子模式，则返回仅包含父块全文的一个 SENTENCE 块，
        确保子块列表不空，且不与父块内容重复。
        """
        text = parent_block.text
        # 检查是否包含任何子模式
        has_sub = any(re.search(pat, text) for _, pat in self.SUB_PATTERNS)
        if not has_sub:
            return [Block(
                text=text,
                level=BlockLevel.SENTENCE,
                logical_id=f"{parent_block.logical_id}_full"
            )]

        matches = []
        for level, pattern in self.SUB_PATTERNS:
            for m in re.finditer(pattern, text):
                matches.append((level, m.group(), m.start(), m.end()))
        matches.sort(key=lambda x: x[2])

        sub_blocks = []
        prev_end = 0
        for i, (level, num_text, start, end) in enumerate(matches):
            # 不再提取 prefix（引导语），它已完整保留在父块中
            next_start = matches[i + 1][2] if i + 1 < len(matches) else len(text)
            block_text = text[start:next_start].strip()
            if block_text:
                number = self._extract_number(num_text)
                logical_id = self._make_logical_id(level, number, parent_block.logical_id)
                refs = self._extract_references(block_text)
                sub_blocks.append(Block(
                    text=block_text,
                    level=level,
                    number=number,
                    raw_number=num_text,
                    start_char=start,
                    end_char=next_start,
                    logical_id=logical_id,
                    references=refs,
                ))
            prev_end = next_start

        # 尾部残留：不再切为独立块，直接丢弃（已在父块中）
        return sub_blocks

    # ------------- 句子切分（回退） -------------
    @staticmethod
    def _split_by_sentences(block: Block) -> List[Block]:
        sentences = re.split(r'(?<=[。！？])\s*', block.text)
        res = []
        for sent in sentences:
            if sent.strip():
                res.append(Block(
                    text=sent.strip(),
                    level=BlockLevel.SENTENCE,
                    logical_id=None   # 关键：句子块不继承父块 logical_id
                ))
        return res if res else [Block(
            text=block.text,
            level=BlockLevel.SENTENCE,
            logical_id=None
        )]

    # ------------- 定义识别 -------------
    def _is_definition(self, text: str) -> bool:
        if len(text) < self.definition_min_len:
            return False
        return any(kw in text for kw in self.DEFINITION_KEYWORDS)

    # ------------- 父块合并（默认关闭） -------------
    def _merge_small_parents(self, blocks: List[Block]) -> List[Block]:
        if not self.enable_parent_merge:
            return blocks
        merged = []
        current = None
        for blk in blocks:
            if current is None:
                current = blk
            elif len(current.text) + len(blk.text) <= self.max_parent_chars:
                current.text += "\n" + blk.text
                current.end_char = blk.end_char
                current.level = BlockLevel.SENTENCE
                current.number = None
                current.logical_id = None
            else:
                merged.append(current)
                current = blk
        if current:
            merged.append(current)
        return merged

    # ================== 主入口 ==================
    def split(self, text: str) -> Dict[str, any]:
        """分割文档，返回结构化结果

        Returns:
            {
                "parents": [Block, ...],
                "children": [Block, ...],
                "meta": {
                    "header": str,
                    "intro": str,
                    "footer": str,
                    "has_structure": bool
                }
            }
        """
        if not text:
            return {"parents": [], "children": [], "meta": {}}

        # 1. 剥离头尾
        header, body, footer = self._extract_document_body(text)
        process_text = body if body else text

        # 2. 切分父块 + 正文引言
        parents, intro = self._split_parent_blocks(process_text)
        parents = self._merge_small_parents(parents)

        # 3. 切分子块（仅对存在子层级的 ARTICLE/SECTION 生效）
        all_children = []
        for p in parents:
            if self.enable_sub_split and p.level in (BlockLevel.ARTICLE, BlockLevel.SECTION):
                children = self._split_sub_blocks(p)
            else:
                children = self._split_by_sentences(p)
            p.children = children
            all_children.extend(children)

        meta = {
            "header": header,
            "intro": intro,
            "footer": footer,
            "has_structure": bool(body)
        }

        return {
            "parents": parents,
            "children": all_children,
            "meta": meta
        }