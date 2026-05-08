import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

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
    children: List['Block'] = None

class SmartRegulatorySplitter:
    """针对监管文书的智能层次化分割器"""
    
    # 正则模式（按优先级从高到低）
    PATTERNS = [
        # 章
        (BlockLevel.CHAPTER, r'第[一二三四五六七八九十百零\d]+章'),
        # 节
        (BlockLevel.SECTION, r'第[一二三四五六七八九十百零\d]+节'),
        # 条
        (BlockLevel.ARTICLE, r'第[一二三四五六七八九十百零\d]+条'),
        # 中文数字加顿号（一、）
        (BlockLevel.CLAUSE_1, r'[一二三四五六七八九十百零]+、'),
        # 括号中文数字（（一））
        (BlockLevel.CLAUSE_2, r'[（(][一二三四五六七八九十百零]+[）)]'),
        # 阿拉伯数字加点或顿号（1. 1、）
        (BlockLevel.CLAUSE_3, r'\d+[、.]'),
        # 括号阿拉伯数字（(1)）
        (BlockLevel.CLAUSE_4, r'[（(]\d+[）)]'),
        # 带圈数字（①）
        (BlockLevel.CLAUSE_4, r'[①-⑩]'),
    ]
    
    # 定义关键词（用于识别独立的重要定义）
    DEFINITION_KEYWORDS = ['包括', '是指', '定义为', '含义如下', '指以下']
    
    def __init__(
        self,
        enable_parent_merge: bool = False,
        max_parent_chars: int = 2000,
        enable_sub_split: bool = True,
        definition_min_len: int = 50
    ):
        self.enable_parent_merge = enable_parent_merge
        self.max_parent_chars = max_parent_chars
        self.enable_sub_split = enable_sub_split
        self.definition_min_len = definition_min_len
    
    def _split_by_patterns(self, text: str) -> List[Tuple[BlockLevel, str, int, int]]:
        """
        扫描文本，返回所有匹配到的序号块。
        每个元素: (level, matched_text, start_pos, end_pos)
        """
        matches = []
        for level, pattern in self.PATTERNS:
            for m in re.finditer(pattern, text):
                matches.append((level, m.group(), m.start(), m.end()))
        # 按起始位置排序
        matches.sort(key=lambda x: x[2])
        # 去重：如果同一位置有多个匹配（如 "一、" 也被 "一、" 匹配），保留最长的
        unique = []
        for i, m in enumerate(matches):
            if i > 0 and m[2] == matches[i-1][2]:
                continue
            unique.append(m)
        return unique
    
    def _split_parent_blocks(self, text: str) -> List[Block]:
        """切分父块（基于章节/条款）"""
        matches = self._split_by_patterns(text)
        if not matches:
            # 无结构：整个文本作为一个块
            return [Block(text=text.strip(), level=BlockLevel.SENTENCE)]
        
        blocks = []
        prev_end = 0
        # 第一个编号之前的内容（可能是标题或前言）
        if matches[0][2] > 0:
            prefix = text[:matches[0][2]].strip()
            if prefix:
                blocks.append(Block(text=prefix, level=BlockLevel.SENTENCE))
        
        for i, (level, num_text, start, end) in enumerate(matches):
            # 当前块的起始位置是 start
            next_start = matches[i+1][2] if i+1 < len(matches) else len(text)
            block_text = text[start:next_start].strip()
            if block_text:
                blocks.append(Block(
                    text=block_text,
                    level=level,
                    number=self._extract_number(num_text),
                    raw_number=num_text,
                    start_char=start,
                    end_char=next_start
                ))
        return blocks
    
    def _extract_number(self, num_text: str) -> str:
        """从序号文本中提取数字部分，如 '一、' -> '一'，'(1)' -> '1'"""
        # 去除标点符号和括号
        cleaned = re.sub(r'[、.]|[（(]|[）)]|章|条|节', '', num_text).strip()
        # 如果是带圈数字，转换为普通数字
        if '①' <= cleaned <= '⑩':
            return str(ord(cleaned) - ord('①') + 1)
        return cleaned
    
    def _split_sub_blocks(self, parent_block: Block) -> List[Block]:
        """对父块内部按三级要点切分子块，若失败则按句子切分"""
        text = parent_block.text
        # 先尝试按更低一级的序号切分
        sub_patterns = [
            (BlockLevel.CLAUSE_1, r'[一二三四五六七八九十百零]+、'),
            (BlockLevel.CLAUSE_2, r'[（(][一二三四五六七八九十百零]+[）)]'),
            (BlockLevel.CLAUSE_3, r'\d+[、.]'),
            (BlockLevel.CLAUSE_4, r'[（(]\d+[）)]'),
        ]
        matches = []
        for level, pattern in sub_patterns:
            for m in re.finditer(pattern, text):
                matches.append((level, m.group(), m.start(), m.end()))
        matches.sort(key=lambda x: x[2])
        
        if matches:
            sub_blocks = []
            prev_end = 0
            for i, (level, num_text, start, end) in enumerate(matches):
                if start > prev_end:
                    prefix = text[prev_end:start].strip()
                    if prefix:
                        # 检查是否为重要定义
                        if self._is_definition(prefix):
                            sub_blocks.append(Block(text=prefix, level=BlockLevel.DEFINITION))
                        else:
                            sub_blocks.append(Block(text=prefix, level=BlockLevel.SENTENCE))
                next_start = matches[i+1][2] if i+1 < len(matches) else len(text)
                block_text = text[start:next_start].strip()
                if block_text:
                    sub_blocks.append(Block(
                        text=block_text,
                        level=level,
                        number=self._extract_number(num_text),
                        raw_number=num_text,
                        start_char=start,
                        end_char=next_start
                    ))
                prev_end = next_start
            if prev_end < len(text):
                tail = text[prev_end:].strip()
                if tail:
                    sub_blocks.append(Block(text=tail, level=BlockLevel.SENTENCE))
            return sub_blocks
        else:
            # 没有序号，按句子切分
            return self._split_by_sentences(parent_block)
    
    def _split_by_sentences(self, block: Block) -> List[Block]:
        """按句子切分文本"""
        sentences = re.split(r'(?<=[。！？])\s*', block.text)
        sentence_blocks = []
        for sent in sentences:
            if sent.strip():
                sentence_blocks.append(Block(text=sent.strip(), level=BlockLevel.SENTENCE))
        return sentence_blocks
    
    def _is_definition(self, text: str) -> bool:
        """判断是否为一个重要的定义块（无编号但包含定义关键词的长句）"""
        if len(text) < self.definition_min_len:
            return False
        return any(kw in text for kw in self.DEFINITION_KEYWORDS)
    
    def _merge_small_parents(self, blocks: List[Block]) -> List[Block]:
        """合并过小的父块（已默认关闭）"""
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
                current.level = BlockLevel.SENTENCE  # 合并后降级为普通块
                current.number = None
            else:
                merged.append(current)
                current = blk
        if current:
            merged.append(current)
        return merged
    
    def split(self, text: str) -> Dict[str, List[Block]]:
        """
        主分割方法，返回:
        {
            "parents": [Block, ...],
            "children": [Block, ...]   # 每个子块关联到其父块
        }
        """
        if not text:
            return {"parents": [], "children": []}
        
        # 1. 切分父块
        parents = self._split_parent_blocks(text)
        parents = self._merge_small_parents(parents)
        
        # 2. 切分子块
        all_children = []
        for p in parents:
            if self.enable_sub_split and p.level != BlockLevel.SENTENCE:
                children = self._split_sub_blocks(p)
            else:
                children = self._split_by_sentences(p)
            p.children = children
            all_children.extend(children)
        
        return {"parents": parents, "children": all_children}