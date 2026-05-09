import re
from typing import Optional


class ReferenceExtractor:
    """从用户提问中提取法规条文引用，转换为 logical_id"""

    # 匹配模式：第X条、第X条第Y款、第X条（二）、X条等
    PATTERN = re.compile(
        r'第\s*(?P<art>[一二三四五六七八九十\d]+)\s*条'
        r'(?:[之第]?\s*(?P<sec>[一二三四五六七八九十\d]+)\s*[条款项])?'
        r'|(?P<art2>[一二三四五六七八九十\d]+)\s*[条款项]'
    )

    @classmethod
    def extract(cls, query: str) -> Optional[str]:
        m = cls.PATTERN.search(query)
        if not m:
            return None
        art = m.group('art') or m.group('art2')
        sec = m.group('sec')
        art_id = f"a{cls._to_arabic(art)}"
        if sec:
            sec_id = cls._to_arabic(sec)
            return f"{art_id}_{sec_id}"   # 如 a9_2
        return art_id

    @staticmethod
    def _to_arabic(cn: str) -> int:
        """中文数字（一～九十九）转阿拉伯数字"""
        if cn.isdigit():
            return int(cn)
        cn_map = {
            '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10
        }
        if cn in cn_map and cn != '十':
            return cn_map[cn]
        if cn.startswith('十'):
            suffix = cn[1:]
            return 10 + (cn_map.get(suffix, 0) if suffix else 0)
        if '十' in cn:
            parts = cn.split('十', 1)
            left = cn_map.get(parts[0], 0)
            right = cn_map.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
            return left * 10 + right
        return 0