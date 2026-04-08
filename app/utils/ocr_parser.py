import os
from typing import Optional
from PIL import Image
import pytesseract


class OCRParser:
    """OCR 解析器 - 用于识别图片中的文字"""
    
    @staticmethod
    def parse_image(image_path: str, lang: str = "chi_sim+eng") -> Optional[str]:
        """
        解析图片中的文字
        
        Args:
            image_path: 图片文件路径
            lang: 语言包（chi_sim: 简体中文, eng: 英文）
        
        Returns:
            识别出的文字，失败返回 None
        """
        try:
            # 打开图片
            image = Image.open(image_path)
            
            # 使用 Tesseract 识别文字
            text = pytesseract.image_to_string(image, lang=lang)
            
            return text.strip() if text else ""
            
        except Exception as e:
            print(f"OCR 解析失败: {e}")
            return None
    
    @staticmethod
    def parse_image_bytes(image_bytes: bytes, lang: str = "chi_sim+eng") -> Optional[str]:
        """
        解析图片字节流中的文字
        
        Args:
            image_bytes: 图片字节流
            lang: 语言包
        
        Returns:
            识别出的文字
        """
        try:
            from io import BytesIO
            image = Image.open(BytesIO(image_bytes))
            text = pytesseract.image_to_string(image, lang=lang)
            return text.strip() if text else ""
        except Exception as e:
            print(f"OCR 解析失败: {e}")
            return None
    
    @staticmethod
    def get_supported_languages() -> list:
        """获取支持的 Tesseract 语言包"""
        try:
            languages = pytesseract.get_languages()
            return languages
        except Exception:
            return ["chi_sim", "eng"]