
#通用文件处理
import os
from typing import Optional
from docx import Document as DocxDocument
import PyPDF2
from PIL import Image
import pytesseract

class DocumentProcessor:            #类定义
    """文档处理器 - 支持 PDF、DOCX、TXT、图片（OCR）"""
    
    @staticmethod
    def extract_text(file_path: str) -> Optional[str]:
        """根据文件扩展名提取文本"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.pdf':
            return DocumentProcessor._extract_pdf(file_path)
        elif ext == '.docx':
            return DocumentProcessor._extract_docx(file_path)
        elif ext == '.doc':
            raise ValueError(
                "不支持旧版 .doc 文件。请用 Microsoft Word 打开该文件，选择“另存为”-> Word 文档 (.docx) 后重新上传。"
            )
        elif ext == '.txt':
            return DocumentProcessor._extract_txt(file_path)
        elif ext in ['.png', '.jpg', '.jpeg']:
            return DocumentProcessor._extract_image(file_path)
        else:
            return None
    
    @staticmethod
    def _extract_pdf(file_path: str) -> str:
        text = ""
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    
    @staticmethod
    def _extract_docx(file_path: str) -> str:
        try:
            doc = DocxDocument(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            print(f"DOCX 解析失败: {e}")
            return ""
    @staticmethod
    def _extract_txt(file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    @staticmethod
    def _extract_image(file_path: str) -> str:
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image, lang='chi_sim+eng')
            return text.strip()
        except Exception as e:
            print(f"OCR 解析失败: {e}")
            return ""