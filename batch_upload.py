
#用来批量上传测试用的文件

import os
import requests
from pathlib import Path

DOCS_DIR = "D:\coderesourse\金融监督管理局\上海监管局\规范性文件"  # 改成你的目录
UPLOAD_URL = "http://127.0.0.1:8000/api/documents/upload-batch"

# 收集所有文件
files_to_upload = []
for file_path in Path(DOCS_DIR).iterdir():
    if file_path.suffix.lower() in ['.pdf', '.docx', '.txt']:
        files_to_upload.append(('files', (file_path.name, open(file_path, 'rb'))))

# 分批上传（每批20个，避免请求过大）
batch_size = 20
for i in range(0, len(files_to_upload), batch_size):
    batch = files_to_upload[i:i+batch_size]
    
    response = requests.post(UPLOAD_URL, files=batch)
    result = response.json()
    print(f"批次 {i//batch_size + 1}: 成功 {result['summary']['success']}, 失败 {result['summary']['failed']}")

# 关闭所有文件句柄
for _, (_, file_handle) in files_to_upload:
    file_handle.close()