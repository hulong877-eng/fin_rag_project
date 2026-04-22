#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 系统准确率与响应时间评估脚本
用法：
    1. 确保本地 RAG 服务已启动（http://127.0.0.1:8000）
    2. 修改下方配置（API Key、文档目录等）
    3. 运行脚本：python evaluate_rag.py
"""

import os
import json
import csv
import re
import time
from typing import List, Dict, Any, Tuple
from pathlib import Path

import requests
import dashscope
from docx import Document
from tqdm import tqdm
from dashscope import MultiModalConversation

# ==================== 配置区域 ====================
DOCS_DIR = r"D:\coderesourse\金融监督管理局\上海监管局\规范性文件"
RAG_API_URL = "http://127.0.0.1:8000/api/chat/ask"   # 非流式接口

DASHSCOPE_API_KEY = "sk-14acd209cbf842eb8b16ec158926ee33"
dashscope.api_key = DASHSCOPE_API_KEY
LLM_MODEL = "qwen3.6-plus"          # 生成问答对使用的模型
EVAL_MODEL = "qwen3.6-plus"         # 评估答案使用的模型

QA_PER_DOC = 2                      # 每个文档生成多少个问答对（文档很短时可改为1）
TOP_K = 3
RAG_API_TIMEOUT = 30

OUTPUT_CSV = "evaluation_results.csv"
# =================================================

def read_docx_text(file_path: str) -> str:
    doc = Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    return "\n".join(full_text)

def call_multimodal_llm(prompt: str, model: str, temperature: float = 0.3) -> str:
    """调用 MultiModalConversation 获取纯文本响应"""
    messages = [{"role": "user", "content": prompt}]
    try:
        response = MultiModalConversation.call(
            model=model,
            messages=messages,
            result_format="message",
            temperature=temperature
        )
        if response.status_code == 200:
            content_list = response.output.choices[0].message.content
            if content_list and isinstance(content_list, list) and len(content_list) > 0:
                return content_list[0].get("text", "")
            else:
                return ""
        else:
            print(f"LLM 调用失败: {response.code} - {response.message}")
            return ""
    except Exception as e:
        print(f"LLM 调用异常: {e}")
        return ""

def generate_qa_pairs_from_doc(text: str, doc_name: str, max_pairs: int) -> List[Dict[str, str]]:
    """从单个文档的文本生成问答对（要求答案基于原文）"""
    if len(text) < 100:
        return []
    
    # 动态决定生成数量：文档很短只生成1个
    num_pairs = 1 if len(text) < 500 else min(max_pairs, 2)
    
    prompt = f"""请根据以下文档内容，生成 {num_pairs} 个问答对。
要求：
1. 问题必须直接基于文档内容，不要编造文档中不存在的主题。
2. 答案必须准确、完整，基于原文，必要时可引用具体条款。
3. 输出格式为 JSON 数组，每个元素包含 "question" 和 "answer" 字段。

示例：
[
  {{"question": "上海银行业金融机构应在何时提交社会责任报告？", "answer": "每年六月底前向监管部门提交上一年度的企业社会责任报告。"}}
]

文档名称：{doc_name}
文档内容：
{text}
"""
    response_text = call_multimodal_llm(prompt, LLM_MODEL, temperature=0.2)
    if not response_text:
        return []
    
    # 提取 JSON 数组
    json_match = re.search(r'\[\s*\{.*\}\s*\]', response_text, re.DOTALL)
    if not json_match:
        print(f"  无法从响应中提取 JSON: {response_text[:200]}")
        return []
    
    try:
        qa_list = json.loads(json_match.group())
        # 可选：简单验证答案中是否包含文档中的关键词（防止幻觉）
        valid = []
        for qa in qa_list:
            if "question" in qa and "answer" in qa:
                # 一个宽松的验证：答案长度 > 10 且包含中文
                if len(qa["answer"]) > 10 and any('\u4e00' <= ch <= '\u9fff' for ch in qa["answer"]):
                    valid.append(qa)
        return valid[:max_pairs]
    except json.JSONDecodeError as e:
        print(f"  JSON 解析失败: {e}")
        return []

def call_rag_api(question: str) -> Tuple[Dict[str, Any], float]:
    """调用 RAG 接口，返回 (响应数据, 响应时间秒)"""
    payload = {"question": question, "top_k": TOP_K}
    start_time = time.time()
    try:
        resp = requests.post(RAG_API_URL, json=payload, timeout=RAG_API_TIMEOUT)
        elapsed = time.time() - start_time
        if resp.status_code == 200:
            return resp.json(), elapsed
        else:
            return {"error": f"HTTP {resp.status_code}", "answer": "", "sources": []}, elapsed
    except Exception as e:
        return {"error": str(e), "answer": "", "sources": []}, time.time() - start_time

def evaluate_answer(question: str, ground_truth: str, system_answer: str) -> Tuple[bool, str]:
    """使用 LLM 评估答案是否正确（宽松标准）"""
    judge_prompt = f"""你是一个宽松的评判者。请判断以下系统生成的答案是否准确回答了问题，是否与标准答案的核心内容一致。
问题：{question}
标准答案：{ground_truth}
系统答案：{system_answer}

如果系统答案包含了标准答案的关键信息（不必完全相同），请输出 {{"correct": true, "reason": "简短理由"}}，否则输出 {{"correct": false, "reason": "简短理由"}}。
只输出 JSON，不要有其他内容。
"""
    response_text = call_multimodal_llm(judge_prompt, EVAL_MODEL, temperature=0.1)
    if not response_text:
        return False, "评估 LLM 无响应"
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            return result.get("correct", False), result.get("reason", "")
        except json.JSONDecodeError:
            return False, "评估结果 JSON 解析失败"
    else:
        return False, "评估结果无 JSON"

def main():
    # 获取所有 docx 文件，过滤临时文件（以 ~$ 开头）
    all_files = Path(DOCS_DIR).glob("*.docx")
    docx_files = [f for f in all_files if not f.name.startswith("~$")]
    if not docx_files:
        print("未找到任何有效的 docx 文件，请检查 DOCS_DIR 配置")
        return

    print(f"找到 {len(docx_files)} 个 docx 文件，每个文件最多生成 {QA_PER_DOC} 个问答对")
    all_qa_pairs = []

    for f in tqdm(docx_files, desc="生成问答对"):
        try:
            text = read_docx_text(str(f))
        except Exception as e:
            print(f"  读取文件失败 {f.name}: {e}")
            continue
        if not text.strip():
            print(f"  跳过空文件: {f.name}")
            continue
        qa_list = generate_qa_pairs_from_doc(text, f.name, QA_PER_DOC)
        if qa_list:
            all_qa_pairs.extend(qa_list)
            print(f"  从 {f.name} 生成 {len(qa_list)} 个问答对")
        else:
            print(f"  未能从 {f.name} 生成任何问答对")

    if not all_qa_pairs:
        print("没有生成任何有效的问答对，退出")
        return

    print(f"共生成 {len(all_qa_pairs)} 个问答对，开始调用 RAG 接口并评估...")

    results = []
    correct_count = 0
    response_times = []

    for qa in tqdm(all_qa_pairs, desc="评估进度"):
        question = qa["question"]
        ground_truth = qa["answer"]
        rag_resp, elapsed = call_rag_api(question)
        response_times.append(elapsed)
        if "error" in rag_resp:
            system_answer = f"[错误] {rag_resp['error']}"
            correct = False
            reason = "RAG 接口调用失败"
        else:
            system_answer = rag_resp.get("answer", "")
            correct, reason = evaluate_answer(question, ground_truth, system_answer)
        if correct:
            correct_count += 1
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "system_answer": system_answer,
            "correct": correct,
            "reason": reason,
            "response_time": elapsed,
            "sources": json.dumps(rag_resp.get("sources", []), ensure_ascii=False)
        })

    total = len(results)
    accuracy = correct_count / total * 100 if total else 0
    avg_time = sum(response_times) / total if total else 0
    sorted_times = sorted(response_times)
    p95 = sorted_times[int(total * 0.95)] if total else 0
    p99 = sorted_times[int(total * 0.99)] if total else 0
    min_time = min(response_times) if response_times else 0
    max_time = max(response_times) if response_times else 0

    print("\n" + "="*60)
    print(f"评估完成！")
    print(f"总问答对数量: {total}")
    print(f"正确数量: {correct_count}")
    print(f"准确率: {accuracy:.2f}%")
    print("\n响应时间统计（秒）:")
    print(f"  平均: {avg_time:.3f}s")
    print(f"  最小: {min_time:.3f}s")
    print(f"  最大: {max_time:.3f}s")
    print(f"  P95:  {p95:.3f}s")
    print(f"  P99:  {p99:.3f}s")
    print("="*60)

    # 保存 CSV，避免权限问题
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"evaluation_results_{timestamp}.csv"
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
        fieldnames = ["question", "ground_truth", "system_answer", "correct", "reason", "response_time", "sources"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"详细结果已保存至 {output_file}")
if __name__ == "__main__":
    main()