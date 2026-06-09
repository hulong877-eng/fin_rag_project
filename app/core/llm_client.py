from typing import List, Dict, Optional
from app.utils.logger import logger
import dashscope
from dashscope import Generation
from app.config import Config
import os
import time


class LLMClient:
    """LLM 客户端 - 调用通义千问"""

    MAX_RETRIES = 3
    RETRY_DELAY = 1.0

    def __init__(self):

        #设置 Key 和模型
        dashscope.api_key = Config.DASHSCOPE_API_KEY
        self.model = Config.LLM_MODEL

    def _call_with_retry(self, model, messages, **kwargs):
        """带重试的 LLM API 调用，处理 429/超时等临时错误"""
        last_error = None
        for attempt in range(self.MAX_RETRIES):
            try:
                response = Generation.call(model=model, messages=messages, **kwargs)
                if response.status_code == 200:
                    return response
                code = response.status_code
                if code in (429, 503) and attempt < self.MAX_RETRIES - 1:
                    wait = self.RETRY_DELAY * (2 ** attempt)
                    logger.warning(f"LLM API {code}，第{attempt+1}次重试，等待{wait}s")
                    time.sleep(wait)
                    continue
                logger.error(f"API 错误: Code={code}, Message={response.message}")
                return response
            except Exception as e:
                last_error = e
                if attempt < self.MAX_RETRIES - 1:
                    wait = self.RETRY_DELAY * (2 ** attempt)
                    logger.warning(f"LLM API 异常，第{attempt+1}次重试，等待{wait}s: {e}")
                    time.sleep(wait)
        raise last_error or Exception("LLM API 重试耗尽")

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        enable_thinking: bool = False
    ) -> str:
        """生成回答"""
        try:
            logger.debug(f"正在调用模型 {self.model}")

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            response = self._call_with_retry(
                self.model, messages,
                result_format="message",
                enable_thinking=enable_thinking,
            )
            logger.debug("收到 API 响应")

            if response.status_code == 200:
                if enable_thinking and hasattr(response.output.choices[0].message, 'reasoning_content'):
                    reasoning = response.output.choices[0].message.reasoning_content
                    logger.debug(f"思考过程: {reasoning[:200]}...")

                return response.output.choices[0].message.content
            else:
                logger.error(f"API 错误: Code={response.status_code}, Message={response.message}")
                return f"抱歉，API 返回错误: {response.message}"

        except Exception as e:
            logger.exception("生成回答时出现异常")
            return "抱歉，生成回答时出现严重错误。"

    def generate_from_messages(
        self,
        messages: list,
        enable_thinking: bool = False
    ) -> str:
        """从消息列表生成回答（正确传递 system/user/assistant 角色）"""
        try:
            response = self._call_with_retry(
                self.model, messages,
                result_format="message",
                enable_thinking=enable_thinking,
            )
            if response.status_code == 200:
                return response.output.choices[0].message.content
            else:
                logger.error(f"API 错误: Code={response.status_code}, Message={response.message}")
                return f"抱歉，API 返回错误: {response.message}"
        except Exception as e:
            logger.exception("生成回答时出现异常")
            return "抱歉，生成回答时出现严重错误。"

    # ... (保留 generate_with_thinking 和 build_rag_prompt 方法不变) ...
    
    def generate_with_thinking(self, prompt: str, system_prompt: str = None) -> dict:
        """生成回答并返回思考过程"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self._call_with_retry(
            self.model, messages,
            result_format="message",
            enable_thinking=True,
        )
        
        if response.status_code == 200:
            return {
                "content": response.output.choices[0].message.content,
                "reasoning": getattr(response.output.choices[0].message, 'reasoning_content', ''),
                "success": True
            }
        else:
            return {
                "content": f"错误: {response.message}",
                "reasoning": "",
                "success": False
            }
    
    def generate_stream_from_messages(self, messages: list):
        """流式生成 - 从消息列表（正确传递 system/user/assistant 角色）"""
        try:
            responses = Generation.call(
                model=self.model,
                messages=messages,
                result_format="message",
                stream=True,
            )
            previous_length = 0
            for response in responses:
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    if content:
                        new_content = content[previous_length:]
                        if new_content:
                            yield new_content
                            previous_length = len(content)
                else:
                    yield f"\n错误: {response.message}"
                    break
        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"\n抱歉，生成回答时出现错误: {str(e)}"

    def generate_stream(self, prompt: str, system_prompt: str = None):
        """流式生成回答 - 返回生成器"""
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            # 使用 call() 方法 + stream=True 参数
            responses = Generation.call(
                model=self.model,
                messages=messages,
                result_format="message",
                stream=True,  # 启用流式输出
            )
            
            previous_length = 0  # 记录上一次返回的内容长度
            
            for response in responses:
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    if content:
                        # 只返回新增的部分（增量更新）
                        new_content = content[previous_length:]
                        if new_content:
                            yield new_content
                            previous_length = len(content)
                else:
                    yield f"\n错误: {response.message}"
                    break
        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"\n抱歉，生成回答时出现错误: {str(e)}"
    def build_rag_prompt(self, question: str, contexts: List[Dict]) -> tuple:
        """构建 RAG 提示词"""
        context_text = "\n\n---\n\n".join([
            f"【资料 {i+1}】\n{ctx['content']}"
            for i, ctx in enumerate(contexts)
        ])
        
        # 优化后的系统提示词：去掉了标注来源的要求，并整理了缩进
        system_prompt = """你是金融制度专家。请基于提供的资料回答问题。
要求：
1. 答案必须基于资料内容
2. 如果资料中没有相关信息，请明确说明
3. 答案要简洁、准确"""
                
        prompt = f"""资料：
{context_text}

问题：{question}

答案："""
                
        return prompt, system_prompt