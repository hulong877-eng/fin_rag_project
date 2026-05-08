from typing import List, Dict, Optional
from app.utils.logger import logger
import dashscope
from dashscope import Generation
from app.config import Config
import os
import traceback


class LLMClient:
    """LLM 客户端 - 调用通义千问"""

    def __init__(self):
        # 1. 清理可能干扰国内服务的代理环境变量
        os.environ.pop('HTTP_PROXY', None)
        os.environ.pop('HTTPS_PROXY', None)
        os.environ.pop('http_proxy', None)
        os.environ.pop('https_proxy', None)

        # 2. 设置 Key 和模型
        dashscope.api_key = Config.DASHSCOPE_API_KEY
        # 注意：如果你使用标准 DashScope 接口，不需要设置 base_http_api_url
        # dashscope.base_http_api_url = "..." # 兼容模式通常不需要手动设置，除非有特殊需求
        self.model = Config.LLM_MODEL

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        enable_thinking: bool = False
    ) -> str:
        """生成回答"""
        try:
            # --- 调试路标 1：确认进入函数 ---
            print("DEBUG: 正在进入 generate 函数")

            # 构建消息
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # --- 调试路标 2：确认参数 ---
            print(f"DEBUG: 即将调用模型 {self.model}")

            # 调用 API (修复点：使用实例化调用)
            client = Generation()
            response = client.call(
                model=self.model,
                messages=messages,
                result_format="message",
                enable_thinking=enable_thinking,
            )

            # --- 调试路标 3：确认收到响应 ---
            print("DEBUG: 收到 API 响应")

            if response.status_code == 200:
                # 如果有思考过程，可以打印或记录
                if enable_thinking and hasattr(response.output.choices[0].message, 'reasoning_content'):
                    reasoning = response.output.choices[0].message.reasoning_content
                    print(f"思考过程: {reasoning[:200]}...")  # 记录前200字符

                return response.output.choices[0].message.content
            else:
                # 修复点：打印具体的 code 和 message
                print(f"API 错误: Code={response.status_code}, Message={response.message}")
                return f"抱歉，API 返回错误: {response.message}"

        except Exception as e:
            # --- 关键修复：强制打印所有详细错误 ---
            print("\n" + "="*50)
            print("🔴 捕获到严重异常 (请检查以下信息):")
            print(f"异常类型: {type(e).__name__}")
            print(f"异常详情: {str(e)}")
            print("完整堆栈跟踪:")
            traceback.print_exc() # 这会打印出错的具体行数
            print("="*50 + "\n")
            return "抱歉，生成回答时出现严重错误，请查看控制台日志。"

    # ... (保留 generate_with_thinking 和 build_rag_prompt 方法不变) ...
    
    def generate_with_thinking(self, prompt: str, system_prompt: str = None) -> dict:
        """生成回答并返回思考过程"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = Generation.call(
            model=self.model,
            messages=messages,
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