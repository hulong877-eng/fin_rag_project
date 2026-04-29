
#本文件用来测试llm的接口（直接访问api）

import dashscope
from dashscope import MultiModalConversation

dashscope.api_key = "sk-14acd209cbf842eb8b16ec158926ee33"

messages = [{'role': 'user', 'content': '你好，请简单介绍一下你自己。'}]
response = MultiModalConversation.call(
    model='qwen-plus',
    messages=messages,
    result_format='message',
)

print(response)