"""
第 1 步：确认你能把话送到模型，并且把话拿回来。

这一行代码是后面所有 agent 的地基：
    messages 传进去  ->  模型回一段话  ->  你把它打印出来

Agent 的"思考"环节，本质就是这个调用的反复执行。
所以别急着写循环，先确保这一次调用是通的。

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage0\\01_hello_llm.py
"""

import os
import time

from openai import OpenAI

# ---- 1. 拿钥匙 ----
# 密钥不写死在代码里。写死在代码里，一旦把文件发给别人或传到 GitHub，就是一个漏水的桶。
API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    raise SystemExit(
        "没找到 DEEPSEEK_API_KEY。\n"
        "当前这个终端读不到它，换一个新开的终端再试，或者先设置环境变量。"
    )

# ---- 2. 建客户端 ----
# DeepSeek 的接口与 OpenAI 兼容，所以可以直接用 openai 这个库，只换一个地址。
# 这就是为什么学 agent 不用一开始就绑死某一家厂商：换 base_url 就换模型。
client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com",
)

# ---- 3. 准备消息 ----
# messages 是一个列表，agent 的全部"记忆"就是这个列表。
# 后面你会看到：agent 每走一步，就往这个列表里追加一条，上下文就这么长出来的。
messages = [
    {"role": "system", "content": "你是一个简洁的助手，回答不超过三句话。"},
    {"role": "user", "content": "用一句话说明什么是 AI Agent。"},
]

print("正在请求...\n")
start = time.time()

# ---- 4. 发出去 ----
try:
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=0.3,
    )
except Exception as e:
    # 出错时把原始错误打出来，别吞掉。
    # 初学者最常见的问题是网络、密钥、模型名三件事，原始报错里都写着答案。
    print(f"调用失败：{type(e).__name__}")
    print(f"详细信息：{e}")
    raise SystemExit(1)

elapsed = time.time() - start

# ---- 5. 把话拿回来 ----
print("模型回复：")
print(resp.choices[0].message.content)
print()
print(f"耗时 {elapsed:.2f} 秒")
print(f"token 用量：输入 {resp.usage.prompt_tokens}，输出 {resp.usage.completion_tokens}")
print()
print("这两行 token 数字记住它。后面 agent 一次任务要跑十几轮，")
print("每一轮都会重新把整个 messages 发一遍，成本就是这么涨上去的。")
