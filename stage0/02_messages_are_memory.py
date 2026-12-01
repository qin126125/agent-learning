"""
第 2 步：看清 agent 的"记忆"到底是什么。

几乎所有人都以为模型能记住对话。它记不住。
所谓"记得"，是每次调用时，你把前面的话重新塞回 messages 里。

这个脚本做三件事：
  1. 先告诉它一个名字，再问它 —— 看它记不记得
  2. 换一个空的 messages 再问一次 —— 看它是不是真失忆
  3. 把历史带上再问 —— 看它"想起来"的同时，token 涨了多少

跑法（在 agent-learning 目录下，不需要先 activate）：
    .venv\\Scripts\\python.exe stage0\\02_messages_are_memory.py
"""

import os

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"


def ask(messages):
    """发一次请求，返回（回复内容, 输入 token 数）。"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


# ============ 第 1 轮：告诉它一个名字 ============
history = [{"role": "user", "content": "我叫小明，请记住我的名字。"}]
answer1, pt1 = ask(history)
print("[第 1 轮] 我说：我叫小明，请记住我的名字。")
print(f"[第 1 轮] 它说：{answer1}")
print(f"[第 1 轮] 输入 token：{pt1}")

# 把它的回复也存进历史。注意这一步 —— agent 循环里，每一轮都要这么追加。
history.append({"role": "assistant", "content": answer1})


# ============ 第 2 轮：失忆版，不带历史 ============
fresh = [{"role": "user", "content": "我叫什么名字？"}]
answer2, pt2 = ask(fresh)
print("\n[第 2 轮 · 失忆版] 我问：我叫什么名字？")
print(f"[第 2 轮 · 失忆版] 它说：{answer2}")
print(f"[第 2 轮 · 失忆版] 输入 token：{pt2}")


# ============ 第 3 轮：带历史版 ============
history.append({"role": "user", "content": "我叫什么名字？"})
answer3, pt3 = ask(history)
print("\n[第 3 轮 · 带历史] 我问：我叫什么名字？")
print(f"[第 3 轮 · 带历史] 它说：{answer3}")
print(f"[第 3 轮 · 带历史] 输入 token：{pt3}")
history.append({"role": "assistant", "content": answer3})


# ============ 第 4 轮：带历史版 ============
history.append({"role": "user", "content": "我改名为小刚了，我叫什么？"})
answer4, pt4 = ask(history)
history.append({"role": "assistant", "content": answer4})
print("\n[第 4 轮 · 带历史] 我问：我改名为小刚了，我叫什么？")
print(f"[第 4 轮 · 带历史] 它说：{answer4}")
print(f"[第 4 轮 · 带历史] 输入 token：{pt4}")


# ============ 第 5 轮：带历史版 ============
history.append({"role": "user", "content": "我一共有几个名字？"})
answer5, pt5 = ask(history)
history.append({"role": "assistant", "content": answer5})
print("\n[第 5 轮 · 带历史] 我问：我一共有几个名字？")
print(f"[第 5 轮 · 带历史] 它说：{answer5}")
print(f"[第 5 轮 · 带历史] 输入 token：{pt5}")


# ============ 结论 ============
print("\n" + "-" * 50)
print(f"失忆版输入 {pt2} token，带历史版输入 {pt3} token。")
print("多出来的部分，就是你手动塞回去的对话。")
print()
print("这就是所谓的'记忆'：不是模型记住了，是你每次都重新喂给它。")
print("也正因如此，agent 跑十几轮会很贵 —— 每一轮都要把全部历史重发一遍。")
print("后面要学的'上下文压缩'，就是在解决这个成本问题。")
