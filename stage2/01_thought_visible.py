"""
第 5 步（上）：把 Thought 逼出来看一眼。

— 为什么现在做这一步 —

你昨天写的 stage1/02_agent_loop.py，那个 while 循环，
名字就叫 ReAct。教科书里它被画成三段：

    Thought（想）  ->  Action（做）  ->  Observation（看结果）  -> 回到 Thought

但你去翻自己那个脚本的输出，会发现一个怪事：
模型几乎从来不"想给你看"。它要么一声不吭直接甩 tool_calls，
要么只说一句"我来帮你查一下"这种客套话。

为什么？因为 function calling 是一条**结构化通道**：
模型把决策压缩进了 tool_calls 的 name 和 arguments 里，
"我为什么这么选"的那段话，在传输过程中被抹掉了。
它内部想过，但没写出来。

这不是 bug，是协议的设计。代价是可解释性 ——
出问题时你不知道它为什么挑了那个工具、那个参数。

— 这个脚本干什么 —

同一个任务，两版 system prompt，跑两次，只看 content 字段：
    A 组：普通提示词        -> content 里是什么？
    B 组：你写的 ReAct 提示词 -> content 里是什么？

— 跑法（在 agent-learning 目录下）—

    .venv\\Scripts\\python.exe stage2\\01_thought_visible.py
"""

import os
from email import message

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"

# 工具说明书写好放在这，今晚不用你操心这块
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，中文"}},
                "required": ["city"],
            },
        },
    }
]


SYSTEM_PLAIN = "你是一个会用工具的助手。"

# TODO 1 ————————————————————————————————————————————————
# 写一段 system prompt，要求模型在调工具之前先吐出一行思考。
#
# 要求：
#   1. 规定格式：以「思考：」开头，独占一行
#   2. 规定内容：这行思考里必须说清「为什么要这个工具」和「打算拿它干什么」
#
# 注意：只写"请先思考一下"是没用的，它会回你一段散文，你还得再解析。
#       要给它格式，就像 ReAct 论文的提示词模板那样。
SYSTEM_REACT = ("""你是一个会调用工具的助手。
请严格按照以下格式进行回应:
Thought:你的思考过程，要求必须说清楚为什么要用这个工具和打算拿它做什么。
  你必须在 Thought: 字段后使用 Finish[最终答案] 来输出最终答案。
""")
# ——————————————————————————————————————————————————————

TASK = "帮我查一下杭州现在的天气，我要决定穿什么。"


def probe(system_prompt: str, label: str) -> None:
    """用给定的 system prompt 跑一次，把关键字段打出来。"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": TASK},
    ]
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    msg = resp.choices[0].message
    text = msg.content or ""

    print(f"\n{'=' * 58}")
    print(f"{label}")
    print("=" * 58)
    print(f"content 长度：{len(text)}")
    print(f"content 原文：{text!r}")
    print(f"tool_calls  ：{[tc.function.name for tc in (msg.tool_calls or [])]}")
    # TODO 2 ————————————————————————————————————————————
    # 打印一行判断：这条 message 是不是「既说了话、又要了工具」？
    # 跑出来能一眼看出 True / False 即可。
    #
    # print(...)
    print("是否既说了话、又要了工具：", bool(msg.content and msg.tool_calls))
    # ——————————————————————————————————————————————————


if __name__ == "__main__":
    probe(SYSTEM_PLAIN, "A 组：普通提示词")
    probe(SYSTEM_REACT, "B 组：你写的 ReAct 提示词")

    # ——— 跑完在这里记一行 ————————————————————————————
    # A 组 content 是：''
    # tool_calls  ：['get_weather']
    # 是否既说了话、又要了工具： False
    # B 组 content 是：'Thought:用户想知道杭州现在的天气，以便决定穿什么。我需要调用 get_weather 工具查询杭州的实时天气。\nAction:调用 get_weather 查询杭州天气。'
    # tool_calls  ：['get_weather']
    # 是否既说了话、又要了工具： True
    # 结论（一句话）：规范的提示词能够迫使模型说出思考过程，从而提高可解释性。
    # ————————————————————————————————————————————————
