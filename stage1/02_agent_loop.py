"""
第 4 步：主循环。

前面三块零件你都摸过了：
    1. 模型能说话、能"要"工具        （01_tool_calling.py）
    2. 工具执行完，结果要回填进 messages
    3. 工具按名字查表分发              （你自己修的那个 bug）

但那时候流程是写死的：调一次 -> 干活 -> 再调一次 -> 结束。
真实任务不长这样。你不知道要几步，也不知道哪一步才算完。

这个脚本把三块零件拼成一个 while：
    只要模型还要工具，就继续转；
    模型不再要工具了，说明它认为活干完了，退出。

那个循环，就是 agent 的心脏。你后面看的任何框架，无论包装多厚，
扒到最后都是这一个循环。

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage1\\02_agent_loop.py
"""

import json
import os
from pathlib import Path

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"


# ==================== 工具实现 ====================
DATA_DIR = Path(__file__).parent.parent / "data"


def read_file(filename: str) -> str:
    """读 data 目录下的文本文件。"""
    # 限制在 data 目录内。这是安全边界，不是可选项 ——
    # 模型可以让你读任何路径，你不设限，它就能读你的密钥文件。
    target = (DATA_DIR / filename).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())):
        return "错误：只允许读取 data 目录下的文件"
    if not target.exists():
        return f"错误：文件不存在 {filename}"
    return target.read_text(encoding="utf-8").strip()


def get_weather(city: str) -> str:
    data = {
        "北京": "晴，8°C，西北风 3 级",
        "上海": "小雨，14°C，东风 2 级",
        "广州": "多云，22°C，南风 2 级",
        "深圳": "多云，24°C，南风 2 级",
    }
    return data.get(city, f"没有 {city} 的天气数据")


def get_time(city: str) -> str:
    data = {"北京": "15:29", "上海": "15:29", "广州": "15:29", "深圳": "15:29"}
    return data.get(city, "未知")


# ==================== 工具说明书 ====================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取 data 目录下的文本文件内容。当任务提到某个文件名、或需要查看本地记录时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名，例如 todo.txt"}
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气。涉及天气、气温、下雨、穿衣的问题都必须调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，中文，例如 北京"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询指定城市的当前时间。只在用户明确问几点、问时间时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，中文"}
                },
                "required": ["city"],
            },
        },
    },
]

# 名字 -> 函数。就是你自己修出来的那张表。
TOOL_FUNCS = {
    "read_file": read_file,
    "get_weather": get_weather,
    "get_time": get_time,
}


# ==================== 主循环 ====================
def run_agent(task: str, max_steps: int = 8) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是一个会用工具的助手。需要信息时先调用工具去拿，不要凭空猜测；拿到结果后再根据结果回答。",
        },
        {"role": "user", "content": task},
    ]

    total_tokens = 0

    for step in range(1, max_steps + 1):
        print(f"\n{'-' * 62}\n第 {step} 轮\n{'-' * 62}")

        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        total_tokens += resp.usage.prompt_tokens
        msg = resp.choices[0].message

        if msg.content:
            print(f"[它说] {msg.content}")

        # ---- 终止条件：不再要工具，说明它认为可以交差了 ----
        if not msg.tool_calls:
            print(f"\n>>> 循环退出，共跑 {step} 轮，累计输入 {total_tokens} token")
            return msg.content

        # ---- 它要干活了 ----
        print(f"[它要] {len(msg.tool_calls)} 个工具")
        for tc in msg.tool_calls:
            print(f"       {tc.function.name} {tc.function.arguments}")

        # 把这次请求存进历史，否则下一轮它不知道自己刚做过什么
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # 执行，回填
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            fn = TOOL_FUNCS.get(tc.function.name)
            result = fn(**args) if fn else f"错误：没有名为 {tc.function.name} 的工具"
            short = result.replace("\n", " / ")[:70]
            print(f"[执行] {tc.function.name} -> {short}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )

    # ---- 兜底：模型赖着不停 ----
    print(f"\n>>> 到 {max_steps} 轮上限，强制停止。")
    return "任务未在限定轮数内完成。"


if __name__ == "__main__":
    TASK = "读一下 todo.txt，看看我想去哪些城市，查一下这些城市现在的天气，然后推荐一个最适合今天出门的，说明理由。"

    print("任务：" + TASK)
    answer = run_agent(TASK, max_steps=8)

    print("\n" + "=" * 62)
    print("最终回答：")
    print(answer)
    print("=" * 62)
    print()
    print("回头看这个循环，它只有三件事：")
    print("  1. 问模型：下一步干什么")
    print("  2. 如果它要工具，就执行，把结果塞回 messages")
    print("  3. 如果它不要工具了，退出")
    print()
    print("max_steps 是硬止损。没有它，模型陷入死循环时你的额度会一直烧。")
    print("生产环境里这个数一定要设，而且要设得比你想象的小。")
