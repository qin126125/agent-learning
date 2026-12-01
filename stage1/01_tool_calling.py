"""
第 3 步：给模型一双手。

到这一步为止，模型只会说话。
你问它天气，它不会去查，它能做的只有两件事：编一段像样的话，或者老实说自己做不到。

工具调用（function calling）解决的就是这个：
    模型不执行任何东西，它只输出"我要调这个函数，参数是这些"。
    真正执行的是你的代码。执行完，你把结果塞回 messages，它再基于结果回答。

这个脚本分两段：
    第一段不给工具 —— 看它怎么应付
    第二段给工具 —— 看它怎么求助，然后看结果怎么回去

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage1\\01_tool_calling.py
"""

import json
import os

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"


# ============ 工具的真实实现 ============
def get_weather(city: str) -> str:
    """这里是假数据。真项目里，函数体就是去调一个天气 API。"""
    data = {
        "北京": "晴，8°C，西北风 3 级",
        "上海": "小雨，14°C，东风 2 级",
        "广州": "多云，22°C，南风 2 级",
    }
    return data.get(city, f"没有 {city} 的天气数据")

def get_time(city: str) -> str:
    """这里是假数据。真项目里，函数体就是去调一个时间 API。"""
    data = {
        "北京": "2023-04-01 12:00:00",
        "上海": "2023-04-01 13:00:00",
        "广州": "2023-04-01 14:00:00",
    }
    return data.get(city, f"没有 {city} 的时间数据")

# ============ 工具的说明书（交给模型看的那份）============
# 注意：模型看不到 get_weather 的代码，它只能看到这段描述。
# 所以 description 写得准不准，直接决定它会不会用、用得对不对。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气。凡是涉及天气、气温、下雨、刮风、穿什么衣服的问题，都必须调用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，用中文，例如：北京、上海、广州",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询指定城市的实时时间。凡是涉及时间、时间点、时间范围的问题，都必须调用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，用中文，例如：北京、上海、广州",
                    }
                },
                "required": ["city"],
            },
        },
    }
]

TOOL_FUNCS = {
    "get_weather": get_weather,
    "get_time": get_time,
}

QUESTION = "北京现在几点了？天气怎么样？"


# ============ 第一段：不给工具 ============
print("=" * 62)
print("【第一段】不提供工具，直接问")
print("=" * 62)

r1 = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": QUESTION}],
)
print("模型回答：")
print("  " + r1.choices[0].message.content)

print()
print("它没有查任何东西。它手上没有工具，只有一张嘴。")


# ============ 第二段：给工具 ============
print()
print("=" * 62)
print("【第二段】提供 get_weather 工具，同一个问题再问一次")
print("=" * 62)

messages = [{"role": "user", "content": QUESTION}]

# --- 第一次调用：看模型会不会主动要工具 ---
resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
msg = resp.choices[0].message

print("\n>>> 第一次调用，模型返回了什么：")
print(f"    content    : {msg.content!r}")
print(f"    tool_calls : {len(msg.tool_calls) if msg.tool_calls else 0} 个")

if not msg.tool_calls:
    print("\n这次它没要工具，直接答了。可能是这句话没触发它的判断，重跑一次试试。")
    raise SystemExit(0)

for tc in msg.tool_calls:
    print(f"      - name = {tc.function.name}")
    print(f"        args = {tc.function.arguments}")

# --- 把模型这次的请求原样存进历史 ---
# 少这一步，下一轮它就不知道自己刚才要过工具，会一直重复要。
messages.append(
    {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ],
    }
)

# --- 轮到你的代码干活 ---
print("\n>>> 现在轮到你的代码执行：")
for tc in msg.tool_calls:
    args = json.loads(tc.function.arguments)
    fn = TOOL_FUNCS.get(tc.function.name)
    if fn is None:
        result = f"错误：没有名为 {tc.function.name} 的工具"
    else:
        result = fn(**args)
    print(f"    {tc.function.name}({args})  ->  {result}")
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": result,
        }
    )

# --- 第二次调用：把工具结果带回去 ---
final = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
print("\n>>> 第二次调用，最终回答：")
print("  " + final.choices[0].message.content)

# --- 看看最终的消息长什么样 ---
print("\n>>> 这轮对话最终由这些消息拼成：")
for i, m in enumerate(messages):
    if m["role"] == "tool":
        print(f"    [{i}] tool        {m['content']}")
    elif m.get("tool_calls"):
        names = ", ".join(t["function"]["name"] for t in m["tool_calls"])
        print(f"    [{i}] assistant   (请求调用 {names})")
    else:
        print(f"    [{i}] {m['role']:<11} {m['content']}")

print("\n" + "-" * 62)
print("看清楚一件事：从头到尾，模型没有执行过 get_weather。")
print("它只输出了一段 JSON —— '我想调这个函数，参数是这些'。")
print("真正跑函数、拿结果的，是你的 Python 代码。")
print()
print("这就是聊天机器人和 agent 的分界线：")
print("前者只能输出文字，后者能通过你的代码去动外面的世界。")
