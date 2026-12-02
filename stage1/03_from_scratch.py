"""
stage1/03_from_scratch.py —— 从零复现：单轮工具调用

规则（先读三遍）：
  1. 不许打开 01_tool_calling.py。写完、跑通了，再回去对照，看差在哪。
  2. 卡住的时候不许翻代码，先在纸上画出这次对话最终会有几条 message、每条长什么样。
     画不出来，说明是理解问题，不是语法问题 —— 那就该卡住。
  3. 每个 TODO 都是空的。填的时候不许复制粘贴 01 的内容，只能凭自己记得的结构写。

任务场景（和 01 不一样，别套记忆）：
    用户：我下周三要从呼和浩特去杭州面试，帮我查下高铁票，再查一下杭州西湖附近的酒店。

这一轮要发生的事，一共 6 步：
    ① 把两个工具的"说明书"交给模型
    ② 问模型
    ③ 看它是不是要工具（要了就打印出来）
    ④ 把它"要工具"这件事原样存进历史     ←←← 最容易漏，漏了它就会重复要
    ⑤ 你自己执行工具，把结果以正确的身份塞回历史
    ⑥ 再问一次，拿到最终答案

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage1\\03_from_scratch.py

填完自检清单（跑通后逐条确认，答不上来就是没真懂）：
    [ ] 模型到底有没有执行过 get_train_ticket？谁执行的？
    [ ] messages 最后有几条？每条 role 是什么？
    [ ] 把第 ④ 步删掉再跑一次，看到什么现象？为什么？
    [ ] 把某条 role:"tool" 的 tool_call_id 改成错的，看到什么报错？
    [ ] 两个工具的结果必须都在最终答案里出现，缺一个就是没回填对
"""

import json
import os
from json import tool

from openai import OpenAI
from openai.types.beta.threads.runs import tool_call, tool_calls_step_details

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"


# ============================================================
# 工具的真实实现（这部分给你，不是今天的考点）
# 真项目里，函数体就是去调 12306 / 携程的 API
# ============================================================
def get_train_ticket(origin: str, destination: str) -> str:
    data = {
        ("呼和浩特", "杭州"): "G1234 次，07:20 发车，18:45 到达，二等座 685.5 元，余票 12 张",
        ("呼和浩特", "北京"): "G456 次，08:10 发车，10:35 到达，二等座 215 元，余票 30 张",
    }
    return data.get((origin, destination), f"没有查到 {origin} 到 {destination} 的车次")

def get_hotel(city: str, area: str) -> str:
    data = {
        ("杭州", "西湖"): "西湖边全季酒店，大床房 389 元/晚，距西湖 600 米，评分 4.7",
        ("杭州", "滨江"): "滨江亚朵酒店，大床房 328 元/晚，距地铁 200 米，评分 4.6",
    }
    return data.get((city, area), f"没有查到 {city}{area} 附近的酒店")


# ============================================================
# TODO 1 —— 工具的"说明书"
#
# 模型看不到上面那两个函数的代码，它只能看到这里写的东西。
# 所以：name 必须和 TOOL_FUNCS 的 key 一致，parameters 必须写清每个参数的
#      类型和含义 —— 少写一个参数，模型就不知道该填什么。
#
# 第一个工具（get_train_ticket）的说明书给你当模板，照着写第二个。
# 注意第二个工具有 **两个** 参数，别只写一个。
# ============================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_train_ticket",
            "description": "查询两个城市之间的高铁车次、发车时间、票价和余票。凡是问怎么去、坐什么车、票价多少，都必须调用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {
                        "type": "string",
                        "description": "出发城市，中文，例如：呼和浩特",
                    },
                    "destination": {
                        "type": "string",
                        "description": "到达城市，中文，例如：杭州",
                    },
                },
                "required": ["origin", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hotel",
            "description": "查询某个城市某个区域的酒店。凡是问哪里有啥好住的，都必须调用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市，中文，例如：杭州",
                    },
                    "area": {
                        "type": "string",
                        "description": "区域/地标，中文，例如：西湖",
                    },
                },
                "required": ["city", "area"],
            },
        },
    },
    # TODO 1：在这里写 get_hotel 的说明书
    #   参数：city（城市）、area（区域/地标，例如"西湖"）
    #   两个都必填
]


# 工具名 → 真正要执行的函数。
# 这一行是分发表：模型给出名字，你靠它找到函数。写错 key 名，运行时就找不到。
TOOL_FUNCS = {
    "get_train_ticket": get_train_ticket,
    "get_hotel": get_hotel,
    # TODO 1 续：把 get_hotel 也登记进来
}

QUESTION = "我下周三要从呼和浩特去杭州面试，帮我查下高铁票，再查一下杭州西湖附近的酒店。"


# ============================================================
# 开始
# ============================================================
messages = [{"role": "user", "content": QUESTION}]

# ------------------------------------------------------------
# TODO 2 —— 第一次调用
#
# 要求：把 TOOLS 交出去，把返回的 message 对象取到变量 msg 里。
# 提示：client.chat.completions.create(...) 要三个参数：model / messages / tools
#       取 message 的写法是 resp.choices[0].message
# ------------------------------------------------------------
resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
msg = resp.choices[0].message

# ------------------------------------------------------------
# TODO 3 —— 判定：它要工具了吗？
#
# 要求：
#   - 没有 tool_calls（None 或空列表）就打印 content 并退出（raise SystemExit）
#   - 有的话，把每个 tool_call 的名字和 arguments 打印出来
# 提示：msg.tool_calls 是列表，每个元素有 .id / .function.name / .function.arguments
#       注意 .arguments 是一段 **字符串**，不是 dict
# ------------------------------------------------------------
tool_calls_step_details = msg.tool_calls
if not tool_calls_step_details :
    print(msg.content)
    raise SystemExit
for tool_call_step_detail in tool_calls_step_details:
    print(f"Tool call: {tool_call_step_detail.function.name}")
    print(f"Arguments: {tool_call_step_detail.function.arguments}")


# ------------------------------------------------------------
# TODO 4 —— 把"它要工具"这件事原样存进历史
#
# 要求：append 一条 role="assistant" 的消息，带 tool_calls 字段。
#       结构要和 API 返回的保持一致（id / type / function.name / function.arguments）
# 为什么必须做：不存这一步，第二轮它就不知道自己刚才要过工具，会一直重复要。
#               这是整个单轮调用里最容易漏的一步。
# ------------------------------------------------------------
messages.append(
    {
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
    }
)

# ------------------------------------------------------------
# TODO 5 —— 你执行工具，把结果回填
#
# 要求：遍历 msg.tool_calls，对每一个：
#       1) json.loads 解析 arguments 成 dict
#       2) 用 TOOL_FUNCS 按名字找到函数
#       3) 用 **kwargs 解包调用它
#       4) append 一条 role="tool" 的消息，必须带 tool_call_id，值是 tc.id
#    另外：如果名字在 TOOL_FUNCS 里找不到，不要让它崩，返回一句错误字符串
# ------------------------------------------------------------
for tool_call_step_detail in msg.tool_calls:
    try:
        tool_call = TOOL_FUNCS[tool_call_step_detail.function.name](
            **json.loads(tool_call_step_detail.function.arguments)
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_step_detail.id,
                "content": tool_call,
            }
        )
    except KeyError:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_step_detail.id,
                "content": "Error: Tool function not found",
            }
        )
# ------------------------------------------------------------
# TODO 6 —— 第二次调用，拿最终答案
#
# 要求：把上一步填好的 messages 再发一次（tools 照传），打印最终 content
# ------------------------------------------------------------
resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
print(resp.choices[0].message.content)
messages.append({"role": "assistant", "content": resp.choices[0].message.content})


# ============================================================
# 跑通后，把最终 messages 完整打印出来（这部分给你）
# ============================================================
print("\n" + "=" * 62)
print("这次对话最终由这些消息拼成：")
print("=" * 62)
for i, m in enumerate(messages):
    if m["role"] == "tool":
        print(f"[{i}] tool        tool_call_id={m.get('tool_call_id')}")
        print(f"                content={m['content']}")
    elif m.get("tool_calls"):
        names = ", ".join(t["function"]["name"] for t in m["tool_calls"])
        print(f"[{i}] assistant   (请求调用 {names})")
    else:
        print(f"[{i}] {m['role']:<11} {m['content']}")

print()
print("对一遍：应该是 5 条 —— user / assistant(2个tool_calls) / tool / tool / assistant")
print("如果你只有 4 条，或者 tool 只有 1 条，回去看 TODO 4 和 TODO 5。")
