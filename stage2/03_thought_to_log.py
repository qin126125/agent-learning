"""
第 5 步（收尾）：Thought 走日志，不进对话历史。

— 为什么是这个解法 —

前面 8 组实测说明：靠提示词同时拿到「不泄漏」和「有 Thought」做不到，
两条约束在挤同一个位置 —— content 字段。

所以别让它们争。把 Thought 从对话历史里摘出去：

    模型这轮说的话  ->  只写日志，不进 messages
    messages 里只留 ->  tool_calls + 工具返回结果

结果：
    泄漏    结构上不可能发生（历史里没这段文字，用户也就看不到）
    Thought 提示词可以放心要求，反正它不占历史、不污染后续轮次

— 要改的三处 —

1. 提示词：硬模板删掉，换成两条平白规则（模板越干净，遵守率越高）
2. 回填历史：assistant 那条的 content 写死成 ""，Thought 只进日志
3. 收尾：返回前用代码洗一遍标签，提示词是防线，代码是底线

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage2\\03_thought_to_log.py
"""

import json
import os
import re

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"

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

WEATHER = {"杭州": "小雨，11°C，北风 2 级", "北京": "晴，8°C", "广州": "多云，22°C"}


def get_weather(city: str) -> str:
    return WEATHER.get(city, f"没有 {city} 的数据")


TOOL_FUNCS = {"get_weather": get_weather}

# 改动 1：删掉硬模板。既然 Thought 只进日志，标签就没意义，
# 只要求"说人话"，不要求"叫 Thought"。
SYSTEM = """你是一个会调用工具的助手。

调用工具之前，先用一句话说明你要做什么、为什么。

当你已经能回答用户时，不要调用工具，直接输出最终答案。
"""

TASK = "对比一下杭州和北京现在的天气，哪个更适合出门？给出结论和穿衣建议。"

# 改动 3：兜底清洗，提示词是防线，代码是底线
_TAG_LINE = re.compile(r"^\s*(Thought|Action|Observation)\s*[:：]", re.MULTILINE)
_FINISH = re.compile(r"^\s*Finish\[(.*)\]\s*$", re.MULTILINE)


def clean_answer(text: str) -> str:
    text = _FINISH.sub(r"\1", text)
    lines = [ln for ln in text.splitlines() if not _TAG_LINE.match(ln)]
    return "\n".join(lines).strip()


def run_agent(task: str, max_steps: int = 6) -> dict:
    """跑一次完整对话。Thought 只进 trace，不进 messages。"""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task},
    ]
    trace = []

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        text = (msg.content or "").strip()

        if text:
            trace.append(f"[step {step}] {text}")

        if not msg.tool_calls:
            return {"answer": clean_answer(text), "trace": trace, "raw": text, "steps": step}

        # 改动 2：content 写空串 —— Thought 不进历史
        messages.append(
            {
                "role": "assistant",
                "content": "",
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
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            fn = TOOL_FUNCS.get(tc.function.name)
            result = fn(**args) if fn else f"错误：没有名为 {tc.function.name} 的工具"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return {"answer": "任务未在限定轮数内完成。", "trace": trace, "raw": "", "steps": max_steps}


if __name__ == "__main__":
    r = run_agent(TASK)

    print("=" * 62)
    print("日志区（只有这里能看到 Thought）")
    print("=" * 62)
    for line in r["trace"]:
        print("  " + line.replace("\n", "\n  "))

    print("\n" + "=" * 62)
    print(f"交付给用户的最终答案（共 {r['steps']} 轮）")
    print("=" * 62)
    print(r["answer"])

    # ——— 自检 ————————————————————————————————————————
    N = 5
    rows = []
    for _ in range(N):
        res = run_agent(TASK)
        rows.append({
            "thought": bool(res["trace"]),
            "leak": any(t in res["answer"] for t in ("Thought:", "Action:", "Finish[")),
        })

    th = sum(x["thought"] for x in rows)
    lk = sum(x["leak"] for x in rows)
    print("\n" + "=" * 62)
    print(f"  自检 {N} 次：首轮有说明 {th}/{N}   最终答案泄漏 {lk}/{N}")
    print("=" * 62)
