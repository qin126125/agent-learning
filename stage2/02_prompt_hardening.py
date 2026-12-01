"""
第 5 步（下）：提示词回归测试（log-only 架构版）。

— 这个文件是干什么的 —

它不是交付物，是**尺子**。

交付实现在 03_thought_to_log.py。这个文件只负责一件事：
同一段提示词跑 5 次，用四个指标量一量，看稳不稳。

— 为什么判据改了 —

旧判据「首轮是否出现 Thought: 字样」已经不适用了：
提示词不再要求 Thought 标签（既然思考只进日志，标签没有意义），
模型现在说的是「我先同时查询两地的天气」这种人话。
还去找 "Thought" 这两个字，就会把说对了的判成没说 —— 假阴性。

新判据量的是行为，不是标签。

— 四个指标 —

    首轮有说明      5 / 5    模型第一步先讲清楚要干什么
    最终答案泄漏    0 / 5    硬指标，用户可见的污染，一分不能有
    历史残留思考    0 / 5    结构保证：assistant 的 content 必须是空串
    重复调用工具    0 / 5    同一工具+同一参数不许调两次

第三个指标是这套架构的核心。Thought 不进 messages，
所以「泄漏」在结构上就不可能发生 —— 但前提是每一轮回填时
content 真的写成了空串。这个指标就是盯着这件事。

— 一条硬规矩 —

**测量器不许清洗数据。**

03 是交付，要在返回前把标签洗掉；
02 是测量，洗了就等于把体温计放进温水里——
测到的永远是「洗干净之后」的泄漏率，恒等于 0，你什么都不知道。

测量看真实，交付保干净。

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage2\\02_prompt_hardening.py
"""

import json
import os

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

TASK = "对比一下杭州和北京现在的天气，哪个更适合出门？给出结论和穿衣建议。"

# 当前版本：log-only 架构（和 03 保持一致）
SYSTEM_REACT = """你是一个会调用工具的助手。

调用工具之前，先用一句话说明你要做什么、为什么。

当你已经能回答用户时，不要调用工具，直接输出最终答案。
"""

LEAK_TAGS = ("Thought:", "Action:", "Finish[")


def run_once(max_steps: int = 4) -> dict:
    """跑一次完整对话，返回四项观测结果。"""
    messages = [
        {"role": "system", "content": SYSTEM_REACT},
        {"role": "user", "content": TASK},
    ]
    calls = []
    first_said = ""
    answer = ""

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        text = (msg.content or "").strip()

        # 指标 1：首轮有没有先说明要干什么
        if step == 1:
            first_said = text

        if not msg.tool_calls:
            answer = text
            break

        # 回填历史：content 写空串 —— Thought 不进历史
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
            calls.append((tc.function.name, args.get("city")))
            fn = TOOL_FUNCS.get(tc.function.name)
            result = fn(**args) if fn else f"错误：没有名为 {tc.function.name} 的工具"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    # 指标 3：历史里有没有残留思考文本
    history_dirty = any(
        m["role"] == "assistant" and (m.get("content") or "").strip() for m in messages
    )

    return {
        "first_said": first_said,
        "leak": any(tag in answer for tag in LEAK_TAGS),
        "history_dirty": history_dirty,
        "dup": len(calls) != len(set(calls)),
        "steps": step,
    }


if __name__ == "__main__":
    ROUNDS = 5
    rows = []
    for i in range(ROUNDS):
        r = run_once()
        rows.append(r)
        said = (r["first_said"][:18] + "…") if len(r["first_said"]) > 18 else r["first_said"]
        said = said or "（什么都没说）"
        print(
            f"第 {i + 1} 次 | 轮数 {r['steps']} | 首轮说明：{said} "
            f"| 泄漏:{'是' if r['leak'] else '否'} "
            f"| 历史:{'脏' if r['history_dirty'] else '净'}"
        )

    said_ok = sum(bool(r["first_said"]) for r in rows)
    leak_cnt = sum(r["leak"] for r in rows)
    dirty_cnt = sum(r["history_dirty"] for r in rows)
    dup_cnt = sum(r["dup"] for r in rows)

    print(f"\n{'=' * 56}")
    print(f"  首轮有说明        {said_ok} / {ROUNDS}     需 {ROUNDS} / {ROUNDS}")
    print(f"  最终答案泄漏      {leak_cnt} / {ROUNDS}     需 0 / {ROUNDS}   ← 硬指标")
    print(f"  历史残留思考      {dirty_cnt} / {ROUNDS}     需 0 / {ROUNDS}   ← 结构保证")
    print(f"  重复调用同一工具  {dup_cnt} / {ROUNDS}     需 0 / {ROUNDS}")
    print("=" * 56)

    if said_ok == ROUNDS and leak_cnt == 0 and dirty_cnt == 0 and dup_cnt == 0:
        print("  四项全过。这套提示词 + 回填方式可以进 03 的交付版本。")
    else:
        print("  还没过。先看是哪一项 —— 不要急着加长提示词。")
    print()
