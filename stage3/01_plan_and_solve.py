"""
第 6 步：Plan-and-Solve —— 把 while 换成 for。

— 先看清一件事 —

你在 02_agent_loop.py 里写的那个循环，是 while：
    while 模型还要工具：干活
你不知道要几步，走一步看一步，靠 Observation 现改主意。这是 ReAct。

Plan-and-Solve 把同一个任务拆成两段：
    ① 先问模型：这活分几步？        -> 拿到一个 Python 列表（计划）
    ② for step in 计划：逐步执行     -> 步数在开工前就定了

while 和 for 的差别，就是这两个范式的全部差别。
一个是"边做边想"，一个是"想完再做"。

— 为什么它可能更贵 —

同一句任务（读 todo -> 查三城天气 -> 推荐），两种跑法实测：
    ReAct           3 次调用   1766 input token
    Plan-and-Solve  7 次调用   3675 input token     <- 约 2 倍
答案一模一样（都推广州）。多出来的钱买的是"全局视野"：
    计划一旦生成，后面每步都知道自己在第几步、前后是什么。
代价是计划是死的 —— 中途发现第 2 步错了，它不会回头改计划。

所以它不是"更先进"，是另一种取舍。选哪个看任务：
    路径确定、步骤能提前说清（写报告、多步计算、代码生成）-> Plan-and-Solve
    要探路、要试错、结果不可预判（搜资料、调 API、排障）    -> ReAct

— 你要填的三个空 —

都是你已经写过的逻辑，只是换了位置。填完直接跑，看输出对不对。

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage3\\01_plan_and_solve.py
"""

import ast
import json
import os
from pathlib import Path

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
MODEL = "deepseek-chat"

# 统计用。TODO ③ 会用到它。
COST = {"calls": 0, "tokens": 0}


# ==================== 工具（和 stage1 一样，直接复用） ====================
DATA_DIR = Path(__file__).parent.parent / "data"


def read_file(filename: str) -> str:
    """读 data 目录下的文本文件。"""
    target = (DATA_DIR / filename).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())):
        return "错误：只允许读取 data 目录下的文件"
    if not target.exists():
        return f"错误：文件不存在 {filename}"
    return target.read_text(encoding="utf-8").strip()


WEATHER = {
    "北京": "晴，8°C，西北风 3 级",
    "上海": "小雨，14°C，东风 2 级",
    "广州": "多云，22°C，南风 2 级",
    "深圳": "多云，24°C，南风 2 级",
}


def get_weather(city: str) -> str:
    """查询指定城市的实时天气。"""
    return WEATHER.get(city, f"没有 {city} 的天气数据")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取 data 目录下的文本文件。任务提到文件名时使用。",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "description": "文件名，例如 todo.txt"}},
                "required": ["filename"],
            },
        },
    },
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
    },
]
TOOL_FUNCS = {"read_file": read_file, "get_weather": get_weather}


# ==================== 阶段一：规划 ====================
# 规划提示词的关键不是"请好好拆解"，是**把输出格式锁死**。
# 你要的是能被 ast.literal_eval 吃下去的东西，不是一段漂亮的中文。
PLANNER_PROMPT = """你是任务规划专家。把下面这个任务拆成 3~5 个按顺序执行的步骤。
每个步骤一句话，必须可独立执行，且只能依赖前面步骤的结果。

只输出一个 Python 列表，用 ```python 包裹，不要任何解释：

```python
["步骤1", "步骤2", "步骤3"]
```

任务：{task}
"""


def plan(task: str) -> list[str]:
    """问模型要一个计划，返回步骤列表。"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PLANNER_PROMPT.format(task=task)}],
    )
    COST["calls"] += 1
    COST["tokens"] += resp.usage.prompt_tokens + resp.usage.completion_tokens
    # TODO ③：在这里累加调用次数和 input token
    #   提示：resp.usage.prompt_tokens

    text = resp.choices[0].message.content or ""
    print("--- 计划原文 ---")
    print(text)

    # TODO ①：从 text 里取出 ```python 和 ``` 之间那段，转成真正的 list
    #   提示：text.split("```python")[1].split("```")[0] 拿到字符串
    #        ast.literal_eval 把它变成 list
    #        最后用 isinstance 确认拿到的是 list，不是别的
    try:
        plan_str = text.split("```python")[1].split("```")[0]
        plan = ast.literal_eval(plan_str)
        return plan if isinstance(plan, list) else []
    except Exception as e:
        print(f"错误：{e}")
        return []


# ==================== 阶段二：执行 ====================
# 执行提示词跟规划提示词完全是两套。规划要"拆开"，执行要"收窄"：
# 每次只让模型看见当前这一步，防止它越界把后面的活一起干了。
STEP_PROMPT = """你正在执行一个多步任务。

原始任务：{task}

完整计划：
{plan}

已完成的步骤和结果：
{history}

现在只做这一步：{current_step}

只输出这一步的结果，不要解释过程。需要外部信息就调用工具。"""


def run_step(task, plan_steps, history, step, max_calls=3):
    """执行一步。这一步内部可以调工具，最多 max_calls 轮。

    注意：这是"每步一个小 ReAct"。所以 Plan-and-Solve 不是跟 ReAct 互斥，
    而是把 ReAct 塞进了 for 循环的循环体里 —— 上层有规划，下层有试错。
    """
    messages = [
        {"role": "system", "content": "你是执行助手，只专注于当前这一步，不要越界做后面的事。"},
        {
            "role": "user",
            "content": STEP_PROMPT.format(
                task=task,
                plan="\n".join(f"{i + 1}. {s}" for i, s in enumerate(plan_steps)),
                history=history or "（这是第一步）",
                current_step=step,
            ),
        },
    ]

    last = ""
    for _ in range(max_calls):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        COST["calls"] += 1
        COST["tokens"] += resp.usage.prompt_tokens + resp.usage.completion_tokens
        # TODO ③：同样在这里累加
        msg = resp.choices[0].message

        # 它不再要工具了，说明这一步有结论了
        if not msg.tool_calls:
            return (msg.content or "").strip()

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
            last = result
            print(f"    [工具] {tc.function.name}({args}) -> {result[:60]}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return last or "（这一步没产出结果）"


# ==================== 组装 ====================
TASK = "读一下 todo.txt，看看我想去哪些城市，查一下这些城市现在的天气，然后推荐一个最适合今天出门的，说明理由。"


def run(task):
    print("任务：" + task)

    # 阶段一
    steps = plan(task)
    if not steps:
        print("\n计划为空，终止。先修好 TODO ① 再跑。")
        return []

    print(f"\n计划 {len(steps)} 步：")
    for i, s in enumerate(steps, 1):
        print(f"  {i}. {s}")

    # 阶段二
    history = ""
    final = ""
    for i, step in enumerate(steps, 1):
        print(f"\n>>> 执行第 {i}/{len(steps)} 步：{step}")
        out = run_step(task, steps, history, step)
        print(f"    结果：{out[:150]}")
        history += f"步骤{i+1}: {step}\n{out}"
        final = out
        # TODO ②：把这一步的"步骤 + 结果"拼进 history，并把 final 换成这一步的结果
        #   提示：history 必须让下一步能看见前面所有步骤干出了什么，格式你自己定

    return final


if __name__ == "__main__":
    print("=" * 62)
    answer = run(TASK)

    print("\n" + "=" * 62)
    print("最终答案：")
    print(answer)
    print("=" * 62)
    print("对照数字：同一个任务，stage1/02 的 ReAct 是 3 次调用 / 1766 input token。")
    print("Plan-and-Solve 是几次、多少 token？跑完把数贴出来。")
    print(COST)
