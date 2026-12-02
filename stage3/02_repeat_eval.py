"""
第 7 步（这是把尺子，不是新知识点）：同一份代码，跑 N 次，看答案稳不稳。

— 为什么突然插这个 —

20:38，你报告：7 次调用、4119 token、推荐北京。
我在同一台机器、同一份代码、同一个模型上跑：7 次调用、4403 token、推荐广州。

同代码、同模型、同任务，答案不一样。这就有大问题了 ——
一个不可复现的系统，你没法评估它；没法评估，就没法优化。
你说"我改了这个提示词效果更好了"，凭什么？

于是做了对照实验。第一轮每组 3 次：

    默认温度 + 任务无判据     广州 / 广州 / 北京
    temperature=0 + 无判据    北京 / 北京 / 广州      <- 加了确定性参数，反而偏得更厉害
    temperature=0 + 有判据    广州 / 广州 / 广州      <- 唯一 3/3 稳的一组

看着挺干净。但我又把无判据组补跑了几轮，越跑越难看（累计 15 次）：

    无判据     广州 10 / 15    <- 大约每三次错一次
    有判据      广州  8 / 8     <- 目前一次没错过

中间有个插曲，是这套东西里最值得记住的一课：
某一次我跑无判据组，连中 3 个广州，3/3 全绿，跟有判据组一模一样。
再追加 6 次，北京又冒出来 2 次。
**单次正确率 67% 的时候，连续 3 次都对概率是 30%** —— 你随手抽 3 次，
有三成机会得出跟真相相反的结论，然后心安理得地去改一个没毛病的提示词。

两句话结论：

    1. temperature=0 不是稳定性的开关。教材说"设为 0 以保证确定性"，实测不成立。
    2. 真正的变量是判据。"最适合今天出门"根本没定义 ——
       晴天 8°C 算适合，还是多云 22°C 算适合？两个答案都站得住，
       模型只是在这两个都合理的地方来回倒。你不能怪它。

所以「推荐北京」不是模型的错误，是**任务欠定义**。
你没办法调试一个没有正确答案的任务。先给判据，再谈优化。

— 这个脚本干什么 —

把上面那三组实验变成一条命令能重跑的东西。
以后每改一次提示词、每换一次模型，先跑它，看一致率有没有变。
没有这个，你后面所有「优化」都是手感，不是工程。

判分规则很粗：抓答案里第一个出现的城市名。
粗，但**写死、可复现**。判分规则自己会漂，那才是真的没法比。

跑法：
    .venv\\Scripts\\python.exe stage3\\02_repeat_eval.py
    .venv\\Scripts\\python.exe stage3\\02_repeat_eval.py 5
"""

import contextlib
import importlib.util
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
CITY = re.compile(r"北京|上海|广州")


def load_agent():
    """把 01_plan_and_solve.py 当模块加载。它带 __main__ 保护，import 不会自己跑。"""
    spec = importlib.util.spec_from_file_location("pas", HERE / "01_plan_and_solve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TASKS = {
    "A 无判据（你原来的任务）": "读一下 todo.txt，看看我想去哪些城市，查一下这些城市现在的天气，然后推荐一个最适合今天出门的，说明理由。",
    "B 有判据（写明什么算「最适合」）": (
        "读 todo.txt 看我想去哪几个城市，查这些城市现在的天气，推荐一个最适合今天出门的。"
        "判据：气温 18~26°C 且无降水优先；不满足时选气温最高的。必须按这个判据给结论。"
    ),
}


def evaluate(mod, task, n):
    """跑 n 次，返回 [(城市, 调用次数, token), ...]。"""
    rows = []
    for _ in range(n):
        mod.COST["calls"] = 0
        mod.COST["tokens"] = 0
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            answer = mod.run(task) or ""
        m = CITY.search(answer)
        rows.append((m.group(0) if m else "?", mod.COST["calls"], mod.COST["tokens"]))
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    mod = load_agent()

    print(f"每组跑 {n} 次，同一份代码、同一个模型\n")

    for name, task in TASKS.items():
        print("=" * 62)
        print(name)
        print("=" * 62)
        rows = evaluate(mod, task, n)

        for i, (city, calls, tok) in enumerate(rows, 1):
            print(f"  第 {i} 次：{city:<4} {calls} 次调用  {tok} token")

        cities = [r[0] for r in rows]
        top = max(set(cities), key=cities.count)
        hit = cities.count(top)
        avg_tok = sum(r[2] for r in rows) // n
        print(f"  -> 一致率 {hit}/{n}（多数答案：{top}）  平均 {avg_tok} token\n")

    print("=" * 62)
    print("看什么：")
    print("  A 组一致率低于 B 组 -> 差别来自判据，不是来自模型。")
    print("  两组都低 -> 问题在计划/历史传递，回头打印 messages 看。")
    print("  N 小于 10 时只当提示，不当结论：67% 的正确率跑 3 次，三成全绿。")
    print("=" * 62)
