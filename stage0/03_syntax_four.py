"""
阶段 0 · 语法四练（11-30）

目标不是学语法，是把 agent 代码里最常露怯的四块补上。
每一练都对应你昨天写过的某一行：

    ① 类        <- class Tool        （smolagents 的 Tool 就长这样）
    ② 装饰器    <- @tool 注册         （把函数登记成工具，不写一行登记代码）
    ③ 异常      <- try/except        （工具炸了，agent 不能跟着死）
    ④ **kwargs  <- TOOL_FUNCS[name](**args)   （那一行到底在干什么）

跑法（在 agent-learning 目录下）：
    .venv\\Scripts\\python.exe stage0\\03_syntax_four.py

现在跑，过不了几分。这不是报错，是判卷老师在等你交卷。
把四个 TODO 填掉，再跑，直到满分。
"""
import json
import time
from functools import wraps

PASS = "[OK]"
FAIL = "[--]"
_results = []


def check(label, fn):
    """跑一条判据。单条挂了不影响其他条。"""
    try:
        ok, detail = fn()
    except NotImplementedError as e:
        ok, detail = False, str(e)
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    _results.append(ok)
    line = f"  {PASS if ok else FAIL}  {label}"
    if detail:
        line += f"   -> {detail}"
    print(line)


# ==========================================================================
# 练 ①：基类 + 两个子类
#
# 为什么 agent 代码里非要有基类？
# 因为工具会越来越多。没有基类，每个工具是散装函数，你得另外维护一张
# 说明书字典，两边还容易对不上（改了参数忘了改说明书）。
# 有了基类，一个工具 = 一个对象，名字/描述/参数/执行四样捆在一起，
# 走到哪都带着自己的说明书。smolagents 的 Tool 类就是这个思路。
#
# 基类的 run 什么都不干，只抛 NotImplementedError。
# 这是故意的：子类忘了实现，一调用就当场报错，而不是悄悄返回 None。
# ==========================================================================

class Tool:
    name: str = ""
    description: str = ""
    parameters: dict = {}

    def run(self, **kwargs) -> str:
        raise NotImplementedError(f"{type(self).__name__} 没有实现 run()")


class WeatherTool(Tool):
    """这一份是范本，照着它写下一个。"""

    name = "get_weather"
    description = "查询指定城市的天气"
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "城市名"}},
        "required": ["city"],
    }

    def run(self, **kwargs) -> str:
        data = {"北京": "晴，8°C", "上海": "小雨，14°C", "广州": "多云，22°C"}
        city = kwargs.get("city", "")
        return data.get(city, f"没有 {city} 的天气数据")


class CalculatorTool(Tool):
    name = "calculate"
    description = "对两个数做四则运算"
    parameters = {
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "第一个数"},
            "b": {"type": "number", "description": "第二个数"},
            "op": {"type": "string", "description": "add / sub / mul / div"},
        },
        "required": ["a", "b", "op"],
    }

    def run(self, **kwargs) -> str:
        a = kwargs.get("a")
        b = kwargs.get("b")
        op = kwargs.get("op")
        if a is None or b is None or op is None:
            return "错误：缺少参数"
        a = float(a)
        b = float(b)
        op = str(op)
        if op == "add":
            return str(a + b)
        elif op == "sub":
            return str(a - b)
        elif op == "mul":
            return str(a * b)
        elif op == "div":
            if b == 0:
                return "错误：除数不能为 0"
            return str(a / b)
        else:
            return f"错误：不支持的运算 {op}"
        # TODO ①
        # 从 kwargs 里取出 a、b、op，算出结果，返回【字符串】。
        # 要求：
        #   - op 是 "add"/"sub"/"mul"/"div"
        #   - 除以 0 时返回 "错误：除数不能为 0"，不许抛异常
        #   - op 认不出来时返回 "错误：不支持的运算 xxx"
        # 提示：kwargs.get("a") 拿到的是模型给的数字，可能是 int 也可能是 float。


# 这两行合起来，就是「工具集」的全部。
# 有了它，agent 主循环里就不需要写 if name == "get_weather" 这种烂代码。
TOOLS = [WeatherTool(), CalculatorTool()]
TOOL_MAP = {t.name: t for t in TOOLS}


# ==========================================================================
# 练 ②：手写 @timer
#
# 装饰器不是魔法，就是「一个吃函数、吐函数的函数」。
#   timer(f) 返回一个新函数 wrapper，wrapper 里先记时间、再调 f、再算差。
#   @timer 只是 func = timer(func) 的写法糖。
#
# 三个必须写对的点：
#   1. wrapper 必须 *args, **kwargs 原样转发 —— 否则你的函数一旦有参数就废
#   2. 必须 return func(...) 的结果 —— 否则调用方拿到 None（你昨天卡过这个）
#   3. 必须 @wraps(func) —— 否则 slow_add.__name__ 会变成 "wrapper"
# ==========================================================================

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        results = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"[timer] {func.__name__} 耗时 {end - start} s")
        return results
    return wrapper
        # TODO ②
        # 1) 记开始时间：用 time.perf_counter()，别用 time.time()
        # 2) 调 func(*args, **kwargs)，把结果存下来
        # 3) 算耗时，打印一行：[timer] 函数名 耗时 12.3 ms
        # 4) 把结果 return 出去



@timer
def slow_add(a, b):
    time.sleep(0.2)
    return a + b


# ==========================================================================
# 练 ③：制造 json.loads 失败，用 try/except 接住
#
# 这是 agent 的命门。模型的 tool_calls.arguments 是一段【字符串】，
# 你得 json.loads 它才能变成参数。而模型偶尔会给你：
#   - 尾逗号 {"a": 1,}
#   - 单引号 {'a': 1}      ← 这是 Python 的写法，不是 JSON
#   - 截断   {"a": "北
# 这时候如果你不接住，整个 agent 进程就死了。
# 正确做法：把异常转成一段文字，回填给模型，让它自己改。
#
# 注意：json.JSONDecodeError 是 ValueError 的子类。
# 所以 except ValueError 能接住它，except Exception 当然也能 —— 但那是
# 捕鱼用大网，连你手滑打错的 TypeError 一起吞了，调试时找不着北。
# ==========================================================================

BAD_JSON = [
    '{"city": "北京"}',   # 合法，对照组
    '{"city": "北京",}',  # 尾逗号
    "{'city': '北京'}",   # 单引号
    '{"city": "北',       # 截断
    "",                   # 空串
]


def safe_parse(raw: str) -> dict:
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {"ok": False, "error": "解析结果不是 dict"}
        return {"ok": True, "data": data}
    except json.JSONDecodeError as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    # TODO ③
    # 返回结构固定两种，不许有第三种：
    #     成功  {"ok": True,  "data": <解析出来的 dict>}
    #     失败  {"ok": False, "error": "<异常类型名>: <异常信息>"}
    # 硬要求：任何输入都不许让异常逃出这个函数。
    # 提示：type(e).__name__ 能拿到 "JSONDecodeError" 这个字符串。

# ==========================================================================
# 练 ④：**kwargs 的两种用法
#
# 记住一句话：** 是「打散」，出现在两个完全相反的位置。
#   函数定义时  def f(**kw)        -> 把散装关键字参数【收】成一个 dict
#   函数调用时  f(**{"a": 1})      -> 把 dict 【拆】成散装关键字参数
# 所以 TOOL_FUNCS[name](**args) 的意思是：
#   args 是个 dict，** 把它拆开，正好对上一个一个的参数名。
# 少了这个 **，就是 f(args)，参数名对不上，报 TypeError。
# ==========================================================================

def build_query(base: str, **params) -> str:
    if not params:
        return base
    return base + "?" + str("&".join(f"{k}={v}" for k, v in params.items()))

    # TODO ④
    # build_query("https://x.com/s", q="agent", page=2)
    #   -> "https://x.com/s?q=agent&page=2"
    # 要求：
    #   - params 是 dict，自己拼成 a=1&b=2 的形式，值一律 str() 一下
    #   - 一个参数都没有时，返回 base 本身，不要多一个 "?"
    # 提示： "&".join(f"{k}={v}" for k, v in params.items())


# ==========================================================================
# 判卷
# ==========================================================================

def main():
    print("\n" + "=" * 66)
    print("阶段 0 · 语法四练 · 判卷")
    print("=" * 66)

    # ---- ① ----
    print("\n[练 ①] Tool 基类 + 子类")

    def c1_1():
        t = CalculatorTool()
        ok = isinstance(t, Tool)
        return ok, "" if ok else "CalculatorTool 没有继承 Tool"

    def c1_2():
        out = str(CalculatorTool().run(a=3, b=4, op="add"))
        return float(out) == 7, f"3 add 4 得到 {out!r}，应为 7"

    def c1_3():
        out = CalculatorTool().run(a=1, b=0, op="div")
        ok = isinstance(out, str) and "错误" in out
        return ok, "" if ok else f"除以 0 返回 {out!r}，应返回一句错误文字且不崩"

    def c1_4():
        out = str(CalculatorTool().run(a=2, b=3, op="mul"))
        return float(out) == 6, f"2 mul 3 得到 {out!r}，应为 6"

    def c1_5():
        out = TOOL_MAP["get_weather"].run(**{"city": "广州"})
        ok = "22" in out
        return ok, "" if ok else f"查表分发失败，得到 {out!r}"

    check("继承关系成立（isinstance）", c1_1)
    check("add 算得对", c1_2)
    check("除以 0 不崩，返回错误文字", c1_3)
    check("mul 算得对", c1_4)
    check("TOOL_MAP 按名字分发能用", c1_5)

    # ---- ② ----
    print("\n[练 ②] @timer")

    def c2_1():
        out = slow_add(1, 2)
        return out == 3, f"slow_add(1,2) 得到 {out!r}，应为 3（是不是忘了 return？）"

    def c2_2():
        ok = slow_add.__name__ == "slow_add"
        return ok, "" if ok else f"函数名被抹成了 {slow_add.__name__!r}，少了 @wraps"

    def c2_3():
        t0 = time.perf_counter()
        slow_add(1, 2)
        dt = time.perf_counter() - t0
        ok = dt >= 0.18
        return ok, "" if ok else f"耗时 {dt:.3f}s 不合理，sleep(0.2) 至少该跑 0.2s"

    check("返回值正常（没被 wrapper 吞掉）", c2_1)
    check("@wraps 保住了函数名", c2_2)
    check("装饰器没有改变函数行为", c2_3)

    # ---- ③ ----
    print("\n[练 ③] json.loads 容错")

    def c3_1():
        r = safe_parse(BAD_JSON[0])
        ok = r.get("ok") is True and r.get("data") == {"city": "北京"}
        return ok, "" if ok else f"合法 JSON 解析失败，得到 {r!r}"

    def c3_bad(i):
        def fn():
            r = safe_parse(BAD_JSON[i])
            if r.get("ok") is not False:
                return False, f"{BAD_JSON[i]!r} 应该失败，却返回 {r!r}"
            if "JSONDecodeError" not in str(r.get("error", "")):
                return False, f"error 里没有异常类型名，得到 {r.get('error')!r}"
            return True, ""
        return fn

    check("合法 JSON 能解析", c3_1)
    check("尾逗号被接住", c3_bad(1))
    check("单引号被接住", c3_bad(2))
    check("截断的 JSON 被接住", c3_bad(3))

    # ---- ④ ----
    print("\n[练 ④] **kwargs")

    def c4_1():
        out = build_query("u", a=1, b=2)
        return out == "u?a=1&b=2", f"得到 {out!r}"

    def c4_2():
        out = build_query("u", **{"a": 1, "b": 2})
        return out == "u?a=1&b=2", f"展开调用得到 {out!r}"

    def c4_3():
        out = build_query("u")
        return out == "u", f"无参数时得到 {out!r}，应原样返回 base"

    check("关键字参数直接传", c4_1)
        # 上面这行和下一行结果必须一样，这就是 ** 的全部意义
    check("dict 展开后传入", c4_2)
    check("边界：一个参数都没有", c4_3)

    # ---- 汇总 ----
    total = len(_results)
    got = sum(_results)
    print("\n" + "-" * 66)
    print(f"  得分：{got}/{total}")
    if got < total:
        print("  还没交卷。往上翻 [--] 那几行，它写清了错在哪。")
    else:
        print("  全过。这四块以后就是你的了。")
        print("  下一步：写 stage0/04_final_check.py —— 不看这个文件，")
        print("  自己从空文件写一遍「带装饰器的类 + 一次 API 调用 + try/except 包住」的 40 行脚本。")
    print("-" * 66 + "\n")


if __name__ == "__main__":
    main()
