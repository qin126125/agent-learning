##从空文件写一遍「带装饰器的类 + 一次 API 调用 + try/except 包住」的 40 行脚本。
import functools
import json
import os
import time

from openai import OpenAI
def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        results = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} 消耗 {float(end - start):.7f} 秒.") #保留7位小数
        return results
    return wrapper
class Tool:
    name:str = ""
    description:str = ""
    parameters:dict = {}
    def run(self, **kwargs) -> str:
        raise NotImplementedError(f"{type(self).__name__} 没有实现 run()")
class GetTimeTool(Tool):
    name = "get_time"
    description = "Get the current time"
    parameters = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名"
            }
        },
        "required": ["city"]
    }
    @timer
    def run(self, city: str) -> str:
        date = {"北京": "2023-04-01 12:00:00", "上海": "2023-04-01 13:00:00", "广州": "2023-04-01 14:00:00"}
        if not city:
            return f"错误：缺少参数 city。请传入城市名，可选：{'、'.join(date)}"
        if city not in date:
            return f"错误：没有「{city}」的时间数据。可选城市：{'、'.join(date)}"
        return date[city]
#调用大模型api，获取时间
API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    raise SystemExit("没找到 DEEPSEEK_API_KEY，先设好环境变量再跑。")

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"


# ---- 1. 说明书：模型看不到你的代码，只能看到这三样 ----
TOOL = GetTimeTool()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL.name,
            "description": TOOL.description,
            "parameters": TOOL.parameters,
        },
    }
]

messages = [
    {"role": "system", "content": "需要实时信息时先调用工具，不要凭空猜。"},
    {"role": "user", "content": "北京现在几点了？"},
]

try:
    # ---- 2. 第一次调用：看它要不要工具 ----
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    msg = resp.choices[0].message

    if not msg.tool_calls:
        print(f"[它没要工具] {msg.content}")
    else:
        print(f"[它要工具] {[tc.function.name for tc in msg.tool_calls]}")

        # 这一步漏了，下一轮它不知道自己刚要过工具，会一直重复要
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

        # ---- 3. 真正干活的是你的代码 ----
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = TOOL.run(**args)
            print(f"[执行] {TOOL.name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        # ---- 4. 结果回填后再问一次 ----
        final = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        print(f"[最终回答] {final.choices[0].message.content}")

except Exception as e:
    print(f"调用失败：{type(e).__name__}: {e}")




