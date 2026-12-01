# ReAct Agent from Scratch

不依赖 LangChain / LlamaIndex 等任何 Agent 框架，用 Python 从零实现的 ReAct Agent —— 包含 Function Calling、多步循环、上下文管理、异常容错，以及一套**可量化的提示词回归测试**。

这个仓库记录的是从「调一次 API」到「能跑多步任务的 Agent」的完整推演过程，每一步都有可运行的代码和可观察的输出。

---

## 为什么不用现成框架

用框架能更快搭出 demo，但会跳过三个关键问题：

1. 模型到底"要"了什么、以什么字段要的
2. 工具执行完，结果该以什么身份回填给模型
3. 模型什么时候该停、不停怎么办

这三个问题不解决，出问题时只能改提示词碰运气。本项目把它们逐个拆开，每个都写成能单独跑、能单独看的脚本。

---

## 目录结构

```
agent-learning/
├── data/
│   └── todo.txt                    # 样例任务数据
├── stage0/                         # 地基
│   ├── 01_hello_llm.py             # 最小 API 调用，看 usage 与返回结构
│   ├── 02_messages_are_memory.py   # messages 即记忆：8 token vs 42 token
│   ├── 03_syntax_four.py           # 类继承 / 装饰器 / 异常 / 解包 四练
│   └── 04_final_check.py           # 端到端：类 + 装饰器 + 单轮工具调用
├── stage1/                         # 工具调用与主循环
│   ├── 01_tool_calling.py          # Function Calling，一次返回 2 个并行 tool_calls
│   └── 02_agent_loop.py            # while 主循环 + 终止条件 + max_steps 兜底
└── stage2/                         # 思考隔离与效果评估
    ├── 01_thought_visible.py       # 思考可见时：最终答案泄漏
    ├── 02_prompt_hardening.py      # 回归测试：4 指标 × 5 次运行
    └── 03_thought_to_log.py        # 交付实现：Thought 只进日志
```

---

## 三个关键设计

### 1. 主循环与硬止损

循环只做三件事：问模型下一步 → 要工具就执行并回填 → 不要工具就退出。

```python
if not msg.tool_calls:          # 终止条件
    return msg.content
...
for step in range(1, max_steps + 1):   # max_steps 硬止损
```

`max_steps` 不是可选项。模型陷入重复调用时，没有它就会持续消耗额度。

### 2. 思考只进日志，不进 `messages`

ReAct 的 Thought 段如果作为 assistant 的 `content` 回填进 `messages`，会逐轮累积并最终泄漏到用户可见输出里。

本项目的处理不是"用提示词劝模型别说"，而是**在结构上让它不可能说**：每一轮回填时 `content` 恒为空串，思考写调试日志。

```
泄漏率  4/6  →  0/5
```

### 3. 可量化的效果评估

提示词改动是否"变好了"，不能靠感觉。`stage2/02` 是一把尺子：

| 指标 | 含义 | 目标 |
|---|---|---|
| 首轮意图说明率 | 第一步是否先讲清要干什么 | 5/5 |
| 最终答案泄漏率 | 用户可见输出是否被思考内容污染 | **0/5** |
| 历史思考残留 | assistant 的 `content` 是否恒为空串 | 0/5 |
| 工具重复调用 | 同工具同参数是否被调两次 | 0/5 |

另外记录一条方法论：**测量器不许清洗数据**。交付层负责洗掉标签，测量层必须看真实的脏数据 —— 否则测到的永远是"洗干净之后"的泄漏率，恒等于 0。

---

## 快速开始

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt

# 需要环境变量 DEEPSEEK_API_KEY
python stage1/02_agent_loop.py
python stage2/02_prompt_hardening.py
```

模型通过 OpenAI 兼容接口调用（`base_url=https://api.deepseek.com`，`model=deepseek-chat`），换其他兼容服务只需改两行。

---

## 一个真实的调试记录

跑 `stage2` 时出现过一次**假阴性**：模型行为其实已经正确，但判据还在找 `Thought:` 这个字符串，于是把说对了的判成没说。

如果按这个结论去改提示词，只会越改越糟。所以结论是：**模型行为对了、尺子错了的时候，先去修尺子。**
