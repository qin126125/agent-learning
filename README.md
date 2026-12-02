# ReAct Agent from Scratch

不依赖 LangChain / LlamaIndex 等任何 Agent 框架，用 Python 从零实现的 ReAct Agent 学习仓库 —— 分阶段推进：Function Calling → 多步主循环 → 中间说明隔离 → 提示词重复运行评估 → 范式对照。

这个仓库记录的是从「调一次 API」到「能跑多步任务的 Agent」的推演过程，每一步都有可运行的代码和可观察的输出。它是一组**分阶段原型**，不是一个打包好的产品。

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
│   ├── 01_tool_calling.py          # Function Calling，单次响应返回 2 个 tool_calls
│   └── 02_agent_loop.py            # while 主循环 + 终止条件 + max_steps 兜底
├── stage2/                         # 中间说明隔离与效果评估
│   ├── 01_thought_visible.py       # 中间说明可见时：最终答案被污染
│   ├── 02_prompt_hardening.py      # 重复运行评估：4 指标 × 5 次
│   └── 03_thought_to_log.py        # 交付实现：Thought 只进日志
└── stage3/                         # 范式与评估工具
    ├── 01_plan_and_solve.py        # Plan-and-Solve：先出计划再逐步执行
    └── 02_repeat_eval.py           # 多组参数重复运行，输出一致率与 token 均值
```

---

## 三个关键设计

### 1. 主循环与硬止损

循环只做三件事：问模型下一步 → 要工具就执行并回填 → 不要工具就退出。

```python
if not msg.tool_calls:          # 停止条件
    return msg.content
...
for step in range(1, max_steps + 1):   # max_steps 硬止损
```

`max_steps` 不是可选项。模型陷入重复调用时，没有它就会持续消耗额度。

注意：`tool_calls` 为空只是**当前实现的停止条件**，不等于任务一定做对了 —— 模型可能提前回答、漏步骤、返回空内容。

### 2. 中间说明只进日志，不进 `messages`

ReAct 的 Thought 段如果作为 assistant 的 `content` 回填进 `messages`，会逐轮累积并最终混入用户可见输出。

本项目的处理不是"用提示词劝模型别说"，而是**让中间说明根本不进入历史**：每一轮回填时 `content` 恒为空串，思考写调试日志；交付前再对指定标签做一次清理。

```
指定标签检出次数   4/6  →  0/5     （小样本观察，非同条件基准对比）
```

这两处是互补的：不回填挡住"历史累积"这条路径，标签清理挡住"本轮输出直接带出去"这条路径。两者都没法覆盖无标签的隐性推理，所以不宣称"永不泄漏"。

### 3. 固定样例的重复运行评估

提示词改动是否"变好了"，不能靠感觉。`stage2/02` 是一把尺子：

| 指标 | 实际检测内容 | 目标 |
|---|---|---|
| 首轮是否有说明 | 第一步 assistant 的文本是否非空 | 5/5 |
| 指定标签检出 | 最终输出中是否含 `Thought:` / `Action:` / `Finish[` 等固定串 | **0/5** |
| 历史 content 是否为空 | 工具调用轮回填的 `content` 是否恒为空串 | 0/5 |
| 工具重复调用 | 同工具同参数是否被调两次 | 0/5 |

这是**固定样例、规则化、小样本**的评估原型，不是通用评测体系：指标名称只等于它实际检测的东西，判据不覆盖语义层面的隐性泄漏。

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
python stage3/02_repeat_eval.py
```

模型通过 OpenAI 兼容接口调用（`base_url=https://api.deepseek.com`，`model=deepseek-chat`），换其他兼容服务只需改两行。

工具目前全部为本地 Mock（固定字典返回），用来验证调用链路，不接真实数据源。换成真实 API 只需要替换函数体，`TOOLS` 描述和主循环不用动。

---

## 两个真实的调试记录

**假阴性：尺子错了，不是模型错了。** 跑 `stage2` 时出现过一次——模型行为其实已经正确，但判据还在找 `Thought:` 这个字符串，于是把说对了的判成没说。如果按这个结论去改提示词，只会越改越糟。结论：**模型行为对了、尺子错了的时候，先去修尺子。**

**`temperature=0` 不是稳定性开关。** 教材写"设为 0 以保证输出确定"，本地实测不成立：3 次运行仍出 2 种答案。真正的变量是任务本身欠定义——"最适合出门"没有判据时，晴天 8°C 和多云 22°C 两个答案都站得住。这时候调参数只是把随机性换个方向，得先补判据。`stage3/02_repeat_eval.py` 就是为这类对照写的。
