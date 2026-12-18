# QuakeCoord

地震应急多智能体协同仿真系统（Dynamic Multi-Agent Coordination for Earthquake Emergency Response）。

面向资源受限、道路阻断、医院容量变化等动态灾情，模拟救援、医疗、交通和后勤角色之间的跨任务协作。提供可交互的调度 Dashboard、可重复的模拟器、结构化通信及多策略评测入口。

本项目是研究与学习用途的仿真系统，不接入真实应急调度或真实伤员数据。

## 功能

- **场景模拟**：道路网络、救援事故、资源、医院、避难所及动态事件；支持固定种子、JSON 场景和逐 tick 模拟。
- **专业角色协作**：Coordinator、Rescue、Medical、Traffic、Logistics 分别维护局部观测、角色权限和工具。
- **资源协商与动态重规划**：基于任务依赖、资源竞争与路线变化进行分配和调整，支持集中协调及共享黑板。
- **交互式可视化**：在 Dashboard 中选择场景、查看道路与资源、单步模拟、触发余震、回看历史及导出运行轨迹。
- **可重复评测**：提供规则基线、单 LLM 规划器、基础与完整多 Agent 策略、100 个冻结场景、消融和故障恢复评测。

当前 Dashboard 和多 Agent 角色策略可完全离线运行，使用确定性规划与协调策略；单 Agent 基线支持通过模型 API 实时规划。不能把离线角色策略的结果当成真实多 LLM 对话评测。

## 快速开始

需要 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

```bash
git clone https://github.com/threeonetree/quakecoord-demo.git
cd quakecoord-demo
uv sync --locked --extra ui
uv run quakecoord --version
uv run quakecoord-dashboard
```

打开终端显示的本地 Streamlit 地址（通常为 http://localhost:8501）。

Dashboard 不需要 API Key。在侧栏选择场景及协调策略，启动模拟，查看城市道路、资源状态、事故、任务依赖和消息；可以逐步推进或运行至结束。

也可以直接启动：

```bash
uv run streamlit run frontend/app.py
```

## 命令行演示

用固定动作回放一个示例场景：

```bash
uv run quakecoord run --scenario examples/rescue_transport.json --actions examples/rescue_transport_actions.json --output outputs/demo
uv run quakecoord replay outputs/demo
```

生成的输出包含输入场景、逐 tick 动作和事件、最终状态及指标，回放入口会验证可重复性。再次运行请使用不同输出目录。

## 架构

```mermaid
flowchart TD
  A[Scenario / Dynamic events] --> B[Earthquake simulator]
  B --> C[Role-specific observations]
  C --> D[Rescue · Medical · Traffic · Logistics]
  D <--> E[Structured messages / Blackboard]
  E <--> F[Coordinator]
  E --> G[Allocation · Negotiation · Replanning]
  G --> H[Permission gateway / Dispatcher]
  H --> B
  B --> I[Metrics · Replay · Dashboard]
```

| 模块 | 责任 |
| --- | --- |
| Simulator | 状态推进、资源与路线、动作校验和动态事件 |
| Agents | 角色策略、局部观测及可选单 LLM 规划器 |
| Coordination | 消息协议、任务依赖、共享黑板、协商与重规划 |
| Tools | 角色工具、规划、路由和资源权限校验 |
| Evaluation | 基准场景、策略对照、聚合统计及故障恢复 |

## 评测

无需模型 API 的 100 场景对照（四种难度各 25 个）：

```bash
uv run quakecoord benchmark --manifest benchmark/phase8.json --system phase8-offline --output outputs/benchmark
```

运行五种多 Agent 消融设置：

```bash
uv run quakecoord benchmark --manifest benchmark/phase8.json --system phase9-offline --output outputs/ablation
```

故障恢复矩阵：

```bash
uv run quakecoord robustness --manifest benchmark/phase8.json --output outputs/robustness
```

输出包含 JSON/CSV 指标及运行证据。离线指标包括救援率、模拟伤亡率、响应时间、资源利用率及通信开销。可在相同场景下比较不同策略；多 Agent 协作不保证在所有指标上均优于规则或单 Agent。

### 可选：单 LLM 基线

复制 [.env.example](.env.example) 为本地 .env，配置有工具调用能力的模型及 API Key。

```bash
uv sync --locked --extra llm
uv run --env-file .env quakecoord benchmark --manifest benchmark/smoke.json --system single-llm --output outputs/live-smoke
```

该命令会调用模型并可能消耗额度。服务鉴权、限流、预算耗尽等失败会在结果中标记，不自动伪装成成功的规则运行。不要提交真实 API Key。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `src/quakecoord/simulator/` | 场景、事件、状态、动作及回放 |
| `src/quakecoord/agents/` | 专业角色与单 LLM 基线 |
| `src/quakecoord/coordination/` | 消息、协商、黑板、规划 |
| `src/quakecoord/tools/` | 结构化工具与权限控制 |
| `src/quakecoord/workflows/` | 多 Agent 工作流与策略 |
| `src/quakecoord/evaluation/` | 指标与实验运行器 |
| `frontend/`、`src/quakecoord/frontend/` | Streamlit Dashboard |
| `benchmark/`、`scenarios/`、`examples/` | 基准、仿真场景和示例 |
| `tests/` | 自动化测试 |

## 自动化测试

```bash
uv sync --locked --extra ui
uv run pytest
uv run ruff check .
```

核心仿真和测试无需真实模型 Key。
