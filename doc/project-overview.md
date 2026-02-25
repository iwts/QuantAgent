# QuantAgent 项目介绍文档

## 1. 项目背景

QuantAgent 是一个**基于多智能体 LLM（大语言模型）的高频交易分析系统**，源自论文：

> *QuantAgent: Price-Driven Multi-Agent LLMs for High-Frequency Trading*
> arXiv:2509.09995

系统核心思路：使用 LangChain / LangGraph 框架编排 4 个 AI Agent（指标分析、形态识别、趋势分析、综合决策），串行协作完成从数据获取到交易决策（LONG / SHORT）的全流程。

---

## 2. 系统架构

### 2.1 整体流水线

```
数据获取 (yfinance)
    │
    ▼
┌─────────────────────┐
│  Indicator Agent     │  计算 RSI、MACD、Stochastic、ROC、Williams %R
│  (技术指标分析)       │  LLM 解读指标数值，生成指标报告
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Pattern Agent       │  生成 K 线图（mplfinance）
│  (K 线形态识别)       │  LLM 视觉分析，识别 16 种经典形态
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Trend Agent         │  生成趋势线图（线性回归 + 斜率优化）
│  (趋势线分析)         │  LLM 视觉分析，判断支撑/阻力/趋势方向
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Decision Agent      │  综合三份报告
│  (综合决策)           │  输出 LONG 或 SHORT（禁止 HOLD）
└─────────┬───────────┘
          │
          ▼
      交易决策 JSON
```

### 2.2 LLM 双模型架构

系统使用两个 LLM 实例：

| 实例 | 默认模型 | 用途 |
|------|---------|------|
| `agent_llm` | gpt-4o-mini | 工具调用（生成图片等轻量任务） |
| `graph_llm` | gpt-4o | 核心分析（指标解读、视觉分析、最终决策） |

支持三种 LLM 提供商：OpenAI、Anthropic (Claude)、Qwen（通义千问）。

### 2.3 LangGraph 状态图

```
START → Indicator Agent → Pattern Agent → Trend Agent → Decision Maker → END
```

所有 Agent 共享同一个 `IndicatorAgentState`（TypedDict），各 Agent 向 state 中写入自己的输出字段，下游 Agent 读取上游结果。

---

## 3. 文件清单与职责

### 3.1 核心 Python 文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `trading_graph.py` | 262 | **主编排器**。初始化 LLM（支持 OpenAI/Anthropic/Qwen）、创建 TechnicalTools、构建 LangGraph 图 |
| `indicator_agent.py` | 123 | **指标 Agent**。使用 LLM 调用 5 个技术指标工具，解读结果生成 `indicator_report` |
| `pattern_agent.py` | 185 | **形态 Agent**。生成 K 线图，用 LLM 视觉能力识别 16 种 K 线形态，生成 `pattern_report` |
| `trend_agent.py` | 169 | **趋势 Agent**。生成趋势线图，用 LLM 视觉分析支撑/阻力关系，生成 `trend_report` |
| `decision_agent.py` | 103 | **决策 Agent**。综合三份报告，LLM 输出 LONG/SHORT 决策 JSON |
| `graph_setup.py` | 80 | **图构建**。用 LangGraph StateGraph 定义节点和边，编译为可执行图 |
| `graph_util.py` | 461 | **技术工具集**。包含趋势线拟合算法、5 个技术指标计算函数（TA-Lib）、K 线图/趋势线图生成 |
| `static_util.py` | 163 | **静态工具**。与 `graph_util.py` 功能相同但不依赖 `@tool` 装饰器，供 Web 层直接调用 |
| `agent_state.py` | 67 | **状态定义**。定义 `IndicatorAgentState` TypedDict，包含所有 Agent 的输入/输出字段 |
| `web_interface.py` | 1049 | **Flask Web 入口**。提供 Web UI、API 路由、数据获取（yfinance）、分析流程调度 |
| `default_config.py` | 11 | **默认配置**。LLM 模型名称、Provider、Temperature、API Key |
| `color_style.py` | 21 | **配色定义**。mplfinance K 线图样式（上涨绿、下跌红） |

### 3.2 前端文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `index.html` | 1362 | 论文展示页（静态页面，不含交易逻辑） |
| `templates/demo_new.html` | 1931 | 新版 Web 演示页（主 UI） |
| `templates/demo.html` | 1070 | 旧版 Web 演示页 |
| `templates/output.html` | 754 | 分析结果展示页 |

### 3.3 数据文件

| 目录 | 内容 |
|------|------|
| `benchmark/` | 约 1600 个 CSV 文件，包含 VIX、SPX、QQQ、BTC、NQ 等标的的 4 小时 K 线数据（每文件 100 根 K 线） |

### 3.4 文档

| 文件 | 内容 |
|------|------|
| `README.md` | 英文说明 |
| `README_CN.md` | 中文说明 |
| `requirements.txt` | Python 依赖清单 |

---

## 4. 技术栈与依赖

### 4.1 核心依赖

| 类别 | 依赖 | 用途 |
|------|------|------|
| Web 框架 | flask | Web 服务器和路由 |
| 数据获取 | yfinance | 从 Yahoo Finance 获取 OHLCV 数据 |
| 数据处理 | pandas, numpy | DataFrame 操作和数值计算 |
| 图表绘制 | matplotlib, mplfinance | K 线图和趋势线图生成 |
| 技术指标 | TA-Lib | RSI、MACD、Stochastic、ROC、Williams %R 计算 |
| 数学优化 | scipy | 趋势线斜率优化（数值微分） |
| LLM 框架 | langchain, langgraph | Agent 编排、工具绑定、状态图管理 |
| LLM 客户端 | langchain-openai, langchain-anthropic, langchain-qwq | 三种 LLM Provider 支持 |
| LLM SDK | openai, anthropic | 底层 API 客户端 |
| 图像处理 | Pillow | 图片编解码 |

### 4.2 环境要求

- Python 3.9+
- TA-Lib C 库需要系统级安装（`brew install ta-lib` 或 `apt-get install libta-lib-dev`）
- 需要至少一个 LLM API Key（OpenAI / Anthropic / Qwen）
- LLM 必须支持图像输入能力（Vision），因为 Pattern Agent 和 Trend Agent 需要分析图片

---

## 5. 数据流详解

### 5.1 完整数据流

```
1. 用户通过 Web UI 选择标的、时间周期、日期范围
                │
                ▼
2. web_interface.py 通过 yfinance 获取 OHLCV 数据
   （或从 benchmark/ 目录读取 CSV 文件）
                │
                ▼
3. 取最近 45 根 K 线，预生成 K 线图和趋势线图（static_util.py）
                │
                ▼
4. 构建 initial_state:
   {
     kline_data: {...},           # OHLCV 字典
     time_frame: "4h",            # K 线周期
     stock_name: "SPX",           # 标的名称
     pattern_image: "base64...",  # 预生成的 K 线图
     trend_image: "base64...",    # 预生成的趋势线图
   }
                │
                ▼
5. trading_graph.graph.invoke(initial_state)
   → LangGraph 按 Indicator → Pattern → Trend → Decision 顺序执行
                │
                ▼
6. 最终 state 包含:
   - indicator_report: 技术指标分析报告（文本）
   - pattern_report: K 线形态识别报告（文本）
   - trend_report: 趋势分析报告（文本）
   - final_trade_decision: 交易决策 JSON（LONG/SHORT + 理由 + 风险回报比）
                │
                ▼
7. Web 前端展示分析结果
```

### 5.2 Agent 间数据传递

| Agent | 读取 | 写入 |
|-------|------|------|
| Indicator Agent | `kline_data`, `time_frame` | `indicator_report`, `messages` |
| Pattern Agent | `kline_data`, `time_frame`, `pattern_image` | `pattern_report`, `messages` |
| Trend Agent | `kline_data`, `time_frame`, `trend_image` | `trend_report`, `trend_image`, `messages` |
| Decision Agent | `indicator_report`, `pattern_report`, `trend_report`, `time_frame`, `stock_name` | `final_trade_decision`, `decision_prompt`, `messages` |

---

## 6. Web API 路由

### 6.1 页面路由

| 路由 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主演示页面 |
| `/demo` | GET | 同主页 |
| `/output` | GET | 分析结果页面 |

### 6.2 API 路由

| 路由 | 方法 | 说明 |
|------|------|------|
| `/api/analyze` | POST | 核心分析接口，触发多 Agent 流水线 |
| `/api/assets` | GET | 获取支持的资产列表 |
| `/api/files/<asset>/<timeframe>` | GET | 获取本地 CSV 文件列表 |
| `/api/timeframe-limits/<timeframe>` | GET | 获取时间周期的日期范围限制 |
| `/api/validate-date-range` | POST | 校验日期范围 |
| `/api/update-provider` | POST | 切换 LLM 提供商 |
| `/api/update-api-key` | POST | 更新 API Key |
| `/api/get-api-key-status` | GET | 查询 API Key 配置状态 |
| `/api/validate-api-key` | POST | 校验 API Key 有效性 |
| `/api/images/<image_type>` | GET | 返回生成的图片 |
| `/api/save-custom-asset` | POST | 保存自定义资产 |
| `/api/custom-assets` | GET | 获取自定义资产列表 |

### 6.3 支持的资产与时间周期

**资产映射（yfinance 符号）：**

| 资产 | yfinance 符号 |
|------|--------------|
| SPX | ^GSPC |
| BTC | BTC-USD |
| GC (黄金) | GC=F |
| NQ (纳指期货) | NQ=F |
| CL (原油) | CL=F |
| ES (标普期货) | ES=F |
| DJI (道琼斯) | ^DJI |
| QQQ (纳指ETF) | QQQ |
| VIX (波动率指数) | ^VIX |
| DXY (美元指数) | DX-Y.NYB |

**时间周期：** 1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 1mo

---

## 7. 使用方法

### 7.1 环境准备

```bash
# 安装 TA-Lib C 库
# macOS:
brew install ta-lib
# Ubuntu:
sudo apt-get install libta-lib-dev

# 安装 Python 依赖
pip install -r requirements.txt

# 设置 API Key（至少一种）
export OPENAI_API_KEY="sk-your-key"
# 或
export ANTHROPIC_API_KEY="sk-your-key"
# 或
export DASHSCOPE_API_KEY="sk-your-key"
```

### 7.2 启动服务

```bash
python web_interface.py
# 访问 http://127.0.0.1:5000
```

### 7.3 使用流程

1. 在 Web UI 选择标的（如 SPX、BTC）
2. 选择 K 线时间周期（如 4h、1h）
3. 选择日期范围
4. 点击 Analyze 按钮
5. 系统依次执行 4 个 Agent，最终返回交易决策

---

## 8. 纯算法 vs LLM 依赖分析

| 模块 | 纯算法（无需 LLM） | LLM 承担 |
|------|-------------------|----------|
| 数据获取 | yfinance 下载 | — |
| 技术指标计算 | TA-Lib 全部完成 | — |
| K 线图生成 | mplfinance 绘图 | — |
| 趋势线拟合 | 线性回归 + 数值优化 | — |
| 指标解读 | — | LLM 阅读数值，判断多空 |
| 形态识别 | — | LLM 视觉分析 K 线图 |
| 趋势分析 | — | LLM 视觉分析趋势线图 |
| 交易决策 | — | LLM 综合三份报告决策 |

**结论：** 数据获取和计算层完全是纯算法，但"分析"和"决策"层完全依赖 LLM。LLM 是系统的智能核心。

详细的算法梳理和本地化改造方案请参考 [algorithm-analysis.md](./algorithm-analysis.md)。
