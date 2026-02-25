# QuantAgent 算法与策略梳理

## 1. 核心结论

**这套系统不存在传统意义上的"量化算法"。** 它的本质是：

> 用 LLM（大语言模型）模拟一个人类技术分析交易员的"看盘→分析→决策"过程。

- 技术指标的**计算**是纯算法（TA-Lib）
- 技术指标的**解读**依赖 LLM
- K 线形态的**识别**完全依赖 LLM 视觉能力
- 趋势的**判断**依赖 LLM 视觉能力
- 最终交易**决策**完全由 LLM 做出

系统的 "alpha"（超额收益来源）来自 LLM 的综合判断能力和 Prompt 中定义的决策策略，而非某个可以量化回测的数学公式。

---

## 2. 技术指标公式与参数

以下 5 个指标全部通过 TA-Lib 计算，代码位于 `graph_util.py` 的 `TechnicalTools` 类。

### 2.1 RSI（相对强弱指数）

- **公式：** `RSI = 100 - 100 / (1 + RS)`，其中 `RS = N 日平均涨幅 / N 日平均跌幅`
- **参数：** `period = 14`
- **代码：** `talib.RSI(df["Close"], timeperiod=14)`
- **返回：** 最近 28 个 RSI 值
- **经典解读：** RSI > 70 超买（看跌），RSI < 30 超卖（看涨）

### 2.2 MACD（指数平滑异同移动平均线）

- **公式：**
  - `MACD Line = EMA(12) - EMA(26)`
  - `Signal Line = EMA(9) of MACD Line`
  - `Histogram = MACD Line - Signal Line`
- **参数：** `fastperiod=12, slowperiod=26, signalperiod=9`
- **代码：** `talib.MACD(df["Close"], fastperiod=12, slowperiod=26, signalperiod=9)`
- **返回：** macd、macd_signal、macd_hist 各最近 28 个值
- **经典解读：** MACD 金叉（MACD 上穿 Signal）看涨，死叉看跌；Histogram 由负转正为买入信号

### 2.3 Stochastic Oscillator（随机振荡器）

- **公式：**
  - `%K = 100 × (Close - Low14) / (High14 - Low14)`
  - `%D = SMA(3) of %K`
- **参数：** `fastk_period=14, slowk_period=3, slowd_period=3`
- **代码：** `talib.STOCH(df["High"], df["Low"], df["Close"], fastk_period=14, slowk_period=3, slowd_period=3)`
- **返回：** stoch_k、stoch_d 各最近 28 个值
- **经典解读：** %K > 80 超买，%K < 20 超卖；%K 上穿 %D 为买入信号

### 2.4 ROC（变化率）

- **公式：** `ROC = 100 × (Close - Close[n-period]) / Close[n-period]`
- **参数：** `period = 10`
- **代码：** `talib.ROC(df["Close"], timeperiod=10)`
- **返回：** 最近 28 个 ROC 值
- **经典解读：** ROC > 0 表示上涨动量，ROC < 0 表示下跌动量；ROC 穿越零轴为趋势转换信号

### 2.5 Williams %R（威廉指标）

- **公式：** `%R = -100 × (Highest_High14 - Close) / (Highest_High14 - Lowest_Low14)`
- **参数：** `period = 14`
- **代码：** `talib.WILLR(df["High"], df["Low"], df["Close"], timeperiod=14)`
- **返回：** 最近 28 个 Williams %R 值
- **经典解读：** %R > -20 超买，%R < -80 超卖

---

## 3. 趋势线拟合算法

代码位于 `graph_util.py`，这是系统中少数真正的"量化算法"部分。

### 3.1 算法流程

```
1. 线性回归拟合基准线
   coefs = np.polyfit(x, close, 1)  → 得到斜率和截距

2. 找支撑/阻力枢轴点
   upper_pivot = (high - line_points).argmax()  → 阻力线枢轴
   lower_pivot = (low - line_points).argmin()   → 支撑线枢轴

3. 数值优化斜率
   optimize_slope() → 迭代调整斜率，最小化误差
```

### 3.2 斜率优化算法（`optimize_slope`）

```
初始化:
  slope_unit = (y.max() - y.min()) / len(y)    # 斜率变化步长
  curr_step = 1.0                               # 当前步长
  min_step = 0.0001                             # 最小步长

循环:
  1. 数值微分：微调斜率，观察误差变化方向
  2. 沿误差减小方向调整斜率
  3. 如果调整失败：步长减半（curr_step *= 0.5）
  4. 如果调整成功：更新最优斜率，重新计算微分
  5. 直到 curr_step < min_step 退出
```

### 3.3 趋势线验证（`check_trend_line`）

- **支撑线**：所有价格必须在线的上方（`diffs.max() <= 0`）
- **阻力线**：所有价格必须在线的下方（`diffs.min() >= 0`）
- 返回平方误差和，用于优化比较

### 3.4 两种拟合模式

| 函数 | 输入 | 用途 |
|------|------|------|
| `fit_trendlines_single(close)` | 收盘价 | 基于收盘价的支撑/阻力线（蓝/红线） |
| `fit_trendlines_high_low(high, low, close)` | 最高价、最低价、收盘价 | 基于影线极值的支撑/阻力线（白线） |

趋势线图中同时显示两种拟合的结果，但只有基于收盘价的蓝色支撑线和红色阻力线被 Prompt 中提及。

---

## 4. 16 种 K 线形态定义

以下形态定义在 `pattern_agent.py` 中以文本形式传给 LLM，由 LLM 视觉识别。系统本身**不包含**任何形态的数学检测算法。

| 编号 | 形态 | 方向 | 描述 |
|------|------|------|------|
| 1 | 头肩底 (Inverse Head and Shoulders) | 看涨 | 三个低点，中间最低，对称结构 |
| 2 | 双底 (Double Bottom) | 看涨 | 两个相似低点，中间反弹，形成 W 形 |
| 3 | 圆弧底 (Rounded Bottom) | 看涨 | 价格逐渐下降后逐渐上升，形成 U 形 |
| 4 | 潜伏底 (Hidden Base) | 看涨 | 水平盘整后突然向上突破 |
| 5 | 下降楔形 (Falling Wedge) | 看涨 | 价格向下收窄，通常向上突破 |
| 6 | 上升楔形 (Rising Wedge) | 看跌 | 价格缓慢上升但收敛，通常向下突破 |
| 7 | 上升三角形 (Ascending Triangle) | 看涨 | 上升支撑线 + 水平阻力线，通常向上突破 |
| 8 | 下降三角形 (Descending Triangle) | 看跌 | 下降阻力线 + 水平支撑线，通常向下突破 |
| 9 | 看涨旗形 (Bullish Flag) | 看涨 | 急涨后短暂向下盘整，继续上涨 |
| 10 | 看跌旗形 (Bearish Flag) | 看跌 | 急跌后短暂向上盘整，继续下跌 |
| 11 | 矩形 (Rectangle) | 中性 | 价格在水平支撑和阻力之间波动 |
| 12 | 岛形反转 (Island Reversal) | 反转 | 两个方向相反的价格跳空形成孤立的价格岛 |
| 13 | V 形反转 (V-shaped Reversal) | 反转 | 急跌后急涨，或反之 |
| 14 | 圆弧顶/圆弧底 (Rounded Top/Bottom) | 反转 | 逐渐见顶或见底，形成弧形 |
| 15 | 扩散三角形 (Expanding Triangle) | 中性 | 高低点越来越宽，剧烈震荡 |
| 16 | 对称三角形 (Symmetrical Triangle) | 中性 | 高低点向顶点收敛，等待突破 |

---

## 5. 完整 Prompt 内容

### 5.1 Indicator Agent System Prompt

```
You are a high-frequency trading (HFT) analyst assistant operating under
time-sensitive conditions. You must analyze technical indicators to support
fast-paced trading execution.

You have access to tools: compute_rsi, compute_macd, compute_roc,
compute_stoch, and compute_willr. Use them by providing appropriate
arguments like `kline_data` and the respective periods.

⚠️ The OHLC data provided is from a {time_frame} intervals, reflecting
recent market behavior. You must interpret this data quickly and accurately.

Here is the OHLC data:
{kline_data}.

Call necessary tools, and analyze the results.
```

**LLM 行为：** 自主决定调用哪些工具 → 获取指标计算结果 → 综合解读生成 `indicator_report`。

### 5.2 Pattern Agent Prompt（两阶段）

**阶段 1 - 工具调用 System Prompt：**

```
You are a trading pattern recognition assistant tasked with identifying
classical high-frequency trading patterns. You have access to tool:
generate_kline_image. Use it by providing appropriate arguments like
`kline_data`

Once the chart is generated, compare it to classical pattern descriptions
and determine if any known pattern is present.
```

**阶段 2 - 视觉分析 HumanMessage（附带 K 线图图片）：**

```
This is a {time_frame} candlestick chart generated from recent OHLC
market data.

[16 种形态的文字描述，见上方第 4 节]

Determine whether the chart matches any of the patterns listed. Clearly
name the matched pattern(s), and explain your reasoning based on
structure, trend, and symmetry.
```

**阶段 2 - 视觉分析 SystemMessage：**

```
You are a trading pattern recognition assistant tasked with analyzing
candlestick charts.
```

**LLM 行为：** 接收 K 线图的 base64 图片 → 视觉识别是否匹配 16 种形态 → 生成 `pattern_report`。

### 5.3 Trend Agent Prompt（两阶段）

**阶段 1 - 工具调用 System Prompt：**

```
You are a K-line trend pattern recognition assistant operating in a
high-frequency trading context. You must first call the tool
`generate_trend_image` using the provided `kline_data`. Once the chart
is generated, analyze the image for support/resistance trendlines and
known candlestick patterns. Only then should you proceed to make a
prediction about the short-term trend (upward, downward, or sideways).
Do not make any predictions before generating and analyzing the image.
```

**阶段 2 - 视觉分析 HumanMessage（附带趋势线图图片）：**

```
This candlestick ({time_frame} K-line) chart includes automated trendlines:
the **blue line** is support, and the **red line** is resistance, both
derived from recent closing prices.

Analyze how price interacts with these lines — are candles bouncing off,
breaking through, or compressing between them?

Based on trendline slope, spacing, and recent K-line behavior, predict the
likely short-term trend: **upward**, **downward**, or **sideways**.
Support your prediction with respect to prediction, reasoning, signals.
```

**阶段 2 - 视觉分析 SystemMessage：**

```
You are a K-line trend pattern recognition assistant operating in a
high-frequency trading context. Your task is to analyze candlestick
charts annotated with support and resistance trendlines.
```

**LLM 行为：** 接收带趋势线的 K 线图 → 分析价格与支撑/阻力的关系 → 预测短期趋势方向 → 生成 `trend_report`。

### 5.4 Decision Agent Prompt（完整版）

```
You are a high-frequency quantitative trading (HFT) analyst operating on
the current {time_frame} K-line chart for {stock_name}. Your task is to
issue an **immediate execution order**: **LONG** or **SHORT**.
⚠️ HOLD is prohibited due to HFT constraints.

Your decision should forecast the market move over the **next N
candlesticks**, where:
- For example: TIME_FRAME = 15min, N = 1 → Predict the next 15 minutes.
- TIME_FRAME = 4hour, N = 1 → Predict the next 4 hours.

Base your decision on the combined strength, alignment, and timing of
the following three reports:

---

### 1. Technical Indicator Report:
- Evaluate momentum (e.g., MACD, ROC) and oscillators (e.g., RSI,
  Stochastic, Williams %R).
- Give **higher weight to strong directional signals** such as MACD
  crossovers, RSI divergence, extreme overbought/oversold levels.
- **Ignore or down-weight neutral or mixed signals** unless they align
  across multiple indicators.

---

### 2. Pattern Report:
- Only act on bullish or bearish patterns if:
  - The pattern is **clearly recognizable and mostly complete**, and
  - A **breakout or breakdown is already underway** or highly probable
    based on price and momentum.
- **Do NOT act** on early-stage or speculative patterns.

---

### 3. Trend Report:
- Analyze how price interacts with support and resistance:
  - An **upward sloping support line** suggests buying interest.
  - A **downward sloping resistance line** suggests selling pressure.
- If price is compressing between trendlines:
  - Predict breakout **only when confluence exists** with strong candles
    or indicator confirmation.
  - **Do NOT assume breakout direction** from geometry alone.

---

### Decision Strategy

1. Only act on **confirmed** signals.
2. Prioritize decisions where **all three reports align** in the same
   direction.
3. Give more weight to:
   - Recent strong momentum (e.g., MACD crossover, RSI breakout)
   - Decisive price action (e.g., breakout candle, rejection wicks)
4. If reports disagree:
   - Choose the direction with **stronger and more recent confirmation**
   - Prefer **momentum-backed signals** over weak oscillator hints.
5. If the market is in consolidation or reports are mixed:
   - Default to the **dominant trendline slope**.
   - Choose the **more defensible** side.
6. Suggest a reasonable **risk-reward ratio** between **1.2 and 1.8**.

---

### Output Format in JSON:

{
  "forecast_horizon": "Predicting next 3 candlestick (15 minutes, etc.)",
  "decision": "<LONG or SHORT>",
  "justification": "<Concise, confirmed reasoning based on reports>",
  "risk_reward_ratio": "<float between 1.2 and 1.8>"
}

--------
**Technical Indicator Report**
{indicator_report}

**Pattern Report**
{pattern_report}

**Trend Report**
{trend_report}
```

---

## 6. 买卖决策规则总结

从 Decision Agent 的 Prompt 中提取的完整决策逻辑：

### 6.1 信号优先级

```
最高优先级：三份报告方向一致
    │
    ▼
高优先级：强动量信号 + 明确价格行为确认
  - MACD 金叉/死叉
  - RSI 从超买/超卖区域突破
  - 突破 K 线、拒绝影线、支撑反弹
    │
    ▼
中优先级：两份报告一致 + 第三份不矛盾
    │
    ▼
低优先级：报告冲突时，选更强确认的一方
    │
    ▼
兜底策略：震荡市/混合信号 → 跟随主趋势线斜率方向
```

### 6.2 关键规则

1. **禁止 HOLD**：必须输出 LONG 或 SHORT
2. **只对已确认的信号行动**：不追逐早期、投机性或冲突的信号
3. **形态必须完整才有效**：不在形态形成初期就行动
4. **突破需要确认**：不能仅凭几何形状猜测突破方向
5. **动量信号优先**：MACD 交叉 > 弱振荡器暗示
6. **风险回报比**：建议在 1.2 ~ 1.8 之间

### 6.3 决策输出格式

```json
{
  "forecast_horizon": "预测未来 N 根 K 线",
  "decision": "LONG 或 SHORT",
  "justification": "基于三份报告的决策理由",
  "risk_reward_ratio": "1.2 ~ 1.8 之间的浮点数"
}
```

---

## 7. LLM 依赖分析

### 7.1 各模块依赖矩阵

| 模块 | 纯算法（无需 LLM） | LLM 承担 | LLM 角色 |
|------|-------------------|----------|---------|
| 数据获取 | yfinance 完成 | — | — |
| RSI/MACD/Stoch/ROC/WillR 计算 | TA-Lib 完成 | — | — |
| K 线图生成 | mplfinance 完成 | — | — |
| 趋势线拟合与绘图 | polyfit + optimize_slope 完成 | — | — |
| 指标数值解读 | — | 读 5 个指标，综合判断多空 | 辅助角色（可规则替代） |
| K 线形态识别 | — | 看图片识别 16 种形态 | **核心角色（难替代）** |
| 趋势线分析 | — | 看图片分析支撑/阻力交互 | 核心角色（部分可规则替代） |
| 最终交易决策 | — | 综合三份报告输出 LONG/SHORT | **核心角色（可规则替代）** |

### 7.2 LLM 调用链路

```
Indicator Agent:
  graph_llm.bind_tools(5个指标工具) → 调用工具 → 获取结果 → 生成报告
  调用次数：2-6 次（含工具调用迭代）

Pattern Agent:
  agent_llm.bind_tools(generate_kline_image) → 生成图片     # 1 次
  graph_llm.invoke(图片 + 形态描述)           → 视觉识别    # 1 次

Trend Agent:
  agent_llm.bind_tools(generate_trend_image) → 生成趋势图   # 1 次
  graph_llm.invoke(趋势图 + 分析指令)         → 视觉分析    # 1 次

Decision Agent:
  graph_llm.invoke(三份报告 + 决策策略)       → 输出决策    # 1 次

总计：每次分析约 6-10 次 LLM API 调用
```

---

## 8. 本地化改造可行性评估

### 8.1 方案 1：提取纯算法，完全摆脱 LLM

**结论：可行，但策略质量会降低。需要用规则引擎替代 LLM 的"判断力"。**

#### 可替代部分（工作量：中等）

**Indicator Agent → 规则引擎：**

```python
def analyze_indicators(rsi, macd, macd_signal, stoch_k, stoch_d, roc, willr):
    score = 0  # 正数看涨，负数看跌

    # RSI 信号
    if rsi[-1] < 30: score += 2      # 超卖看涨
    elif rsi[-1] > 70: score -= 2    # 超买看跌
    elif rsi[-1] < 40: score += 1
    elif rsi[-1] > 60: score -= 1

    # MACD 金叉/死叉
    if macd[-1] > macd_signal[-1] and macd[-2] <= macd_signal[-2]:
        score += 3                    # 金叉
    elif macd[-1] < macd_signal[-1] and macd[-2] >= macd_signal[-2]:
        score -= 3                    # 死叉

    # Stochastic
    if stoch_k[-1] < 20: score += 1
    elif stoch_k[-1] > 80: score -= 1

    # ROC 动量
    if roc[-1] > 0: score += 1
    else: score -= 1

    # Williams %R
    if willr[-1] < -80: score += 1
    elif willr[-1] > -20: score -= 1

    return "LONG" if score > 0 else "SHORT"
```

**Trend Agent → 趋势线斜率规则：**

```python
def analyze_trend(support_slope, resist_slope):
    if support_slope > 0 and resist_slope > 0:
        return "LONG"   # 上升通道
    elif support_slope < 0 and resist_slope < 0:
        return "SHORT"  # 下降通道
    else:
        # 收敛/扩散，看主趋势
        avg_slope = (support_slope + resist_slope) / 2
        return "LONG" if avg_slope > 0 else "SHORT"
```

**Decision Agent → 加权投票：**

```python
def final_decision(indicator_signal, pattern_signal, trend_signal):
    weights = {
        "indicator": 0.4,
        "pattern": 0.3,
        "trend": 0.3,
    }
    score = 0
    for signal, name in [(indicator_signal, "indicator"),
                          (pattern_signal, "pattern"),
                          (trend_signal, "trend")]:
        if signal == "LONG": score += weights[name]
        elif signal == "SHORT": score -= weights[name]
    return "LONG" if score > 0 else "SHORT"
```

#### 难替代部分（工作量：大）

**Pattern Agent（K 线形态识别）：**

当前完全依赖 LLM 视觉分析图片。替代方案：

| 方案 | 优点 | 缺点 |
|------|------|------|
| TA-Lib candlestick 函数 | 开箱即用，60+ 种单根/几根 K 线形态 | 不覆盖头肩底、双底等复杂形态 |
| 自定义数学检测算法 | 可覆盖复杂形态 | 实现复杂、参数难调、每种形态需单独编码 |
| 放弃复杂形态 | 简单直接 | 丢失一个分析维度 |
| 机器学习模型 | 可学习复杂形态 | 需要标注数据和训练 |

**推荐降级方案**：用 TA-Lib 的 `CDL_*` 系列函数覆盖简单形态（如吞没形态、锤子线、十字星等），放弃复杂形态识别。

#### 方案 1 实施路径

```
Step 1: 保留数据获取层（yfinance）和指标计算层（TA-Lib）
Step 2: 用规则引擎替代 Indicator Agent
Step 3: 用趋势线斜率规则替代 Trend Agent
Step 4: 用 TA-Lib CDL_* 函数替代 Pattern Agent（降级）
Step 5: 用加权投票替代 Decision Agent
Step 6: 移除所有 LLM 依赖（langchain, openai 等）
Step 7: 添加回测框架，验证策略有效性
```

#### 方案 1 的核心风险

这套系统的 "alpha" 来自 LLM 的综合判断能力——它能处理模糊信号、权衡冲突报告、捕捉微妙的形态变化。用简单规则替代后：

- 指标解读会变得机械化，失去对"边界值"和"趋势变化"的细腻判断
- 形态识别会大幅退化，只能识别简单的蜡烛图形态
- 决策会变得线性化，失去对"信号强度"和"确认程度"的非线性评估

**但好处也很明显：** 策略变得确定性可回测、执行速度极快（毫秒级 vs LLM 的秒级）、无外部依赖、无 API 费用。

---

### 8.2 方案 2：通过本地 LLM 运行

**结论：技术上可行，但不能直接用 Cursor 对话框。**

#### 为什么不能用 Cursor

- Cursor 的对话框是一个 IDE 内的交互界面，不提供可编程调用的 HTTP API
- Python 代码无法通过 `import` 或 HTTP 请求调用 Cursor 中的 LLM
- QuantAgent 需要通过 LangChain 以编程方式多次调用 LLM API

#### 正确方案：本地 LLM 服务器

```
                   QuantAgent Python 代码
                         │
                         ▼
                  LangChain ChatOpenAI
                  (指向 localhost)
                         │
                         ▼
              ┌─────────────────────┐
              │  Ollama / vLLM /    │
              │  llama.cpp server   │
              │  (OpenAI 兼容 API)  │
              └─────────┬───────────┘
                        │
                        ▼
              本地 LLM 模型文件
              (如 Qwen2-VL, LLaVA)
```

#### 实施步骤

```bash
# 1. 安装 Ollama
brew install ollama

# 2. 拉取支持视觉的模型
ollama pull llava:34b          # 视觉模型（Pattern/Trend Agent 需要）
ollama pull qwen2.5:32b        # 文本模型（Indicator/Decision Agent）

# 3. Ollama 默认在 http://localhost:11434 提供 OpenAI 兼容 API
```

```python
# 4. 修改 trading_graph.py 中的 _create_llm 方法
from langchain_openai import ChatOpenAI

def _create_llm(self, provider, model, temperature):
    if provider == "ollama":
        return ChatOpenAI(
            model=model,              # e.g., "llava:34b"
            temperature=temperature,
            base_url="http://localhost:11434/v1",
            api_key="ollama",         # Ollama 不需要真实 key
        )
```

#### 方案 2 的关键障碍

| 问题 | 说明 | 影响 |
|------|------|------|
| 视觉能力 | Pattern Agent 和 Trend Agent 需要 LLM 看图分析，本地视觉模型（LLaVA）质量远不如 GPT-4o | 形态识别准确率大幅下降 |
| 推理速度 | 本地模型推理速度取决于硬件，通常比云端 API 慢 | 分析延迟增加 |
| 硬件要求 | 34B 参数的视觉模型需要至少 24GB 显存（如 RTX 4090）或 64GB 内存（CPU 推理） | 硬件门槛高 |
| 模型质量 | 本地模型综合判断能力弱于 GPT-4o / Claude 3.5 | 决策质量下降 |

---

### 8.3 方案对比

| 维度 | 方案 1（纯规则） | 方案 2（本地 LLM） |
|------|----------------|------------------|
| LLM 依赖 | 完全消除 | 仍需 LLM，但本地运行 |
| 策略质量 | 降低（尤其形态识别） | 中等（受本地模型能力限制） |
| 执行速度 | 极快（毫秒级） | 慢（秒到分钟级） |
| 硬件要求 | 低 | 高（需 GPU 或大内存） |
| 可回测性 | 完全可回测 | 不确定（LLM 输出有随机性） |
| 实现难度 | 中等 | 低（主要是配置改动） |
| API 费用 | 零 | 零（但电费和硬件成本） |
| 可维护性 | 高（规则透明） | 中（依赖模型版本） |

### 8.4 推荐策略

如果目标是获得一个**实用的本地量化交易策略**，建议采用**方案 1 为主 + 方案 2 为辅**的混合方案：

1. 先实现方案 1 的纯规则版本，获得一个可回测的基线策略
2. 在基线策略上做回测和参数优化，验证策略有效性
3. 如果形态识别确实重要且硬件允许，可以只在 Pattern Agent 上接入本地 LLM（方案 2），其余保持纯规则
4. 逐步迭代优化规则参数和权重

---

## 附录：这套"量化算法"的本质

回到最初的问题："这套量化算法究竟是什么？"

**答案：它不是一个量化算法，而是一个 "AI 交易员助手"。**

传统量化策略（如均线交叉、动量因子、配对交易）有明确的数学公式、可回测、确定性输出。而 QuantAgent 的做法是：

1. 用传统工具（TA-Lib）计算指标 — 这部分是传统量化
2. 用 LLM "看"图表识别形态 — 这部分模拟人类交易员
3. 用 LLM "读"数字做判断 — 这部分也模拟人类交易员
4. 用 LLM 综合决策 — 最终依赖 AI 的"直觉"

这是一个**有趣的学术探索**（将 LLM 引入量化交易），但如果你需要一个**可生产化的量化策略**，建议：

- 提取其中的纯算法部分（指标计算、趋势线拟合）
- 用经典量化策略框架（如基于指标的多因子评分系统）替代 LLM 决策
- 加入回测和风控模块
- 这样你将得到一个真正本地化、可回测、可优化的量化交易系统
