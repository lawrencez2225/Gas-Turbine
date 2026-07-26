# 涡扇 Streamlit 仪表盘边界设计补充

日期：2026-07-23
状态：用户已在对话中批准采用独立仪表盘模块

## 1. 背景与目标

Task 11 已将 `turbofan_ui.py` 实现为纯研究数据转换层：它只把不可变求解结果转换为输入载荷和科研表格，不导入 Streamlit，也不调用物理求解器。原 Task 12 同时要求在该文件中实现 Streamlit 页面与求解缓存，两个职责相互冲突。

本补充设计在不改变用户界面、物理模型、离线约束和 `gtcycle` 启动方式的前提下，拆分数据转换与界面编排。目标仍是交付六个涡扇工作区，同时保持原 Brayton 模式为默认模式。

## 2. 方案比较与决定

### 方案 A：新增独立仪表盘模块（采用）

- `turbofan_ui.py` 保留九类纯表格/载荷构建器。
- 新增 `turbofan_dashboard.py`，承载 Streamlit 控件、缓存、求解编排、图表展示和下载按钮。
- `app.py` 只增加顶层模式路由；涡扇模式调用 `render_turbofan_dashboard()`，Brayton 主体不缩进、不改名。

优点是模块边界可测试、物理层不依赖界面、Task 11 的纯度契约继续成立。代价是新增一个文件，但其职责单一且明确。

### 方案 B：放宽纯度契约并合并到 `turbofan_ui.py`（不采用）

文件数量少，但会把表格转换、Streamlit 状态和昂贵求解耦合在一起，并使 Task 11 已批准的纯度测试失去意义。

### 方案 C：把涡扇界面直接写入 `app.py`（不采用）

无需新增模块，但会显著扩大现有 Brayton 主文件，使两种模型的控件、缓存和错误处理交织，不利于保持旧模式兼容。

## 3. 模块边界

### `src/gas_turbine_cycle/turbofan_ui.py`

继续只负责：

- 输入假设载荷；
- 站位、双轴、喷管、推力和指标表；
- 平衡/有限速率物种表；
- 参数图原始网格表。

该模块不得导入 Streamlit，不得调用 `solve_turbofan` 或 `solve_finite_rate`。

### `src/gas_turbine_cycle/turbofan_dashboard.py`

负责：

- `render_turbofan_dashboard()`；
- 涡扇基本参数、预设和高级效率/压损控件；
- 仅缓存不可变输入对应的平衡整机结果；
- 仅在按钮触发后执行有限速率计算和二维参数研究；
- 消费 `turbofan_figures.py` 和 `turbofan_ui.py` 的现有函数；
- 组织 Plotly 图、Matplotlib 论文图、表格和下载数据；
- 把缺失机理、无效工况和稳定 issue code 转换为清晰中文提示。

### `app.py`

在现有 Brayton 侧栏之前增加模式单选：

- `简单 Brayton 循环`（默认）；
- `双转子分排涡扇`。

选择涡扇后调用 `turbofan_dashboard.render_turbofan_dashboard()` 并停止执行后续 Brayton 页面；选择默认项时原五个标签页与原求解流程保持不变。

## 4. 数据流与缓存

1. Streamlit 控件构造冻结的 `TurbofanInputs`。
2. `(inputs, mechanism_choice)` 进入 `st.cache_data` 包装的平衡整机求解。
3. 求解器返回不可变 `TurbofanResult`，界面只消费结果，不在绘图或表格层重新求解。
4. 平衡结果进入 Plotly 图、Matplotlib 图和科研表格。
5. 有限速率按钮按下后，使用当前平衡燃烧结果和站位 3 生成 31 个对数停留时间点，并把结果保存到命名空间化的 session state。
6. 参数研究按钮按下后才运行所选 21、31、41 或 61 分辨率网格；有限速率求解绝不进入二维网格。
7. 输入或机理改变时，旧的有限速率/参数图结果不得被误标为当前工况；界面通过输入签名检查并清除或标记过期结果。

## 5. 六个工作区

标签名固定为：

1. `发动机总览`：净推力、比推力、TSFC、FAR、实际 OPR、效率、站位图和站位表。
2. `推力与喷管`：推力瀑布、两股喷管 choke 状态、出口条件和推力账本。
3. `双转子功率`：高/低压轴功率图、功率表和残差。
4. `燃烧化学`：平衡组分；按钮触发的有限速率趋势；机理来源和适用范围。备用机理明确标注“不含 NOx 化学”。
5. `参数研究`：按钮触发 BPR/FPR、OPR/TIT 或高度/Mach 网格，显示有效点掩码和 issue 统计。
6. `论文图与导出`：Matplotlib 图及 PNG/SVG/PDF；PNG 固定传入 `dpi=600`；提供严格 JSON 和 CSV 科研数据。

## 6. 错误处理与离线边界

- HyChem 缺失时显示 `MECHANISM_INSTALL_COMMAND` 的准确修复命令，不在运行时下载。
- 用户可以明确选择内置备用机理；备用机理不生成或暗示 NOx 数据。
- 无效整机结果显示稳定 issue code 的中文解释，不用 NaN 冒充有效指标。
- 参数图无效单元继续使用 NaN、`valid_mask` 和 issue 计数。
- 有限速率计算失败只影响燃烧化学工作区，不破坏已完成的平衡整机结果。
- 所有运行期依赖均来自现有 `gas-turbine-cycle` Conda 环境。

## 7. 测试与验收

严格执行 RED→GREEN：

- AppTest 验证默认仍为 Brayton 模式和原五个标签页。
- AppTest 切换涡扇模式后验证六个精确标签、净推力指标、有限速率按钮和参数研究按钮。
- 保留 `turbofan_ui.py` 的纯度测试，并增加 `turbofan_dashboard.py` 边界测试。
- 验证有限速率与参数图没有在普通重绘时自动执行。
- 验证所有 Matplotlib PNG 下载显式使用 600 dpi。
- 运行 `tests/test_app.py`、`tests/test_cli.py`、Task 11 表格测试和完整 pytest 回归。

验收时 `gtcycle` 仍启动同一个 `app.py`，默认行为不变，涡扇模式可在安装完成后完全离线运行。
