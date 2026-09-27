# 航空发动机模型与变物性循环分析

三个模型共用一个项目目录、一个 Conda 环境和一个启动入口，在侧栏直接切换：**变物性循环分析**、**航空发动机简化模型**、**航空发动机完整模型**。不需要切换 Git 分支或寻找另一个 Full 目录。各模型的公式、物性和适用假设相互独立，不混用计算结果。交互图使用 Plotly，论文图使用 Matplotlib。

## 首次安装（可以联网）

首次安装需要联网下载 Conda/Python 依赖。请先安装 Anaconda 或 Miniconda，然后在 **Anaconda Prompt** 或 PowerShell 中进入本项目目录并执行：

```powershell
conda env update --name gas-turbine-cycle --file environment.yml
```

该命令创建或更新原有 `gas-turbine-cycle` 环境。Cantera 是现有 Conda 环境中的 Python 库，不是需要另行启动的桌面应用。统一目录迁移后重新绑定本项目入口（不重装依赖）：

```powershell
conda run -n gas-turbine-cycle python -m pip install --no-deps --no-build-isolation -e .
```

可选的 Jet-A HyChem 安装与离线校验：

```powershell
conda run -n gas-turbine-cycle python scripts/install_hychem.py
conda run -n gas-turbine-cycle python scripts/install_hychem.py --verify-only
```

HyChem 只由显式安装脚本联网下载；HyChem 机理文件不随本项目分发，不进入 Git。运行期完全离线，不依赖在线 API 或 CDN；未安装 HyChem 时可使用 Cantera 自带回退机理。

## 启动

现在只需输入一个短命令：

```text
gtcycle
```

激活 `gas-turbine-cycle` 环境后，该命令打开统一仪表板。在项目目录也可运行 `./gtcycle.cmd`，由脚本自动调用该环境。`gtcycle --doctor` 显示实际 Python、项目、源代码路径与默认模型。

兼容命令 `gtcycle-simple` 和 `gtcycle-full` 现在也启动同一个目录，只选择默认模型；`gtcycle --model cycle`、`gtcycle --model simple`、`gtcycle --model full` 分别选择三个模型。启动后仍可用侧栏切换，模型默认值也可通过 `GTCYCLE_MODEL=cycle/simple/full` 设置。

最方便的方式是双击：

```text
start_dashboard.bat
```

也可以在项目目录中执行：

```powershell
conda run --no-capture-output -n gas-turbine-cycle python -m gas_turbine_cycle.cli
```

启动后，默认浏览器会打开本地 Streamlit 页面。页面地址通常为 `http://localhost:8501`。程序只在本机运行；关闭启动窗口或按 `Ctrl+C` 即可停止。

macOS/Linux：在已初始化 Conda 的终端进入项目目录，运行 `bash start_dashboard.command`，或激活环境后使用 `gtcycle`。本机测试平台是 Windows，不能据此宣称已完成 Mac 实机验证。

## 主要功能

### 中英双语界面

左侧顶部的 **语言 / Language** 可切换 **中文 / English**，三个模型共用
同一个选择。语言仅控制界面与图表文字，不改变输入、单位、公式或计算结果；
CSV/JSON 的机器可读字段保持兼容，PNG 论文图仍为 600 dpi。

英文术语与说明依据用户提供的 *Aircraft Engine Technology 2025–26* 讲义：
使用 stagnation temperature/pressure、turbine entry temperature、gross/net
thrust、ram drag、propulsive/thermal/overall efficiency 等术语。
英文将项目“完整版”称为 **Extended aircraft-engine model**，表示功能扩展，
不暗示经过真实发动机验证。教材术语、页码与模型边界见
[双语术语说明](docs/ui-language.md)。无需在线翻译或额外依赖。

### 航空发动机简化模型（AET 教材）

启动后从侧栏选择 **航空发动机简化模型**。原简化循环页面仍保留，入口为 **变物性循环分析**。
按 Aircraft Engine Technology 2025–26 讲义增加六个教学章节：循环分析、总静参数、喷管与堵塞、基础涡喷推进、基础涡扇推进、教材对照与校核。
支持定比热教材公式与变物性循环对照、站位 2–5、总温总压、轴功平衡、压力/动量推力、总/净推力、TSFC 和适用条件下的效率分解。
简化模型不调用燃烧化学求解器；图表按需导出 600 dpi PNG、SVG、PDF，数据导出 CSV，输入导出 JSON。

涡扇章节采用分别排气、双轴轴功平衡，支持内外涵风扇压比不同；可扫描涵道比并查看两股喷流的推力、喷速、TSFC 与效率。
教学版的涡喷、涡扇采用定比热设计点模型；不是 GasTurb、真实发动机或固定几何非设计点求解器。
完整假设、公式与讲义勘误见 [教材教学版说明](docs/aet-teaching.md)。原讲义不随项目分发。

### 原变物性循环页面

- CoolProp 变比热热物性模型，工质采用 `HEOS::Air`。
- 压气机压比范围为 **2–60**。
- Plotly 交互式循环图、参数扫描图和能量分析图。
- Matplotlib 论文级静态图，可用于报告和科研展示。
- 压比—涡轮进口温度的 **61 × 61** 参数热图。
- 实际循环与理想循环对比，并显示热效率、净比功、压气机耗功、涡轮做功和背功比等指标。
- 支持导出计算数据 CSV，以及论文图 PNG（600 dpi）、SVG 和 PDF。

该模型是空气标准 Brayton 热功循环；不含燃料增质、燃烧压损、冷却引气和推进效率。实际 T–s 中间路径仅为端点一致示意，曲线面积不能直接解释为实际净功；能量残差是同四个焓值的代数闭合检查，不是独立的实验验证。

### 航空发动机完整模型

一维、双轴、分排涡扇设计点模型，包含变物性部件、HP/LP 轴功平衡、收敛喷管堵塞、动量与压力推力、平衡燃烧和有限速率均相反应器趋势分析。喷管面积由每个设计点的流量反求，不是固定几何发动机的非设计点匹配。

支持工况保存/恢复、2–6 个算例重算对比、CSV/JSON/ZIP 导出和可恢复的参数扫描。扫描断点保存在 `.local/scans`；失败点保留错误代码，不用默认值代替。标准工况验证的适用范围见 [验证说明](docs/verification.md)。验证通过不代表真实发动机或排放试验验证通过。

完整模型不含真实部件特性图、转速线、喘振边界、固定喷管面积匹配、涡轮冷却、引气、附件功率、喷雾雾化、液滴蒸发、空间混合、壁面传热或 CFD。这里的“完整”指项目功能范围，不表示工程认证级模型。

燃烧机理与科学边界：

- `Stanford HyChem A2 / POSF10325`，HyChem v2 plus Glarborg NOx chemistry，71 物种、538 个 Cantera reaction objects；[官方机理来源](https://web.stanford.edu/group/haiwanglab/HyChem/pages/download_cantera.html)。A2NOx 是高温气相机理，不含 NTC 低温化学。
- 参考：C. Saggese et al., *A physics-based approach to modeling real-fuel combustion chemistry - V. NOx formation from a typical Jet A*, Combustion and Flame 212 (2020) 270–278。
- Cantera 内置 `nDodecane-Reitz` 为回退机理，不等同于 Jet-A HyChem；回退机理不提供 NOx。
- 有限速率结果是均相反应器的机理级趋势，不是认证排放结果。
- 停留时间是受控的反应器质量/质量流率目标，流量随反应器质量调整；它不是实际燃烧室每个流体微团的精确停留时间。
- 燃油温度默认为 300 K，是显式模型输入假设，不是实测燃油温度。

研究界面的范围（不是普适物理有效域）：高度 0–15000 m、Mach 0–0.9、核心流量 5–200 kg/s、涵道比 0–20、FPR 1.01–2.2、OPR 2–60、TIT 1000–1800 K、局部当量比 0.5–1.2、停留时间 0.1–50 ms。

论文图 PNG 固定为 600 dpi，同时支持 SVG、PDF。`requirements-tested.txt` 记录测试过的直接依赖，`dependencies/conda-win-64.lock` 与 `dependencies/pip-win-64.lock` 是 Windows 专用快照，不是跨平台锁文件。迁移与保留数据说明见 [统一目录说明](docs/migration.md)。

## 离线使用说明

环境和需要的机理准备好后，可以断开网络再启动仪表板。项目运行时不会下载数据，也不会调用网络服务。请保留完整项目目录、`gas-turbine-cycle` Conda 环境与 `.local/mechanisms`；若删除环境，则需要重新联网安装依赖。

如果启动脚本提示找不到 Conda，请从 Anaconda Prompt 启动，或将 Conda 加入系统 `PATH`。如果提示环境不存在，请重新执行：

```powershell
conda env update --name gas-turbine-cycle --file environment.yml
```
