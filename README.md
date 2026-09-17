# 变比热燃气轮机布雷顿循环科研仪表板

本项目是一个安装后可完全离线运行的 Streamlit 科研计算工具。已在 Windows 本机测试，提供 Mac/Linux 启动入口和跨平台 CI 配置（本机未完成 Mac 实机验证）。热物性由 CoolProp 的 `HEOS::Air` 模型计算，交互分析使用 Plotly，论文级静态图使用 Matplotlib。

## 一次性安装（此步骤可以联网）

请先安装 Anaconda 或 Miniconda，然后在 **Anaconda Prompt** 或 PowerShell 中进入本项目目录。用项目环境文件创建或更新现有的 `gas-turbine-cycle` 环境：

```powershell
conda env update --name gas-turbine-cycle --file environment.yml
```

Cantera 是现有 Conda 环境中的 Python 库，不是需要另行安装或启动的桌面应用，也不需要第二个 Conda 环境。

项目不分发 Jet-A 化学机理文件。需要 HyChem A2NOx 时，只在一次性设置阶段显式执行：

```powershell
conda run -n gas-turbine-cycle python scripts/install_hychem.py
```

HyChem 只由显式安装脚本联网下载；HyChem 机理文件不随本项目分发，也不会被 Git 跟踪。安装后可在不联网的情况下校验本地副本：

```powershell
conda run -n gas-turbine-cycle python scripts/install_hychem.py --verify-only
```

依赖和可选机理准备好以后，计算、绘图和导出均在本机完成，不依赖在线 API 或 CDN。

## 启动

首次更新启动入口（在完整版目录，只更新本项目、不重装依赖）：

```powershell
conda activate gas-turbine-cycle
python -m pip install --no-deps --no-build-isolation -e .
```

激活环境后，用短命令选择版本：

```powershell
gtcycle-full
gtcycle-simple
```

`gtcycle-full` 启动完整版；`gtcycle-simple` 自动查找同仓库的 main 工作目录并启动简单版，不切换分支、不改动文件。`gtcycle` 是完整版的兼容入口。每次启动会明确绑定对应目录的源代码，避免共享环境中的 editable 安装串版。仅克隆完整版而没有 main 工作目录时，可用 `gtcycle-simple --project "简单版目录"` 指定；不存在的目录会明确报错。

检查实际绑定的目录（不启动服务器）：`gtcycle-full --doctor`、`gtcycle-simple --doctor`。

最方便的方式是双击：

```text
start_dashboard.bat
```

也可以在项目目录中执行：

```powershell
.\gtcycle.cmd
```

启动后，默认浏览器会打开本地 Streamlit 页面。页面地址通常为 `http://localhost:8501`。程序只在本机运行；关闭启动窗口或按 `Ctrl+C` 即可停止。

Mac/Linux：进入对应项目目录，在已初始化 Conda 的终端运行 `bash start_dashboard.command`；或者激活环境后运行上述短命令。不同版本同时启动时给第二个入口加 `--server.port 8502`。Matplotlib 使用 Agg 后端，不依赖桌面绘图窗口。

## 验证、算例与参数扫描

- **验证与算例对比**：点击“运行标准工况验证”，查看静止、巡航、低风扇压比三种定比热基准的 75 项误差。参考计算独立于数值部件求解器，说明见 [验证边界](docs/verification.md)。通过不代表真实发动机性能或化学排放精度经过实验验证。
- **保存/恢复**：在“论文图与导出”中命名并保存算例 JSON；在侧栏“恢复已保存算例”上传并应用。JSON 包含全部输入、机理选择、网格设置、当量比和停留时间。旧的 `turbofan_inputs.json` 是假设报告，不能冒充新版算例导入。
- **资料包**：ZIP 包含版本化算例、当前结果 CSV、已准备的论文图；PNG 仍为 600 dpi。记录 UTC、Git 提交和脏工作区标记、源代码与机理 SHA-256、实际依赖版本。不记录本机用户名或绝对目录，不包含机理文件。
- **对比**：选择 2–6 个 JSON，点击重新计算；各算例使用当前安装的代码/机理，历史输出不直接参与比较。可下载对比 CSV。
- **扫描**：点击运行后显示已计算/无效/未计算数量及速度。可“停止并保留进度”，再运行继续；单进程在后台线程执行，2/4 进程使用独立机理实例。停止会等待当前小批次结束（每进程最多 4 点），不会强制杀死化学求解。
- 断点在 `.local/scans`，仅本地保存且不进入 Git。更换代码、依赖、机理或参数会生成不同断点。未完成的网格不能作为完整论文图导出；可单独下载已完成点。无解点保留各自错误代码。
- 参数研究仍是多个独立设计点，不是同一台固定几何发动机的非设计点运行图。

## 依赖快照与自动检查

`environment.yml` 保留兼容版本范围；`requirements-tested.txt` 固定本机验证过的直接依赖版本，但不声称是跨平台完整锁文件。

精确 Windows 环境快照是 `dependencies/conda-win-64.lock` 与 `dependencies/pip-win-64.lock`，只适用于 win-64。需要复建独立环境时：

```powershell
conda create -n gas-turbine-repro --file dependencies/conda-win-64.lock
conda run -n gas-turbine-repro python -m pip install -r dependencies/pip-win-64.lock
conda run -n gas-turbine-repro python -m pip install --no-deps --no-build-isolation -e .
```

这些步骤可联网；运行仍离线。机理需按前文单独安装/校验。日常启动脚本默认原环境名称，新建环境请先激活后使用 `gtcycle-full`。

`.github/workflows/tests.yml` 配置 Windows、macOS、Linux 的测试、真实机理与多进程一致性检查；只有推送到 GitHub 后才会运行，配置存在不等于云端测试已通过。

## 主要功能

- CoolProp 变比热热物性模型，工质采用 `HEOS::Air`。
- 压气机压比范围为 **2–60**。
- Plotly 交互式循环图、参数扫描图和能量分析图。
- Matplotlib 论文级静态图，可用于报告和科研展示。
- 压比—涡轮进口温度的 **61 × 61** 参数热图。
- 实际循环与理想循环对比，并显示热效率、净比功、压气机耗功、涡轮做功和背功比等指标。
- 支持导出计算数据 CSV，以及论文图 PNG（600 dpi）、SVG 和 PDF。

## 涡扇设计点模型、机理出处与研究边界

涡扇模式是一个一维、双转子、分排高涵道涡扇设计点模型。高压轴连接 HPC/HPT，低压轴连接风扇/LPT；核心流与涵道流分别通过收敛喷管排出。界面分为七个工作区：`发动机总览`、`推力与喷管`、`双转子功率`、`燃烧化学`、`参数研究`、`论文图与导出`、`验证与算例对比`。

核心与涵道喷管分别判断临界流，并在当前设计点由质量流量反求所需出口面积。这个面积是设计点结果，不是给定固定几何后的非设计点匹配；模型也没有真实风扇、压气机或涡轮特性图、转速线、喘振边界或固定喷管面积匹配。

### 燃烧机理 provenance

仪表盘和 `turbofan_inputs.json` 使用同一份结构化机理/模型元数据：

- `Stanford HyChem A2 / POSF10325`：高温气相化学；`HyChem v2 plus Glarborg NOx chemistry`；71 个物种、538 个 Cantera reaction objects；不含 NTC 低温化学。官方来源：<https://web.stanford.edu/group/haiwanglab/HyChem/pages/download_cantera.html>。
- HyChem 引用：C. Saggese et al., A physics-based approach to modeling real-fuel combustion chemistry - V. NOx formation from a typical Jet A, Combustion and Flame 212 (2020) 270-278.
- `nDodecane-Reitz`：Cantera 内置回退机理；没有 NOx chemistry，且不是 Jet-A HyChem。选择回退机理时，界面和导出不会生成或暗示 NOx 结果。

有限速率输出只代表 `homogeneous-reactor, mechanism-level trend`，不是 certification emissions。模型明确排除以下物理过程：

- spray/atomization；
- droplet evaporation；
- spatial mixing；
- combustor/flame-tube flow field；
- wall heat transfer。

此外，整机模型不包含固定几何/完整非设计点匹配、真实部件特性图、引气、涡轮冷却、附件功率、泄漏、喷雾/CFD 或适航与排放认证级预测。

### UI 强制的研究范围与固定假设

以下是仪表盘和公共参数研究/有限速率入口采用的 **UI-enforced study limits**，用于限定当前研究界面，不表示普适物理有效域，也不取代代码级输入校验：

- 高度 0–15,000 m，飞行 Mach 数 0–0.9；
- 核心空气流量 **5–200 kg/s**，涵道比 0–20；
- FPR 1.01–2.2，OPR 2–60，TIT 1,000–1,800 K；
- 主燃区局部当量比 0.5–1.2，名义停留时间 0.1–50 ms；
- 参数图分辨率 21、31、41 或 61。

仪表盘没有燃油温度控件。燃油温度保留为 `TurbofanInputs` 的 fixed/default assumption：默认 **300 K**；代码级输入或导入算例可提供其他值（算例导入接受 200–500 K，并保留该值）。该假设会显示在界面并写入输入/假设 JSON。

有限速率扫描中的停留时间是名义值：它是反应器质量/质量流率目标；稳态求解后的反应器质量可能与平衡初始化状态略有差异，因此不能把该数值解释为真实燃烧室内每个流体微团的精确停留时间。相同说明会写入输入/假设 JSON。

## 离线运行与科学边界

环境成功创建并安装所需的可选机理后，可以断开网络再启动仪表板。运行期完全离线：项目运行时不会下载数据，也不会调用网络服务。请保留完整项目目录、`gas-turbine-cycle` Conda 环境和本地 `.local/mechanisms` 目录。

- A2NOx 是高温气相机理，适用于当前模型的高温气相化学边界，不涵盖发动机全尺度的所有生成、输运和损失过程。
- finite-rate 结果只表示所选机理与模型假设下的机理级趋势，不是认证排放结果，不能替代法规认证试验或经验证的工程排放模型。
- 未安装 HyChem 时，程序使用随 Cantera 提供的回退机理；回退机理不提供 NOx，因此界面和导出不会声称给出 NOx 结果。
- Plotly 交互图和 Matplotlib 论文图均在本地生成；论文图 PNG 固定为 600 dpi，同时支持 SVG 和 PDF。

若删除或移动 Conda 环境，则需要重新联网安装依赖；HyChem 只有在本地机理缺失且用户再次显式运行安装脚本时才会联网下载。

如果启动脚本提示找不到 Conda，请从 Anaconda Prompt 启动，或将 Conda 加入系统 `PATH`。如果提示环境不存在，请重新执行：

```powershell
conda env update --name gas-turbine-cycle --file environment.yml
```
