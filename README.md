# 变比热燃气轮机布雷顿循环科研仪表板

本项目是一个可在 Windows 上完全离线运行的 Streamlit 科研计算工具。热物性由 CoolProp 的 `HEOS::Air` 模型计算，交互分析使用 Plotly，论文级静态图使用 Matplotlib。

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

现在只需输入一个短命令：

```powershell
gtcycle
```

它会自动调用 gas-turbine-cycle Conda 环境并打开本地仪表板。

最方便的方式是双击：

```text
start_dashboard.bat
```

也可以在项目目录中执行：

```powershell
conda run --no-capture-output -n gas-turbine-cycle python -m streamlit run app.py --server.headless false
```

启动后，默认浏览器会打开本地 Streamlit 页面。页面地址通常为 `http://localhost:8501`。程序只在本机运行；关闭启动窗口或按 `Ctrl+C` 即可停止。

## 主要功能

- CoolProp 变比热热物性模型，工质采用 `HEOS::Air`。
- 压气机压比范围为 **2–60**。
- Plotly 交互式循环图、参数扫描图和能量分析图。
- Matplotlib 论文级静态图，可用于报告和科研展示。
- 压比—涡轮进口温度的 **61 × 61** 参数热图。
- 实际循环与理想循环对比，并显示热效率、净比功、压气机耗功、涡轮做功和背功比等指标。
- 支持导出计算数据 CSV，以及论文图 PNG（600 dpi）、SVG 和 PDF。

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
