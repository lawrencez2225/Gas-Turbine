# 变比热燃气轮机布雷顿循环科研仪表板

本项目是一个可在 Windows 上完全离线运行的 Streamlit 科研计算工具。热物性由 CoolProp 的 `HEOS::Air` 模型计算，交互分析使用 Plotly，论文级静态图使用 Matplotlib。

## 首次安装（可以联网）

首次安装需要联网下载 Conda/Python 依赖。请先安装 Anaconda 或 Miniconda，然后在 **Anaconda Prompt** 或 PowerShell 中进入本项目目录并执行：

```powershell
conda env create -f environment.yml
```

该命令会创建名为 `gas-turbine-cycle` 的独立环境。安装完成后，程序运行不再需要联网；CoolProp 物性计算、Plotly 交互图、Matplotlib 论文图和文件导出均在本机完成，不依赖在线 API 或 CDN。

## 启动

现在只需输入一个短命令：

```text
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

## 离线使用说明

环境成功创建后，可以断开网络再启动仪表板。项目运行时不会下载数据，也不会调用网络服务。请保留完整项目目录和 `gas-turbine-cycle` Conda 环境；若删除或移动 Conda 环境，则需要重新联网安装。

如果启动脚本提示找不到 Conda，请从 Anaconda Prompt 启动，或将 Conda 加入系统 `PATH`。如果提示环境不存在，请重新执行：

```powershell
conda env create -f environment.yml
```
