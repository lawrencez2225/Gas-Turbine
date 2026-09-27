# 中英界面与教材术语

来源为用户提供的 Imperial College London *Aircraft Engine Technology
2025–26* 讲义 `AET-Notes_2025-2026.pdf`。以下为 PDF 自然页码；教材原文件
和页面截图不随项目分发。英文说明是针对本程序的改写，不是整页教材翻译。

| 中文 | 英文界面术语 | 教材对应 |
| --- | --- | --- |
| 总温、总压 | Stagnation temperature / pressure | 第 3 讲，63–67 页 |
| 静温、静压 | Static temperature / pressure | 第 3 讲，62–73 页 |
| 堵塞、未堵塞 | Choked / unchoked | 第 3 讲，70–72 页 |
| 理想、非理想循环 | Ideal / non-ideal cycle | 第 4 讲，75–93 页 |
| 涡轮进口温度 | Turbine entry temperature (TET) | 第 4 讲，93 页 |
| 总推力、净推力 | Gross thrust / net thrust | 第 2 讲，55 页 |
| 冲压阻力、入口动量阻力 | Ram drag / inlet-momentum drag | 第 2 讲，55 页 |
| 推进效率、热效率、总效率 | Propulsive / thermal / overall efficiency | 55–56 页 |
| 耗油率 | Specific fuel consumption (SFC / TSFC) | 56、120 页 |
| 核心流、外涵流 | Core stream / bypass stream | 第 6 讲，116–131 页 |
| 涵道比、低压轴功率 | Bypass ratio / LP shaft power | 第 6 讲，126 页 |

## 不能因为翻译而改变的约定

- 总参数采用发动机参考系；喷管出口温度、压力明确为静参数。
- TSFC 是燃油质量流率除以净推力。程序用 TSFC 明确区别于轴功发动机的
  功率比油耗；显示单位仍为 kg/(kN h)。
- 比推力必须说明归一化质量流率。本程序以总进气流率归一化的结果，不能
  冒称教材第 126 页“单位核心流率推力”。两者数值不应直接互换。
- “Fully expanded”表示出口静压等于环境压力；它不等于“unchoked”。
  理想完全膨胀参照若为超声速，需要适当的收敛—扩张几何。
- 变物性、Cantera 燃烧化学和有限速率均相反应器属于扩展，不能声称逐项
  复现讲义或 GasTurb 的发动机性能。英文用 Extended 而非 Real/Validated。
- 已记录的教材勘误仍按正确物理定义处理，不因“按照教材”而恢复印刷错误。
  详见 [模型方程与勘误](aet-teaching.md)。

## 实现范围

`i18n.py` 只负责两个语言文本的选择。语言保存在当前 Streamlit 会话；
选择项内部值、工况模型字段和数值求解器不依赖语言。图表语言显式传入，
独立调用绘图 API 时保留原有英文默认值。切换语言不联网，也不修改用户的
Conda 环境、系统语言或作者的第三方仓库。
