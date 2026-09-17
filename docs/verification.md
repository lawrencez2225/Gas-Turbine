# 数值验证的依据和边界

本项目新增的是 verification（方程实现验证），不是用发动机测量数据进行的 validation。
没有给定型号发动机的测量误差，也不声明 Cantera/HyChem 排放预测达到工程精度。

## 独立参考路径

`verification.analytic_reference` 直接计算闭式公式，不调用 `compress_flow`、
`expand_turbine_for_load`、`solve_converging_nozzle` 或整机求解器。
另一条路径调用现有整机求解器，但注入定比热物性和简化热加入后端，使假设相同。

空气 cp = 1004.5 J/(kg K)、gamma = 1.4；燃气 cp = 1150 J/(kg K)、gamma = 1.33。
采用手动环境、无燃油显热、两股流理想收敛喷管（喷管效率 1），保留部件效率和压损。
油气比为 `(cp_g*T4-cp_a*T3)/(eta_b*LHV-cp_g*T4)`。
压气机温升用等熵温压关系和等熵效率；涡轮按轴功率、燃气质量流量和机械效率闭合。
喷管临界压比为 `(2/(gamma+1))**(gamma/(gamma-1))`，超出背压条件时 M=1。
总净推力为两股出口动量流和压力推力之和，减去入口空气动量流。

NASA Glenn 的公开方程依据：

- [等熵流动关系](https://www.grc.nasa.gov/www/k-12/airplane/isentrop.html)
- [发动机推力与喷管速度](https://www.grc.nasa.gov/WWW/K-12/BGP/thsum.html)
- [包含压力项的一般推力方程](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/thrust-force/)

这些资料提供公式，不是三组工况的实验数据来源。三组工况是本项目明确构造的数值测试。

## 工况和判断标准

海平面静止、216.65 K / 22632 Pa / M=0.8 巡航、低风扇压比 FPR=1.1 / BPR=2 / M=0.3。
各有 25 项对照：站位温压、油气比、两根轴需求功、喷管速度/面积/压力推力/阻塞状态、净推力、TSFC。
包括阻塞与非阻塞涵道喷管；零压力推力仅用绝对误差判断。
通过条件为 `abs(computed-reference) <= 1e-8 + 1e-7*abs(reference)`。

这能发现单位、站位、轴功率、动量/压力推力和数值求根的实现错误；不能验证变比热数据库、
燃烧化学真实性、喷雾混合、固定几何匹配或非设计点部件性能。

## 2026-09-17 本机记录

75 项解析对照通过。16 点真实 HyChem 小网格测试：单进程 1.61 s、双进程 1.36 s，
三个指标在 rtol=atol=1e-10 的条件下相同（含无效掩码）。这是单次小样本计时，
启动成本和机器负载都会影响结果，不保证大网格或其他机器获得相同加速比。
