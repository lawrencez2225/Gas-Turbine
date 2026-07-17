# 双转子分排涡扇、推进与复杂燃烧化学扩展设计

日期：2026-07-17  
状态：设计已由用户在对话中批准，等待书面规格复核

## 1. 目标

在现有变比热 Brayton 循环科研仪表板中新增一套独立的、可离线运行的双转子分排高涵道涡扇设计点模型。新模型必须覆盖：

- 风扇、核心压气机、高压涡轮和低压涡轮；
- 高压轴与低压轴功率平衡；
- 核心与涵道两个收敛喷管及 choke（临界流）判断；
- 出口动量推力、压力推力、冲压阻力、毛推力和净推力；
- 燃油空气比、耗油量、比推力、TSFC 和推进效率指标；
- Jet-A 高温平衡燃烧与按需有限速率燃烧化学；
- Plotly 交互分析和 Matplotlib 600 dpi 论文图；
- 安装时允许联网，安装完成后完全离线运行；
- 继续使用现有 gas-turbine-cycle Conda 环境和 gtcycle 启动命令。

原有四状态 Brayton 循环必须保持可用，原有 2–60 压比范围、图表、导出和测试不得被涡扇功能破坏。

## 2. 方案比较与选择

### 方案 A：并行新增设计点涡扇求解器（采用）

保留现有 Brayton 求解器，在同一 Python 包中新增边界清晰的涡扇部件、燃烧、喷管、推力和界面模块。涡扇采用给定核心流量、反推喷管所需面积的一维设计点模型。

优点：

- 不改变原有 CycleInputs、CycleResult 和 solve_cycle 接口；
- 开放式推进系统与闭式 Brayton 展示不会混用能量定义；
- 可独立测试轴功率、化学守恒、喷管临界流和推力账本；
- 能在没有真实部件特性图和固定喷管几何时保持物理表述诚实。

代价是新增模块较多，但这些模块分别只有一个明确职责。

### 方案 B：直接扩展现有四状态求解器（不采用）

把风扇、燃烧和喷管字段继续加入现有 CycleInputs/CycleResult。

初期文件数量少，但会把单位循环空气质量的闭式循环与多股质量流的开放式推进系统耦合在一起，破坏现有状态编号、能量 Sankey、参数扫描和测试假设。

### 方案 C：完整固定几何非设计点发动机（暂不采用）

加入压气机/风扇/涡轮特性图、转速线、喘振边界、喷管固定面积和多变量匹配。

该方案需要具体发动机的部件图和几何数据；在没有这些数据时，结果会依赖人为假设。它适合作为后续独立阶段，不属于本次扩展。

## 3. 安装与离线约束

Cantera 3.2 作为 Python/Conda 库直接安装到现有 gas-turbine-cycle 环境，不安装独立桌面应用，不启动后台服务。

environment.yml 增加：

- cantera=3.2.*

Cantera 的 Windows、Python 3.12 构建由 conda-forge 提供。安装后 Python 模块、动态库和数据都在 Conda 环境内，运行不访问网络。

复杂航空燃烧采用 Stanford HyChem A2NOx skeletal 机理：

- 燃料：Jet-A A2 / POSF10325；
- 机理类型：高温 HyChem + Glarborg NOx；
- 71 个物种；
- 当前文件转换后预期为 538 个 Cantera reaction objects；
- 含 NO、NO2 和 N2O 等氮化学；
- 不含 NTC 低温化学。

HyChem 下载文件只有版权声明和引用要求，没有明确再分发许可证。因此：

1. 项目不向 GitHub 提交 CTI 或转换后的 YAML；
2. 安装脚本从 Stanford 官方地址下载到本机数据目录；
3. 下载后核对文件大小 116044 bytes 和 SHA-256：
   5618ae19b95d7f82a8814ddde5f7f00fcceb8f2f980372f993246efbb76aeeaa；
4. 使用 Cantera 3.2 自带 cti2yaml 并指定 UTF-8，转换为本地 YAML；
5. 本地机理目录加入 .gitignore；
6. README 和燃烧页面显示机理出处、适用范围和论文引用；
7. 运行时绝不自动联网。机理缺失时显示明确的安装修复命令。

Cantera 内置 nDodecane_Reitz.yaml 可作为离线备用机理，但它不含 NOx 物种。备用模式必须禁用 NOx 输出并明确说明限制。

参考：

- Cantera Conda 安装：https://www.cantera.org/stable/install/conda.html
- Cantera CTI 转 YAML：https://cantera.org/stable/userguide/legacy2yaml-tutorial.html
- HyChem Cantera 机理：https://web.stanford.edu/group/haiwanglab/HyChem/pages/download_cantera.html
- HyChem A2 NOx 验证：https://web.stanford.edu/group/haiwanglab/HyChem/performance/NOx/A2_NOx.html

## 4. 总体架构

### 4.1 保留模块

以下模块维持现有职责和公开接口：

- models.py
- thermodynamics.py
- cycle.py
- analysis.py
- paths.py
- figures.py
- exports.py
- cli.py

现有 figures.py 已较大且存在重复定义，不再向其中加入涡扇图。

### 4.2 新增模块

新增 turbofan_models.py：

- TurbofanInputs
- FlowStation
- CombustionResult
- SpoolBalance
- NozzleResult
- ThrustBreakdown
- TurbofanMetrics
- TurbofanResult

新增 atmosphere.py：

- ISA 对流层/低平流层环境状态；
- 海拔、静温、静压、密度和声速；
- 手动环境状态覆盖。

新增 turbomachinery.py：

- 来流静态到总态转换；
- 进气道总压恢复；
- 风扇和核心压气机；
- HPT/HPC 与 LPT/风扇功率匹配；
- 机械效率与状态验证。

新增 combustion.py：

- Cantera 后端协议和本地机理定位；
- 给定压气机出口与目标 TIT，反求总体燃油空气比；
- 定压绝热/带热损失平衡燃烧；
- 冻结组分的燃气状态求解；
- 主燃区 PSR、稀释空气混合和停留时间扫描；
- 物种、元素、能量和排放趋势结果。

新增 propulsion.py：

- 空气和燃气的变量物性收敛喷管；
- choke 判定；
- 出口速度、马赫数、静压、密度和面积；
- 两股喷流的推力账本。

新增 turbofan.py：

- 按流路串联各部件；
- 汇总质量、功率、热力和推进指标；
- 只返回结果与问题码，不负责绘图或 Streamlit。

新增 turbofan_analysis.py：

- BPR/FPR、OPR/TIT 和飞行工况参数研究；
- 有效工况掩码；
- 不调用有限速率反应器。

新增 turbofan_figures.py：

- 全部涡扇 Plotly 图；
- 全部涡扇 Matplotlib 论文图；
- 绘图层不重新求解物理。

新增 turbofan_ui.py：

- Streamlit 输入、帮助文字、状态表和标签页；
- 有限速率分析按钮；
- 下载与图像导出。

app.py 只增加模式路由：

- 简单 Brayton 循环（默认）
- 双转子分排涡扇

gtcycle 仍启动同一个 app.py。

## 5. 发动机流路与状态编号

采用以下标准站位：

    0 环境静态
      → 2 进气道出口 / 风扇入口总态
      → 13 风扇出口
          ├→ 17 涵道喷管入口 → 18 涵道喷管出口
          └→ 25 核心压气机入口
                → 3 核心压气机出口
                → 4 燃烧室出口 / HPT 入口
                → 45 HPT 出口
                → 5 LPT 出口
                → 7 核心喷管入口
                → 8 核心喷管出口

13 与 25 在第一版没有 booster 时具有相同总温和总压，但保留两个标签以明确分流位置。

以核心空气流量 \(\dot m_c\) 为质量基准：

\[
\dot m_b=\alpha\dot m_c
\]

\[
\dot m_g=(1+f)\dot m_c
\]

其中 \(\alpha\) 为涵道比，\(f=\dot m_f/\dot m_c\) 为燃油空气比。

第一版不加入引气、涡轮冷却气、附件功率和漏气。界面和结果说明必须明确这些边界。

## 6. 输入、默认值和范围

### 6.1 飞行工况

- 高度：0–15000 m，默认 0 m；
- 飞行马赫数：0–0.9，默认 0；
- 环境模式：ISA 或手动静温/静压；
- 进气道总压恢复：0.85–1.00，默认 0.995。

提供“海平面静止”和“11000 m / M=0.8 巡航”两个快捷预设。

### 6.2 发动机设计点

- 核心空气流量：1–500 kg/s，默认 50 kg/s；
- 涵道比 BPR：0–20，默认 8；
- 风扇压比 FPR：1.01–2.2，默认 1.5；
- 总压比 OPR：2–60，默认 30；
- 涡轮进口总温 TIT：1000–1800 K，默认 1700 K。

涡扇模式中的 OPR 定义为：

\[
OPR=P_{t3}/P_{t2}
\]

核心压气机压比由下式得到：

\[
\pi_{HPC}=OPR/FPR
\]

必须满足 OPR > FPR。

原 Brayton 模式的 pressure_ratio 含义和 2–60 范围不变。

### 6.3 部件参数

- 风扇、HPC、HPT、LPT 等熵效率：0.70–1.00；
- 高、低压轴机械效率：0.95–1.00；
- 燃烧室总压恢复：0.85–1.00，默认 0.95；
- 燃烧效率：0.90–1.00，默认 0.99；
- 核心与涵道管道总压恢复：0.85–1.00；
- 核心与涵道喷管效率：0.85–1.00；
- 燃料入口温度：250–400 K，默认 300 K。

### 6.4 有限速率化学参数

- 主燃区局部当量比：0.5–1.2，默认 0.8；
- 主燃区停留时间：0.1–20 ms，默认 2 ms；
- 停留时间扫描：对数坐标；
- 稀释/二次空气由总体 FAR 和主燃区当量比推导；
- 有限速率模型只在用户按下计算按钮后运行。

## 7. 热力与部件计算

### 7.1 来流与进气道

环境静态状态由 ISA 或用户输入给出。来流速度：

\[
V_0=M_0a_0
\]

总焓：

\[
h_{t0}=h_0+\frac{V_0^2}{2}
\]

通过变量物性等熵关系求理想总压，再应用进气道总压恢复得到 \(P_{t2}\)。绝热进气道保持总焓不变。

### 7.2 风扇和压气机

压缩部件使用变量物性等熵效率：

\[
h_o=h_i+\frac{h_{os}-h_i}{\eta_c}, \qquad s_{os}=s_i
\]

风扇功按全部空气流量计算，统一换算为每 kg 核心空气：

\[
w_F=(1+\alpha)(h_{13}-h_2)
\]

核心压气机功：

\[
w_{HPC}=h_3-h_{25}
\]

### 7.3 燃烧室

燃烧室出口压力：

\[
P_{t4}=\pi_bP_{t3}
\]

把压气机出口的 \(T_{t3},P_{t4}\) 传给 Cantera，在 Cantera 内完成空气、POSF10325 和产物的全部焓平衡。不得直接相加 CoolProp 与 Cantera 的绝对焓，因为两者参考态不同。

对 \(f\) 使用有界求根，使 Cantera 平衡燃烧温度等于目标 TIT。Cantera 物种焓已包含生成焓，不再额外把 \(fLHV\) 加到产物焓。

燃烧效率低于 1 时，以排出气体的热损失处理：

\[
q_{loss}=(1-\eta_b)fLHV
\]

该热损失在 Cantera 混合物总焓中扣除。LHV 同时只用于效率分母和报告，默认 Jet-A A2 LHV 为 43.1 MJ/kg。

### 7.4 双转子功率平衡

高压轴：

\[
\eta_{m,H}(1+f)(h_4-h_{45})=w_{HPC}
\]

低压轴：

\[
\eta_{m,L}(1+f)(h_{45}-h_5)=w_F
\]

先由功率平衡得到实际出口焓，再由涡轮效率：

\[
\eta_t=\frac{h_i-h_o}{h_i-h_{os}}
\]

得到目标等熵出口焓。对 \(\log P_o\) 求根，获得实际出口总压。

HPT、LPT 和核心喷管采用冻结燃烧产物组分。涡轮内不重新做瞬时化学平衡。

## 8. 收敛喷管与 choke

核心喷管使用 Cantera 冻结组分物性，涵道喷管使用 CoolProp 空气物性。两者实现同一个喷管后端协议。

对入口总态 \((h_t,P_t,s_t,Y)\) 和候选出口压力 \(p\)：

\[
h_{es}=h(s_t,p,Y)
\]

\[
h_e=h_t-\eta_n(h_t-h_{es})
\]

\[
V_e=\sqrt{2(h_t-h_e)}
\]

由实际出口状态得到冻结声速 \(a_e\)，定义：

\[
R(p)=V_e-a_e
\]

算法：

1. 若 \(P_t\le p_0\)，返回 NO_AVAILABLE_NOZZLE_PRESSURE_RATIO；
2. 先令 \(p_e=p_0\) 计算出口马赫数；
3. 若 \(M_e<1\)，喷管未 choke，\(p_e=p_0\)，压力推力为零；
4. 若 \(M_e\ge1\)，对 \(\log p\) 求 \(R(p^*)=0\)，令 \(p_e=p^*\)、\(M_e=1\)；
5. 由给定设计点质量流量反求出口面积：

\[
A_e=\frac{\dot m}{\rho_eV_e}
\]

这是一维设计点的“所需出口面积”，不是固定几何非设计点模型。

定比热理想气体测试中，结果必须退化为：

\[
\frac{p^*}{P_t}
=
\left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}
\]

## 9. 推力账本与性能指标

出口毛动量推力：

\[
F_{mom,gross}
=(1+f)\dot m_cV_8+\alpha\dot m_cV_{18}
\]

压力推力：

\[
F_p=(p_8-p_0)A_8+(p_{18}-p_0)A_{18}
\]

毛推力：

\[
F_{gross}=F_{mom,gross}+F_p
\]

冲压阻力：

\[
D_{ram}=(1+\alpha)\dot m_cV_0
\]

净动量推力：

\[
F_{mom,net}=F_{mom,gross}-D_{ram}
\]

净推力：

\[
F_{net}=F_{gross}-D_{ram}
\]

燃料入口轴向动量忽略。界面同时显示以上六项，不使用没有限定词的“总推力”。

耗油量：

\[
\dot m_f=f\dot m_c
\]

TSFC：

\[
TSFC=\frac{\dot m_f}{F_{net}}
\]

换算成 kg/(kN·h) 时乘 \(3.6\times10^6\)。

比推力：

\[
F_s=\frac{F_{net}}{(1+\alpha)\dot m_c}
\]

推进指标包括：

- 喷流功率；
- 热效率；
- 推进效率；
- 总效率；
- 高、低压轴功率残差。

在静止工况 \(V_0=0\) 时，推进效率和总效率按定义为 0；界面解释这是定义结果，不是求解错误。

## 10. 双层燃烧化学

### 10.1 循环性能层

主发动机求解和参数扫描采用定压、定焓平衡燃烧：

- 反求达到目标 TIT 所需总体 FAR；
- 考虑高温解离和产物组分变化；
- 输出主要产物摩尔分数与质量分数；
- 涡轮和核心喷管随后冻结组分；
- 平衡结果可按输入状态缓存。

### 10.2 有限速率分析层

有限速率页采用：

1. Jet-A A2 与主燃区空气进入定压完全搅拌反应器；
2. 主燃区空气比例由总体 FAR 和局部当量比推导；
3. 以平衡燃烧产物作为着火分支初值；
4. 按给定停留时间积分到稳态或规定终止条件；
5. 与剩余二次/稀释空气绝热混合；
6. 输出停留时间对温度、CO、未燃燃料和 NOx 的影响。

输出包括：

- 温度和总放热率；
- CO2、H2O、O2、CO、H2、POSF10325；
- NO、NO2、N2O；
- 主要反应的净反应速率或放热贡献；
- 各物种的湿基/干基浓度；
- 透明定义的物种排放指数。

这些结果标记为“高温、气相、均匀反应器的机理级趋势”，不得标记为真实发动机认证排放。模型不包含喷雾、蒸发、空间混合、火焰筒流场和壁面传热。

有限速率反应器不参与整张二维参数扫描，也不在 Streamlit 每次重绘时自动运行。

## 11. Streamlit 页面

侧边栏顶部增加模型选择。默认仍为简单 Brayton 循环。

涡扇模式包含六个标签页：

1. 发动机总览
   - 净推力、比推力、TSFC、FAR、OPR、效率；
   - 流路示意和标准站位表；
   - 工况有效性与假设。

2. 推力与喷管
   - 冷、热喷管 choke 状态；
   - 出口马赫数、静压、速度、面积；
   - 毛动量、压力、冲压和净推力瀑布图。

3. 双转子功率
   - HPT/HPC 与 LPT/风扇功率匹配；
   - 机械损失和相对残差；
   - 双轴功率 Sankey。

4. 燃烧化学
   - 平衡组成；
   - 有限速率计算按钮；
   - 停留时间、温度、CO 和 NOx 图；
   - 机理来源与适用范围。

5. 参数研究
   - BPR/FPR 比推力和 TSFC；
   - OPR/TIT 净推力和 TSFC；
   - 高度/马赫数性能；
   - 默认 31×31，可选 21×21、41×41、61×61；
   - 所有无效点使用掩码并显示问题码统计。

6. 论文图与导出
   - Matplotlib 论文图；
   - PNG 默认 600 dpi；
   - SVG、PDF 和 CSV。

## 12. 图表

Plotly 交互图：

- 发动机站位总温/总压图；
- 推力分量 waterfall；
- 两个喷管的 \(P_t,p^*,p_e,p_0,M_e\) 工作点；
- 双轴功率 Sankey；
- 平衡产物主要/痕量组分图；
- 停留时间–温度/CO/NOx 图；
- BPR–FPR 与 OPR–TIT 性能等值图。

Matplotlib 论文图：

- 站位总温/总压；
- 推力分解；
- 双轴功率平衡；
- 主要与痕量燃烧组分；
- TSFC/比推力参数图。

没有喷管几何轮廓或 CFD 数据时，不绘制看似真实的喷管内部轴向分布。

## 13. 数据导出

导出内容包括：

- 输入与假设 JSON/CSV；
- 全部站位状态；
- 两根轴的功率账本；
- 冷热喷管状态；
- 推力分解；
- 性能指标；
- 平衡组分；
- 有限速率停留时间扫描；
- 参数图原始网格与有效性掩码。

现有 exports.py 的内存导出和 600 dpi 逻辑继续复用。

## 14. 错误处理

所有物理失败返回稳定的问题码，不把 NaN 或貌似合理的数值当作有效结果。至少覆盖：

- INVALID_OPR_OR_FPR
- COMBUSTION_FAR_NOT_BRACKETED
- COMBUSTION_MECHANISM_MISSING
- COMBUSTION_EQUILIBRIUM_FAILED
- FINITE_RATE_NOT_CONVERGED
- HPT_INSUFFICIENT_ENTHALPY
- LPT_INSUFFICIENT_ENTHALPY
- TURBINE_PRESSURE_NOT_BRACKETED
- NO_AVAILABLE_NOZZLE_PRESSURE_RATIO
- NOZZLE_CRITICAL_STATE_NOT_BRACKETED
- NON_POSITIVE_NET_THRUST
- MASS_BALANCE_RESIDUAL
- SPOOL_POWER_RESIDUAL
- ELEMENT_BALANCE_RESIDUAL
- ENERGY_BALANCE_RESIDUAL

二维扫描只掩蔽无效点；单点页面显示中文解释和纠正建议。

## 15. 测试策略

新增独立测试文件：

- test_atmosphere.py
- test_turbomachinery.py
- test_combustion.py
- test_propulsion.py
- test_turbofan.py
- test_turbofan_analysis.py
- test_turbofan_figures.py

关键验收：

1. 定 \(c_p,\gamma\) 假物性与解析压气机、涡轮和临界压比一致；
2. 高、低压轴功率相对残差小于 \(10^{-9}\)；
3. 未 choke 时 \(p_e=p_0,F_p=0,M_e<1\)；
4. choke 时 \(M_e=1,p_e>p_0,\dot m=\rho A V\)；
5. 毛推力、冲压阻力和净推力恒等式严格闭合；
6. TSFC 单位换算正确；
7. 燃烧质量、元素和能量守恒；
8. 目标 TIT 误差小于 0.1 K；
9. 核心流量成倍时推力和耗油量同比缩放，TSFC 与比推力不变；
10. \(M_0=0\) 时冲压阻力为零；
11. \(\alpha=0,FPR=1\) 时退化为核心发动机；
12. Cantera A2NOx 转换后确认 71 个物种，并以实际打印的反应数为准；
13. 旧 Brayton 测试全部继续通过；
14. Streamlit 默认模式仍通过旧页面烟雾测试，涡扇模式新增烟雾测试；
15. Plotly 和 Matplotlib 图层只消费结果，不重新求解。

默认海平面静止点只做量级检查：应有正净推力，50 kg/s 核心流量与 BPR=8 时推力处于 \(10^2\) kN 量级，TSFC 通常处于几十 kg/(kN·h) 量级。量级检查不作为精确回归值。

## 16. 性能与缓存

- 原 Brayton 61×61 扫描保持不变；
- 涡扇二维图默认 31×31，最高 61×61；
- 平衡燃烧结果按不可变输入缓存；
- Cantera Solution 是可变对象，不作为无锁的跨会话全局对象共享；
- 单次扫描内复用后端，但每个会话/任务保持独立；
- 有限速率 PSR 只计算当前选定工况和停留时间序列；
- 页面显示计算进度、有效点数量和缓存命中状态。

## 17. 本次明确不做

- 固定几何的完整非设计点匹配；
- 风扇、压气机和涡轮真实特性图；
- 喘振裕度和转速控制；
- 混排喷管、加力燃烧室和反推；
- 引气、涡轮冷却、附件功率和泄漏；
- 喷雾雾化、液滴蒸发、CFD 火焰结构；
- 适航或排放认证级预测。

这些内容以后应分别设计，不能通过增加几个经验系数伪装成本次模型已经具备。

## 18. 完成标准

本扩展完成时必须同时满足：

- Cantera 安装在现有 Conda 环境；
- 本机已下载、校验并转换 HyChem A2NOx，断网后仍可运行；
- gtcycle 同时可进入 Brayton 和涡扇模式；
- 默认涡扇工况有效；
- 两根轴功率、质量、元素和能量残差满足测试阈值；
- 两个喷管正确区分 choke 与未 choke；
- 推力分解、净推力、TSFC 和效率定义在界面可追溯；
- 平衡化学和有限速率化学均可用；
- Plotly 与 600 dpi Matplotlib 双系统均完成；
- 所有新旧自动测试通过；
- README 包含首次联网安装与后续离线使用说明。
