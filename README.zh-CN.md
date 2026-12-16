<p align="center"><a href="README.md" lang="en">English (default)</a> · <strong>简体中文</strong></p>

<p align="center">
  <img src=".github/assets/disclosure-cover.zh-CN.svg" alt="Financial ABM 政策作战台：谁会漂绿，为什么？政策与市场共同作用下的 ESG 转型，一个可审计的多智能体人工市场。右侧企业球为结构示意，不是实时数据。" width="100%">
</p>

<p align="center">
  <a href="https://github.com/kanzaler123/financial-ABM/actions/workflows/tests.yml"><img src="https://github.com/kanzaler123/financial-ABM/actions/workflows/tests.yml/badge.svg?branch=master" alt="代码测试状态，不代表模型验收"></a>
  <a href="https://github.com/kanzaler123/financial-ABM/actions/workflows/showcase.yml"><img src="https://github.com/kanzaler123/financial-ABM/actions/workflows/showcase.yml/badge.svg?branch=master" alt="GitHub 展示构建状态"></a>
  <a href="https://kanzaler123.github.io/financial-ABM/"><img src="https://img.shields.io/badge/在线试玩-政策作战台-2563eb?style=flat" alt="在线政策作战台"></a>
  <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081"><img src="https://img.shields.io/badge/工作论文-SSRN_7640081-b45309?style=flat" alt="SSRN 工作论文"></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat" alt="MIT 许可"></a>
</p>

<h3 align="center">查出更多造假者，反而可能让整个市场更脏。</h3>

<p align="center">
  <b>拨动监管旋钮，看 200 家策略型企业、1,000 名演化投资者与 4 家鉴证机构实时博弈：真实改善，还是把漂绿转移到执法最薄弱的角落？</b><br>
  一个可审计、全预注册的开源多智能体人工金融市场——一份 JSON 即可切换至 ESG、<b>AI-washing</b>、碳声明或公司披露场景。
</p>

<p align="center">
  <a href="https://kanzaler123.github.io/financial-ABM/"><b>▶ 打开在线政策作战台</b></a> ·
  <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081"><b>阅读论文（SSRN）</b></a> ·
  <a href="#四大反直觉悖论与两套破局机制"><b>核心悖论与破局</b></a> ·
  <a href="#30-秒上手"><b>30 秒本地跑起来</b></a> ·
  <a href="#gpu-与纯-cpu-批量加速"><b>GPU / CPU 引擎</b></a> ·
  <a href="#校准状态与科学边界"><b>校准与边界</b></a>
</p>

<p align="center">
  <a href="https://kanzaler123.github.io/financial-ABM/"><img src=".github/assets/policy-desk-demo.gif" alt="透明度从 0.10 提高到 0.70 时的政策作战台：代表虚报的橙色企业逐渐变少，接近门槛时消失，企业球变成代表真实改善的蓝色。" width="88%"></a><br>
  <sub><b>直观看到相变发生：</b>当透明度跨过 τ* ≈ 0.57，代表漂绿的橙色企业迅速清零，整个企业球翻转为代表真实改善的蓝色。此为浏览器端决策层简化回放（非完整市场研究结果）——<a href="https://kanzaler123.github.io/financial-ABM/">点开页面自己拖动杠杆。</a></sub>
</p>

---

## 一览亮点

| 实验规模与纪律 | 形式化理论 | 在线交互 + 硬件加速 | 领域可插拔 |
|---|---|---|---|
| **11,000+ 场 14 年模拟市场**，覆盖 14 项预注册配对种子实验（MAS 升级 `40/41` 项 Holm 校正主假设获支持，`1` 项诚实记为未定） | **6 条正式命题**，打通检查博弈、贝叶斯 RMAB-Stackelberg 水填求解、翻转分岔与局部可观测鉴证 | **免安装网页作战台**（面板 ①–④）+ 统一 **0-ULP NumPy / Numba CPU / PyTorch GPU** 批量计算引擎 | **一份 JSON 换一个领域**——核心代码零 ESG 词汇且由测试强制守护（内置 [ESG](configs/domains/esg.json)、[AI-washing](configs/domains/ai_washing.json)、[WBA 社会维度](configs/domains/wba_social_2023.json)） |

---

## 四大反直觉悖论与两套破局机制

**核心发现：** *漂绿不会在更严的规则下凭空消失，而是沿着制度缝隙流向执法最弱的地方（合规套利，Compliance Arbitrage）。*

### 直觉为何会反噬（合规套利）

| 看似合理的监管直觉 | 人工市场里实际发生了什么 | 关键数据 |
|---|---|---|
| **盯紧大企业或分数跳升去查**<br>*(阶段 E.1，450 个世界)* | **命中率悖论。** 公开按市值（`V`）或跳升（`J`）核查把查处命中率从 `28%` 翻倍拉到 `50% / 69%`，但等权真实 ESG **反而下降**——大企业收敛后漂绿涌向小企业（`5% → 35%`），或把单次虚报精准压在跳升门槛之下。规则不公开时则与随机核查无显著差异。 | **`−0.191 SD`**（`V`）<br>**`−0.136 SD`**（`J`）对比随机 |
| **强制第三方鉴证，允许企业自选机构**<br>*(阶段 E.2，540 个世界)* | **机构套利逃逸与 100× 震荡周期。** 放开自选后，被鉴证企业 **96.9%** 的漂绿决策涌向当年最宽松的机构，吃掉随机指派四分之三的收益；而把鉴证方连带责任盲目拉到 `100×` 反而不如 `16×`（`+0.232` vs. `+0.273 SD`），因为内生质量进入震荡周期。 | **`96.9%`** 漂绿流向最宽松机构<br>**`−0.199 SD`** 对比指派 |
| **提高法定定额罚款上限**<br>*(阶段 F，1,770 个世界)* | **上限与旧案幻觉。** 按《证券法》1000 万元/案上限基准（仅约沪深 300 中位市值的 0.01%），大企业 **66%** 的决策在漂绿，小企业仅 **6%**；即便罚金涨到 `8×`，一案一罚下仍有 `12.5%` 漂绿（改为每份虚假报告各罚一笔后才降至 `0.8%`）。 | **`66% vs. 6%`** 大小企业差距<br>**`12.5%`** 8× 一案一罚残留 |
| **没有投资者偏好，单靠罚款与监管**<br>*(阶段 F & J)* | **市场偏好是发动机。** 原股价融资合同下，影响力投资者推动 `+0.79 SD` 真实改善；去掉投资者 ESG 偏好后，企业既不改善也不漂绿，*全部*测试政策同时失效。 | **`+0.79 SD`** 市场偏好引擎<br>**`0`** 零偏好下政策净效 |

### 两套轻量级破局机制

理论推导见 [Propositions 3–6](docs/disclosure_dynamic_propositions.md)，已在 7 组互不重叠种子的预注册确认性实验中核验（契约 §§29–32，2,250 次运行，种子 `71001–77030`）：

1. **纯公开贝叶斯 RMAB-Stackelberg 前瞻核查（`S_obs`）—— 同预算反败为胜。**
   仅用公开核查历史，通过 $O(NG\log(NG))$ 上凹包络水填求解器制定公开核查承诺：相对随机核查 **`+0.120 SD`**、相对市值定向 **`+0.313 SD`**、相对跳升定向 **`+0.257 SD`**、相对隐藏最优清案 **`+0.128 SD`**（命中率仅 `23.8%` 对 `92.1%`，再次印证命中率悖论），同时降低模型私营成本（`−0.49 bp`）。简化成 **3 比特（`G = 8` 档）公开风险菜单**即可保留 **72.0%** 收益。
2. **运行时审查滞回（`γ = 0.7`）—— 局部可观测盲区里的“合规免费午餐”。**
   现实中鉴证机构只能看到自己查出的虚报和监管罚单（存在 `50.5×` 监控盲区）。不禁止企业自选、仅给鉴证审查加入记忆滞回，就能同时治住高责任震荡和自选逃逸：漂绿由 **`26.7% → 3.2%`**，且企业+鉴证总资源成本**反而下降 `−2.89 bp`**（`5.55 → 2.66 bp`）。在经验估计的持久动态 `Q` 下，其净收益超过静态透明度 **3 倍以上**；迁移到非 ESG 的 [**AI-washing**](configs/domains/ai_washing.json) 市场后，漂绿从 **`57.6% → 4.4%`**，反超透明度 **`+0.268 SD`**。

> [!IMPORTANT]
> **科学诚实声明：** 以上全部结论以模型假设为条件。政策*方向*在各类稳健性检验中高度稳定，但具体*效应量级*在经验评级持久性下会明显收缩——引用数值前请先阅读[校准状态与科学边界](#校准状态与科学边界)。

---

## 人工市场如何运转

```mermaid
flowchart LR
    INV["1,000 名投资者<br/>利润导向 PM · 影响力 II<br/>按季度相互模仿演化"] -->|买卖订单| MKT["做市商与准订单簿<br/>价格发现 · 市值 P_i<br/>融资溢价"]
    MKT -->|融资收益 B_i| FIRM["200 家分档企业<br/>真实改善 · 漂绿 · 维持<br/>连续 NPV / 在线经验学习"]
    FIRM -->|"公开信号 g_i + (1−τ)x_i"| INV
    REG["监管者<br/>透明度 τ · 罚款 · 核查<br/>随机 / V·J / 贝叶斯 Stackelberg"] -->|核查与罚款| FIRM
    REG -->|透明度 τ| INV
    REG -.->|连带责任 L · 滞回 γ · 底线 a_min| ASS["4 家策略型鉴证机构<br/>完全或 50.5× 局部可观测<br/>指派 · 自选 · 轮换"]
    ASS -.->|发布前检查与收费| FIRM
    classDef mkt fill:#f6f5f1,stroke:#78716c,color:#0b0b0b
    classDef agent fill:#eff6ff,stroke:#2563eb,color:#0b0b0b
    classDef reg fill:#f5f3ff,stroke:#6d28d9,color:#0b0b0b
    classDef ass fill:#fff7ed,stroke:#c2410c,color:#0b0b0b
    class MKT mkt
    class INV,FIRM agent
    class REG reg
    class ASS ass
```

| 参与者 | 机制设计 | 对应博弈论基准 |
|---|---|---|
| **投资者（1,000）** | 利润导向（`PM`）+ 影响力（`II`，偏好*披露* ESG），按相对业绩季度模仿 | 复制动态与需求系统资产定价 |
| **企业（200，三档规模）** | 每 60 交易日在高成本延迟的*真实改善*、低成本见效快的*漂绿*或*维持*间抉择；支持连续 NPV 与零泄露 `EmpiricalBeliefLearner` | 检查博弈、Beta-Binomial Thompson 采样与奖励信噪比边界 |
| **监管者（1）** | 调控透明度 `τ`、罚金、补贴与核查规则（随机、`V`/`J`、隐藏或公开 `BayesianAuditFilter` + `G` 档菜单） | Stackelberg 承诺、躁动多臂老虎机（RMAB）与粗粒度信号设计 |
| **鉴证机构（4）** | 发布前抽检与更正；覆盖完全/局部可观测、随机指派、自选、轮换、滞回 `γ` 与法定底线 `a_min` | 翻转分岔、3-周期、罚款保险与 Jensen 成本节省 |
| **做市商与噪声流** | 多资产准订单簿，深度随波动收缩，逐日校验现金与股份守恒 | 可审计市场微观结构（阶段 1 冻结 v15 验收 `22/22`） |

**换一个研究领域，只需改一份 JSON。** 核心代码不含任何 ESG 专有词（测试强制校验）。复制 [`configs/domains/esg.json`](configs/domains/esg.json) 即可切入 **AI-washing**（[内置](configs/domains/ai_washing.json)）、**社会披露**（[WBA 内置](configs/domains/wba_social_2023.json)）、碳排放声明或盈余管理。

---

## 30 秒上手

### 1. 免安装：直接打开在线政策作战台

访问 **[kanzaler123.github.io/financial-ABM](https://kanzaler123.github.io/financial-ABM/)**（支持中英文一键切换）：
- 拖动透明度、罚款、核查杠杆，实时观看 200 家企业球在漂绿与真实改善间翻转。
- 点击任意企业查看逐项决策单（与 Python 核心模型 1,200 组随机校验，相对误差 ≤ 10⁻¹²）。
- 进入 **面板 ④（`MAS 机制设计 §§29–32`）** 交互探索 Stackelberg 风险菜单、滞回/底线帕累托前沿与 AI-washing 复现。
- 点 **复制当前政策的链接**，把当前参数和选中企业原样发给合作者。

### 2. 本地 10–30 秒跑出第一份政策对照报告

需要 Python 3.12+ 与 Git：

```sh
git clone https://github.com/kanzaler123/financial-ABM.git
cd financial-ABM
python -m venv .venv
```

激活虚拟环境（macOS/Linux：`source .venv/bin/activate` · Windows PowerShell：`.\.venv\Scripts\Activate.ps1` · CMD：`.venv\Scripts\activate.bat`），运行快速示例：

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,research]"
python -m abm.disclosure.experiments --spec configs/disclosure_quickstart_v1.json --output runs/quickstart --workers 2
```

约 10–30 秒生成 `runs/quickstart/report.md`（带置信区间的配对政策对比）与 `policy_effects.png`。

> [!TIP]
> **亲手触发一次相变：** 把 [`configs/disclosure_quickstart_v1.json`](configs/disclosure_quickstart_v1.json) 中场景 `I` 的 `"transparency"` 从 `0.6` 改成 `0.3`，换 `--output runs/quickstart_tau03` 再跑一次——透明度跌破门槛后，信息政策净收益从 **约 +0.37 SD** 骤降到 **约 +0.07 SD**，罚款反超信息政策。*（示例使用 40 家企业未经校准的小市场演示流程，不复现阶段 F；查看报告时请同时留意 `Completed trials` 与 `Trials failing core validation`。）*

### GPU 与纯 CPU 批量加速

核心包仅依赖 `numpy` 和 `duckdb`，零额外依赖即可多核并行（`numpy-mp`，0-ULP 比特级一致）；按需安装可选分组即可在同一套 API 下平滑切换**无 GPU 纯 CPU 加速**或 **GPU 批量加速**：

| 版本 | 安装命令 | 实际后端 | 适用场景 |
|---|---|---|---|
| **基础版（无 GPU，零额外依赖）** | `pip install -e .` | `numpy` / `numpy-mp`（0-ULP 精确参考） | 默认审计、CI、严格 SHA-256 复现 |
| **无 GPU 加速版（纯 CPU）** | `pip install -e ".[cpu]"` | `numba:cpu`（融合单趟多核 LLVM JIT） | 无独立显卡的笔记本或纯 CPU 服务器 |
| **有 GPU 加速版（CUDA / MPS）** | `pip install -e ".[gpu]"`（NVIDIA 显卡配官方 CUDA 版 PyTorch wheel） | `gpu:cuda` / `gpu:mps`（零同步批量张量 + 自动显存分块） | 大规模多种子扫参 / 校准（`64–4,096+` 条轨迹） |

```sh
python -m abm.compute --info
python -m abm.compute --config configs/stage1.json --seeds 64 --days 1000 --backend auto
```

```python
import abm

# 自动适配：有 GPU 且批量较大时走 GPU，否则平滑回退到无 GPU 的 CPU 后端；
# 也可用 backend="gpu" / backend="cpu" 或环境变量 ABM_BACKEND 强制指定。
batch = abm.simulate_batch("configs/stage1.json", seeds=64, backend="auto")
print(batch.summary())
```

---

## 校准状态与科学边界

**政策方向与效应量级必须分开判断。** [H2 估计](reports/disclosure_persistence_estimation_20261026/README.md)中三种候选评级动态均被华证面板拟合检验拒绝，最接近数据的 `Q` 形式也未通过参数恢复检验；[H3 重跑](reports/disclosure_stage_h3_20261027/README.md)保留了主要方向，但量级明显缩小（下表为修复前历史归档点估计）：

| 对比（等权真实变化） | 阶段 F 原主设定（`δ = 0.2/年`） | H3：候选持久动态 `Q` *(拟合被拒绝)* | H3：改善永久保留（`δ = 0`） |
|---|---:|---:|---:|
| 信息政策减罚款政策 | `+0.205 SD` | `+0.003 SD` | `+0.077 SD` |
| 罚款政策减基线 | `+0.125 SD` | `+0.014 SD` | `+0.021 SD` |
| 信息政策减基线 | `+0.331 SD` | `+0.017 SD` | `+0.097 SD` |

- **尚未解决的联合经验校准：** 评级面板无法单独识别主动改善持久性；对准样本融资关联会破坏评级持续性（[阶段 I](reports/disclosure_stage_i_20261027/README.md)）；模型投资者反应强于样本测得值（[阶段 J](reports/disclosure_investor_response_20261028/README.md)）。H2/I3 辅助剖面区间需按[修正流程](docs/review_corrections_20261116.md)重算。
- **对手方边界：** 多资产市场逐日校验现金与股份守恒，但允许做市商现金为负且不设借款上限，守恒检查不证明偿付能力，也不能验证流动性危机预测。

---

## 预注册实验证据总览

所有核心政策实验均在运行前写入[研究契约](docs/disclosure_research_contract.md)冻结，使用配对种子块与 Holm 多重比较校正，证据目录按字节保留 SHA-256 校验值。

| 实验阶段 | 规模与种子 | 核心结果 | 完整报告 |
|---|---|---|---|
| **阶段 F** — 主政策网格 | `1,770` 世界（`41001–41030`） | `信息 > 惩罚 > 基准` 跨剂量与衰减两端稳健；`τ* ≈ 0.57` 相变；大企业 `66%` vs. 小企业 `6%` 漂绿 | [阶段 F](reports/disclosure_stage_f_20261014/README.md) · [联合稳健性](reports/disclosure_joint_robustness_20261023/README.md) |
| **阶段 E.1** — 定向核查 | `450` 世界（`42001–42030`） | 公开 `V`/`J` 拉高命中率（`50%`/`69%`）反致真实 ESG 降 `−0.191`/`−0.136 SD`；隐藏规则 ≈ 随机（`5/5` 支持） | [阶段 E.1](reports/disclosure_targeted_audits_20261020/README.md) |
| **阶段 E.2** — 策略鉴证机构 | `540` 世界（`43001–43030`） | `16×` 指派 `+0.273 SD`；自选抵消 `−0.199 SD`（`96.9%` 流向最宽松机构）；`100× < 16×`（`5/5` 支持） | [阶段 E.2](reports/disclosure_assurance_20261021/README.md) |
| **阶段 D.3** — Q-learning 企业 | `540` 作业（10× 独立训练） | 覆盖 `91/100` 未通过验收；奖励信噪比障碍制造 `+19.9 pp` 漂绿陷阱（`P1` 支持，不进入主结论） | [阶段 D.3](reports/disclosure_learning_redo_20261021/README.md) |
| **MAS §§29–32** — 动态机制升级 | `2,250` 运行（`71001–77030`） | **`40/41` 获支持**（`1` 项 `G5` 未定）：`S_obs` 前瞻核查、`3` 比特风险菜单、经验信念学习、`50.5×` 盲区滞回（`−2.89 bp`）、`Q` 反超与 `AI-washing` 泛化 | [§§29–31](reports/disclosure_mas_upgrade_20261125/README.md) · [§32](reports/disclosure_mas_upgrade_20261125/README_sec32.md) · [JSON](reports/disclosure_mas_upgrade_20261125/mas_upgrade_analysis.json) |
| **阶段 I & J** — 经验锚定 | 41,662 / 13,871 公司年 | 债务成本 `−28.0 bp/SD`、权益成本 `−14.5 bp/SD`、基金持股 `+0.12 pp/档`；如实刻画模型校准张力 | [阶段 I](reports/disclosure_stage_i_20261027/README.md) · [阶段 J](reports/disclosure_investor_response_20261028/README.md) |
| **阶段 1** — 单资产市场地基 | `800` 正式运行（`v15`） | 冻结单资产典型事实正式验收 **`22/22`**（厚尾、波动聚集、内生流动性） | [v15 报告](reports/stage1_iter6_20260926/analysis.md) |

> [!NOTE]
> **版本同步说明（`v0.4.0`，2026-11-28 及后续计算升级）：** `v0.4.0` 在线作战台新增 **面板 ④（§§29–32）**，移除核心披露包对可选 `scipy` 的运行时依赖，加速 `marginal_signal_value()`，并后向兼容新增定量风险分档核查率公告（`audit_band_rates_public`）与定向/Stackelberg × 第三方鉴证联合模式；后续新增硬件自适应 CPU（`numba`）与 GPU（`torch`）批量后端（`abm.compute`）。11 张论文图表可通过 [`paper/`](paper/README.md) 确定性复现；SSRN 将同步至修订版。

<details>
<summary><b>详细发现 —— 阶段 F（信息 vs. 罚款、规模鸿沟与相变门槛）</b></summary>

> 确认性实验（2026-10-15）：59 场景 × 30 配对种子（`41001–41030`），1,770 个契约规模世界，事前写入[研究契约第 20 节](docs/disclosure_research_contract.md)（`2b08f65`）。企业使用连续 NPV 规则，结论以模型假设为条件。

1. **排序稳健：信息政策 > 惩罚政策 > 基准**（透明度 `0.6` 对 `4×` 定额罚款，未按实施成本匹配）。在自然衰减两端（`0` 与 `0.2 SD/年`）、初始化对照、等成本对照以及预注册[联合稳健性检验](reports/disclosure_joint_robustness_20261023/README.md)（契约 §24）全部四个设定下均成立；均值回归下信息仅高出 `+0.004` 至 `+0.012 SD`。
2. **量级是一个区间。** 政策窗口（第 `1200–3500` 日）内，信息政策相对基准提高 `+0.04` 至 `+0.33 SD`，惩罚提高 `+0.005` 至 `+0.13 SD`，信息减惩罚 `+0.035` 至 `+0.21 SD`（覆盖 `δ = 0` 到 `0.2 SD/年`）；均值回归敏感性取值下缩至 `+0.02`–`+0.06 SD`。
3. **市场偏好驱动政策生效。** 影响力投资者偏好使 14 年真实水平提高 `+0.79 SD [+0.74, +0.85]`；原股价融资合同下零偏好时所有政策效应归零。
4. **透明度门槛（`τ* ≈ 0.57`）。** 同质漂绿成本且改善持久时，超过 `τ* ≈ 0.57` 漂绿决策归零（命题 2 在 `16/16` 格点全部成立）；异质成本下逐步下降（`0.6` 时仍留 `7%`）；均值回归下门槛升至约 `0.8`。
5. **一案一罚边际威慑递减。** 从 `0` 到 `1000 万` 漂绿由 `91%` 降至 `22%`，但 `2× / 4× / 8×` 停在 `16% / 13% / 13%`（新虚报并入未查处旧案）；改为每份虚假报告各罚一笔后，`8×` 降至 `0.8%`。
6. **规模鸿沟源于漂绿而非成本。** 基准下大企业 `66%` 决策漂绿、小企业 `6%`（大企业真实改善少 `0.33 SD`）。`1×` 比例罚只消除了规模梯度，总体仍有 `84%` 漂绿（等额参照下比定额罚弱 `−0.34 SD`）。

*限制：* 仅连续 NPV 企业；固定强度随机核查（见 E.1 / E.2）；未建政策实施成本；`37` 次价格截断保留统计且剔除后结论不变。完整表格见[阶段 F 报告](reports/disclosure_stage_f_20261014/README.md)。

</details>

<details>
<summary><b>详细发现 —— 阶段 E.1（定向核查与命中率悖论，450 个世界）</b></summary>

> 事前冻结于[研究契约第 21 节](docs/disclosure_research_contract.md)（`962d1ee`）：15 场景 × 30 新配对种子（`42001–42030`），期望核查次数均等于每期 1% 随机核查。完整表格见[阶段 E.1 报告](reports/disclosure_targeted_audits_20261020/README.md)。

- **公开定向规则压低等权真实水平：** 按市值 `−0.191 SD [−0.222, −0.159]`，按跳升 `−0.136 SD [−0.156, −0.116]`，尽管命中率由 `28%` 升至 `50%` 和 `69%`。
- **位移机制：** 按市值核查压低大企业漂绿（`64% → 47%`）、拉高市值加权真实水平（`+0.053 SD`），但把小企业漂绿从 `5%` 挤高到 `35%`（小企业占六成），拖累等权均值。
- **损害来自规则被企业知晓：** 隐藏规则时两种定向均与随机核查无显著差异（各 `−0.005 SD`）；公布跳升规则直接损失 `0.131 SD`（企业把新增虚报压在门槛之下）。
- **加量有效、换法无效：** 随机核查加倍提升 `+0.118 SD`；信息政策仍胜过“按市值核查 + 4× 罚款” `+0.156 SD`。5 项主假设全获支持（`Holm p ≤ 1.1 × 10⁻¹¹`）。

</details>

<details>
<summary><b>详细发现 —— 阶段 E.2（策略型鉴证机构与自选逃逸，540 个世界）</b></summary>

> 事前冻结于[研究契约第 22 节](docs/disclosure_research_contract.md)（`307168c`）：18 场景 × 30 配对种子（`43001–43030`），v1 归档（`6f740df`；v2 成本分账与独立随机流修正见 [`review_corrections_20261116.md`](docs/review_corrections_20261116.md#4-implementation-corrections-and-reproducibility)）。4 家鉴证方按 500 万元连带责任基准倍数（《证券法》第 213 条第三款参照）每年最优反应设定质量。完整表格见[阶段 E.2 报告](reports/disclosure_assurance_20261021/README.md)。

- **强责任 + 随机指派有效：** `16×` 指派提升 `+0.273 SD [+0.234, +0.312]`，漂绿由 `19.0%` 降至 `6.2%`。
- **企业自选抵消大部分收益：** 对比指派 `−0.199 SD [−0.233, −0.165]`，漂绿回升至 `21.0%`，**96.9%** 的被鉴证企业漂绿出自当年最宽松机构客户。
- **基准责任（`1×`）近似罚款保险：** 仅 `+0.046 SD`，平均质量 `0.014`，清白状态漂绿占比反而高 `+0.9 pp`。
- **非单调责任剂量（`16× > 100×`）：** `1× +0.046`、`4× +0.145`、`10× +0.256`、`16× +0.273`、`100× +0.232 SD`；`30/30` 种子最后四年仍有漂绿震荡。
- **仅强制大企业出现外溢：** 大减小缩小 `+0.563 SD`，但等权仅 `+0.057 SD`；信息政策小幅胜过 `ALL_R16`（`+0.028 SD`）；模型内自愿鉴证无人购买。5 项主假设全获支持（剔除 `29` 次价格截断不变）。

</details>

<details>
<summary><b>详细发现 —— 阶段 D.3（学习型企业与奖励信噪比障碍，540 作业）</b></summary>

> 预注册重做（[契约 §23](docs/disclosure_research_contract.md)，`8bb5d9e`）：表格 Q-learning，10 独立训练 × 2 状态版本 × 4 场景（`540/540` 完成）。完整表格见[阶段 D.3 报告](reports/disclosure_learning_redo_20261021/README.md)。

- **仍未通过验收（`91/100` 覆盖）：** 9 张未通过均为政策后表（8 张在大企业）；独立训练间差异是验证种子间差异的 `14–18` 倍。
- **“学不出来”的漂绿陷阱（`P1` 获支持，`Holm p = 0.031`）：** 信息政策下学习者漂绿 `23.7%` 对离散 NPV `3.8%`（`+19.9 pp`），每次决策中位亏 `0.042 bp`，完全淹没在奖励噪声里（`P2–P5` 未定，不进入主结论）。

</details>

<details>
<summary><b>详细发现 —— MAS 机制设计升级（契约 §§29–32，2,250 次运行，40/41 支持）</b></summary>

> 七组预注册确认性实验（`ff10f5b`、`6144298`），七段互不相交 30 种子块（`71001–77030`，2,250 次运行，切换前 2,010/2,010 对逐位一致）。**40/41 Holm 校正主假设 `supported`，1/41（`G5`）诚实记为 `unresolved`；剔除全部价格截断种子后 41 项判定零变化。** 推导：[Propositions 3–6](docs/disclosure_dynamic_propositions.md) · 报告：[§§29–31](reports/disclosure_mas_upgrade_20261125/README.md) · [§32](reports/disclosure_mas_upgrade_20261125/README_sec32.md) · [JSON](reports/disclosure_mas_upgrade_20261125/mas_upgrade_analysis.json)。

- **§29 贝叶斯 RMAB-Stackelberg 核查（`330` 次，`6/6`）：** 纯公开历史 `S_obs` 胜过随机 `B`（`+0.120 SD`）、`V`（`+0.313 SD`）、`J`（`+0.257 SD`）与隐藏清案 `S_obs_hid`（`+0.128 SD`，命中率 `23.8%` vs. `92.1%`）；融入公开报告变动信号 `S_obs_sig` 后以 1× 预算击败 2× 随机预算 `A2`（`+0.032 SD`，捕获先知增益 `57.0%`）。
- **§30 零泄露在线经验信念学习（`240` 次，`6/6`）：** `EmpiricalBeliefLearner`（折扣 Beta-Binomial + Thompson 采样）稳健复现透明度（`+0.355 SD`）、`V` 跨档位移（小企业 `+16.9 pp`、大企业 `−19.3 pp`）、自选鉴证逃逸（`−0.048 SD`）与滞回（`+0.087 SD`），并刻画粗粒度信念下的 Stackelberg 认知边界（`EB_S_obs − EB_B = −0.050 SD`）。
- **§31 局部可观测 `50.5×` 盲区与运行时修复（`450` 次，`6/6`）：** `detected_bayes` 下 3-周期与自选逃逸（`q_gap = −0.0269`）稳健成立；滞回（`γ = 0.7`）不禁止自选即同时治愈双病理（`26.7% → 3.2%`，恢复透明度 `97.3%`）；年度轮换（`ALL_ROT16_bayes`）同样封堵逃逸（`+0.259 SD`，`q_gap = 0.000`）。
- **§32B 制度相变与社会成本帕累托前沿（`330` 次，`6/6`）：** 滞回降低企业+鉴证总资源成本 `−2.89 bp`（`5.55 → 2.66 bp`）；法定底线跨过 `a_ins = 0.0346` 尖锐相变（`m006 − m003 = +0.1125 SD`，`m015` 达 0% 漂绿），且已知 `a*` 时凭 Jensen 不等式省 `73%–90%` 鉴证努力成本。
- **§32C-1 沟通粒度（`270` 次，`4/5` 支持、`1` 未定）：** `G` 档公开风险桶捕获 `62.8%`（`G=5`）与 `72.0%`（`G=8`，3 比特）承诺收益；无定量概率的 2 档标签无法挽救纯经验学习者（`G5 = −0.012 SD`，`Holm p = 0.539`，`unresolved`）。
- **§32A & §32C-2 持久动态 `Q` 与 `AI-washing` 跨领域泛化（`360 + 270` 次，`12/12`）：** `Q(0.505, 0.423)` 下 `Q_S_obs` 反超透明度（`+0.012 SD`），滞回超透明度 3 倍以上，高外生噪声（`σ_r = 0.351`）划出信号过滤退化边界（`−0.017 SD`）；[`ai_washing`](configs/domains/ai_washing.json) 中全样本 `n = 30` 与洁净子集 `n = 15` 全部 6 项一致成立（漂绿 `57.6% → 4.4%`，反超透明度 `+0.268 SD`）。

</details>

<details>
<summary><b>详细发现 —— 经验锚定（阶段 I &amp; J）与早期诊断</b></summary>

- **阶段 I 融资溢价（[契约 §26](docs/disclosure_research_contract.md)、[估计](reports/disclosure_financing_premium_20261027/README.md)、[模型](reports/disclosure_stage_i_20261027/README.md)）：** 41,662 个非金融 A 股公司年（2009–2024）中，华证评分高 1 SD 伴随次年债务成本低 `28.0 bp [23.4, 32.5]`（公司内 `11.9 bp`，沪深 300 成分股内 `−0.6 bp`，债券发行利差 `6.8 bp`）。模型原股价通道局部斜率约 `2.2 bp/SD`；加入直接按评级定价至 `25.75 bp/SD` 后 8 项主对比方向全保留（`8/8`），但评级贴顶（季滞后秩自相关降至 `0.67`，数据为 `0.93`）。
- **阶段 J 投资者反应（[契约 §27](docs/disclosure_research_contract.md)、[报告](reports/disclosure_investor_response_20261028/README.md)）：** 2023–2025 更新中，上调 1 档对应年末基金持股高 `+0.12 pp [0.07, 0.17]`（13,871 公司年，对 2024 改版敏感），评分高 1 SD 对应隐含权益成本低 `14.5 bp [3.0, 26.0]`（6,160 公司年，三变体稳健），两月收益无显著响应（`+0.14 pp`）。模型投资者反应更强（季度价格变动 `2.33%`，股息率斜率 `32.4 bp/SD`）。
- **早期诊断（阶段 B 前）：** 《证券法》1000 万上限仅约沪深 300 中位市值 `0.01%`（[证据表](docs/disclosure_empirical_magnitudes_20261012.md)）；早期开发罚金偏高约 `50×`（[漂绿诊断](reports/disclosure_wash_diagnosis_20261012/README.md)）；按 Schlag 原意修正模仿规则消除零偏好漂移（[阶段 C 报告](reports/disclosure_imitation_diagnosis_20261013/README.md)）。

</details>

<details>
<summary><b>地基：单资产人工市场（阶段 1–3）与本地 Web / 桌面 / 离线展厅</b></summary>

加入 ESG 前，阶段 1 已检验人工市场典型事实（厚尾、波动聚集、内生流动性）：**冻结版本 v15** 通过 **`22/22`** 正式验收（`50` 新种子 × `16` 场景 = `800` 次仿真；[第六轮报告](reports/stage1_iter6_20260926/analysis.md)、[冻结源码](reports/stage1_iter6_20260926/frozen_stage1_source.zip)、[正式决策](reports/stage1_iter6_20260926/formal/final_decision.json)）。阶段 2 加入信息图、投资者 Bandit 与企业 Q-learning（[报告](reports/stage2_20260926/analysis.md)）；阶段 3 接入真实 SEC 8-K 快照与归档重建（[报告](reports/stage3_20261003/analysis.md)）。

**本地 Web 界面**（单资产主应用，另需 Node.js 22.12+）：

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,web]"
cd web && npm ci && npm run build && cd ..
abm-web --open
```

**桌面界面**（PySide6 + VisPy）：

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,desktop]"
python -m abm.desktop --mode live --config configs/stage2.json --run-dir runs/stage2_live
python -m abm.desktop --mode replay --run-dir runs/stage2_live
```

**离线预览政策作战台**（零模型依赖）：

```sh
python showcase/build.py --output _site
python -m http.server 8080 --bind 127.0.0.1 --directory _site
```

**开发测试与实证脚本：**
- 开发测试：`python -m pip install -c requirements-lock.txt -e ".[all,dev]"` 后执行 `python -m pytest`。
- 实证估计：`python -m pip install -c requirements-lock.txt -e ".[empirical]"`（含 pandas/openpyxl；授权供应商数据单独准备，公开机制测试不依赖外部数据）。详见 [OPERATIONS.md](OPERATIONS.md)。

</details>

<details>
<summary><b>研究路线图</b></summary>

- [x] 单资产市场地基（阶段 1）：冻结 v15 正式验收 `22/22`
- [x] 多资产市场（`57/60` PASS、`3` FAIL 保留；订单流 `60/60` 逐字节复现）与沪深 300 经验起点（`300/300`）
- [x] 企业检查博弈命题与定额罚款（阶段 B）、Schlag 模仿修正（阶段 C）、Q-learning 重做（阶段 D.3：`91/100` 未通过）
- [x] 定向核查（阶段 E.1）、策略鉴证机构（阶段 E.2）、主政策正式实验（阶段 F）与联合稳健性（§24）
- [x] 经验持续性（阶段 H）、融资溢价（阶段 I）与投资者反应（阶段 J）
- [x] MAS 理论与机制设计升级（§§29–32、Propositions 3–6、`2,250` 次运行、`40/41` 支持）与 11 图论文复现包（[`paper/`](paper/README.md)）
- [x] 浏览器政策作战台（`v0.4.0` 面板 ①–④）与 GPU/CPU 批量计算后端（`abm.compute`）
- [ ] 评级分歧
- [ ] 评级持续性、融资激励与投资者反应的联合经验校准
- [ ] 执法强度与成本经验估计（阶段 K）、全局敏感性（阶段 L）、样本外政策检验（阶段 M）、同等成本与行为稳健性（阶段 N–O）

</details>

---

## 研究规范与引用

- **设定先于结果：** 主假设、种子和实验设计在运行前提交至[研究契约](docs/disclosure_research_contract.md)。
- **失败不删除：** 拟合被拒绝的持久动态、未通过覆盖检验的 Q-learning 与未定假设 `G5` 全部原样留档。
- **证据可核对：** 研究目录按原始字节保存 SHA-256；无开放再分发许可的供应商数据不入库，但保留采集脚本与哈希清单。

如果本项目或论文对你的研究有帮助，欢迎引用：

```bibtex
@unpublished{lin2026greenwashing,
  title  = {Greenwashing Moves to Where Enforcement Is Weakest: Pre-Registered Experiments in an Artificial Market},
  author = {Lin, Ellis},
  year   = {2026},
  note   = {SSRN Working Paper 7640081; code repository: https://github.com/kanzaler123/financial-ABM},
  url    = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081}
}
```

软件引用元数据见 [`CITATION.cff`](CITATION.cff)。

## 文档导航

| 文档 | 语言 | 用途 |
|---|---|---|
| [披露博弈源码 (`src/abm/disclosure/`)](src/abm/disclosure/) | 代码 | 多资产披露博弈、RMAB-Stackelberg 核查、鉴证机构与学习器 |
| [论文图表复现 (`paper/`)](paper/README.md) | 英文 | 11 张图表与描述统计确定性复现 |
| [审查与修正记录](docs/review_corrections_20261116.md) | 英文 | 统计修正、实现变更与待重算工作流 |
| [参与贡献指南](CONTRIBUTING.md) | 英文 / 中文 | 开发环境、研究规范与 [`good first issue`](https://github.com/kanzaler123/financial-ABM/labels/good%20first%20issue) |
| [研究契约](docs/disclosure_research_contract.md) | 中文 / 英文 | 事前冻结的实验设计、假设与验收标准 |
| [文档总索引](docs/README.md) | 中文为主 | 计划、Propositions 1–6、技术文档与实验归档 |
| [完整操作手册](OPERATIONS.md) | 中文 | 单资产主应用（阶段 1–3）与批处理操作说明 |
| [展示层维护文档](showcase/README.md) | 中文 | 静态作战台构建、源数据与视觉资源 |

---

<sub>Financial ABM · 研究原型。可检查的机制，可追溯的证据。非投资建议。</sub>
