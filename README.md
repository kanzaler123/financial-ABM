<p align="center"><strong>English (default)</strong> · <a href="README.zh-CN.md" lang="zh-CN">简体中文</a></p>

<p align="center">
  <img src=".github/assets/disclosure-cover.svg" alt="Financial ABM policy desk: policy meets markets. Who greenwashes, and why? A multi-agent artificial market for ESG transition and greenwashing. The firm sphere on the right is a structural schematic, not live data." width="100%">
</p>

<p align="center">
  <a href="https://github.com/kanzaler123/financial-ABM/actions/workflows/tests.yml"><img src="https://github.com/kanzaler123/financial-ABM/actions/workflows/tests.yml/badge.svg?branch=master" alt="Code tests (not model acceptance)"></a>
  <a href="https://github.com/kanzaler123/financial-ABM/actions/workflows/showcase.yml"><img src="https://github.com/kanzaler123/financial-ABM/actions/workflows/showcase.yml/badge.svg?branch=master" alt="Showcase build"></a>
  <a href="https://kanzaler123.github.io/financial-ABM/"><img src="https://img.shields.io/badge/Live_Demo-Policy_Desk-2563eb?style=flat" alt="Live Policy Desk"></a>
  <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081"><img src="https://img.shields.io/badge/Paper-SSRN_7640081-b45309?style=flat" alt="SSRN Working Paper"></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat" alt="MIT License"></a>
</p>

<h3 align="center">Catching more cheaters can make a market dirtier.</h3>

<p align="center">
  <b>Turn a regulator's dial and watch 200 strategic firms, 1,000 evolving investors, and 4 assurance providers play out ESG transition vs. compliance arbitrage.</b><br>
  An auditable, pre-registered multi-agent artificial financial market — domain-agnostic across ESG, <b>AI-washing</b>, carbon claims, and corporate disclosure.
</p>

<p align="center">
  <a href="https://kanzaler123.github.io/financial-ABM/"><b>▶ Launch Live Policy Desk</b></a> ·
  <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081"><b>Read Paper (SSRN)</b></a> ·
  <a href="#four-paradoxes-and-two-fixes"><b>Key Paradoxes &amp; Fixes</b></a> ·
  <a href="#try-it-in-30-seconds"><b>30-Second Quickstart</b></a> ·
  <a href="#gpu-and-cpu-batch-acceleration"><b>GPU / CPU Engine</b></a> ·
  <a href="#calibration-and-boundaries"><b>Calibration &amp; Limits</b></a>
</p>

<p align="center">
  <a href="https://kanzaler123.github.io/financial-ABM/"><img src=".github/assets/policy-desk-demo.gif" alt="The policy desk as transparency rises from 0.10 to 0.70: orange firms, which inflate their reports, thin out and disappear near the threshold, and the sphere turns blue, improving for real." width="88%"></a><br>
  <sub><b>Watch a phase transition live:</b> as transparency crosses τ* ≈ 0.57, orange (greenwashing) firms vanish and the sphere flips blue (real improvement). Browser replay of the firm decision layer, not a full-market research run — <a href="https://kanzaler123.github.io/financial-ABM/">open the live desk and move the levers yourself.</a></sub>
</p>

---

## At a Glance

| Scale & Rigor | Formal Theory | Interactive & Accelerated | Plug-in Domains |
|---|---|---|---|
| **11,000+ simulated 14-year markets** across 14 pre-registered paired-seed studies (`40/41` Holm-corrected MAS hypotheses supported, `1` unresolved) | **6 Propositions** unifying inspection games, Bayesian RMAB-Stackelberg water-filling, flip bifurcations & partial observability | **Zero-install browser desk** (Panels ①–④) + unified **0-ULP NumPy / Numba CPU / PyTorch GPU** batch compute engine | **One JSON swaps the domain** — zero ESG words in core code, verified by CI ([ESG](configs/domains/esg.json), [AI-washing](configs/domains/ai_washing.json), [WBA social](configs/domains/wba_social_2023.json)) |

---

## Four Paradoxes and Two Fixes

**Core thesis:** *Greenwashing does not vanish under tighter rules — it migrates to whichever enforcement margin is weakest.*

### What Backfires (Compliance Arbitrage)

| Intuitive Policy | What Actually Happens in the Market | Headline Result |
|---|---|---|
| **Audit big firms or score jumps** *(Stage E.1, 450 worlds)* | **The Hit-Rate Paradox.** Public Value (`V`) and Jump (`J`) rules double audit hit rates (`28% → 50% / 69%`) yet **lower** equal-weighted true ESG because firms shift washing to small firms (`5% → 35%`) or cap jumps just under the trigger. Hiding either rule restores parity with random audits. | **`−0.191 SD`** (`V`)<br>**`−0.136 SD`** (`J`) vs. random |
| **Mandate third-party assurance — let firms pick their auditor** *(Stage E.2, 540 worlds)* | **Provider-Shopping Escape & Liability Cycles.** Client choice routes **96.9%** of assured greenwashing to that year's laxest provider, erasing three-quarters of assignment's gain. Cranking auditor liability to `100×` performs *worse* than `16×` (`+0.232` vs. `+0.273 SD`) via endogenous quality oscillations. | **`96.9%`** washing at laxest verifier<br>**`−0.199 SD`** vs. assignment |
| **Raise statutory capped fines** *(Stage F, 1,770 worlds)* | **The Cap & Open-Case Illusion.** Under China's CNY 10M per-case benchmark (~0.01% of median CSI 300 cap), **66%** of large-firm decisions are greenwashing vs. **6%** for small firms. Raising the cap `8×` still leaves `12.5%` washing under per-case accounting (vs. `0.8%` if each false report is fined separately). | **`66% vs. 6%`** large vs. small washing<br>**`12.5%`** left at `8×` per-case fine |
| **Rely on enforcement without caring investors** *(Stage F & J)* | **No Preference, No Engine.** Under the equity-only financing contract, impact investors drive `+0.79 SD` real improvement; without investor ESG taste, firms neither improve nor wash, and *every* tested policy becomes inert. | **`+0.79 SD`** market preference engine<br>**`0`** policy lift at zero taste |

### Two Lightweight Mechanisms That Break the Trap

Formalized in [Propositions 3–6](docs/disclosure_dynamic_propositions.md) and verified across 7 pre-registered studies (contract §§29–32, 2,250 runs on disjoint seeds `71001–77030`):

1. **Bayesian RMAB-Stackelberg Lookahead Auditing (`S_obs`) — beat heuristics at the same budget.**
   Using *only* public audit history, concave-envelope water-filling in $O(NG\log(NG))$ time reverses heuristic damage: **`+0.120 SD`** over random audits, **`+0.313 SD`** over value targeting, **`+0.257 SD`** over jump targeting, and **`+0.128 SD`** over hidden Bayesian clearing (despite a `23.8%` vs. `92.1%` hit-rate paradox) while lowering modelled private costs (`−0.49 bp`). Even a simple **3-bit (`G = 8`) public risk menu** keeps **72.0%** of the full-schedule gain.
2. **Runtime Scrutiny Hysteresis (`γ = 0.7`) — a compliance free lunch under partial observability.**
   Real assurance providers see only their own catches and regulatory citations (`50.5×` blindspot). Adding memory to auditor scrutiny cures *both* high-liability quality cycles and client-choice escape **without banning firm choice**: greenwashing drops **`26.7% → 3.2%`** while total firm-plus-verifier resource cost falls **`−2.89 bp`** (`5.55 → 2.66 bp`). Under empirically estimated rating persistence `Q`, hysteresis delivers **`>3×`** transparency's gain; in a non-ESG [**AI-washing**](configs/domains/ai_washing.json) market, it cuts misreporting **`57.6% → 4.4%`** and beats transparency by **`+0.268 SD`**.

> [!IMPORTANT]
> **Scientific honesty note:** Every result above is conditional on the model's assumptions. Policy *directions* hold broadly across robustness checks, whereas raw *effect sizes* shrink substantially under empirical rating persistence — see [Calibration and Boundaries](#calibration-and-boundaries) before citing magnitudes.

---

## How the Artificial Market Works

```mermaid
flowchart LR
    INV["1,000 Investors<br/>Profit-Maximizing (PM) & Impact (II)<br/>Evolve via quarterly imitation"] -->|Orders| MKT["Market Makers<br/>Price discovery, market cap P_i<br/>& financing spread"]
    MKT -->|Financing gain B_i| FIRM["200 Size-Tiered Firms<br/>Improve · Greenwash · Maintain<br/>NPV or Empirical-Belief learner"]
    FIRM -->|"Public signal g_i + (1−τ)x_i"| INV
    REG["Regulator<br/>Transparency τ · Fines · Audits<br/>Random, V/J, or Bayes Stackelberg"] -->|Audits & fines| FIRM
    REG -->|Transparency τ| INV
    REG -.->|Liability L · Hysteresis γ · Floor a_min| ASS["4 Assurance Providers<br/>Full or partial-obs. Bayes quality<br/>Assigned · Chosen · Rotated"]
    ASS -.->|Pre-release checks & fees| FIRM
    classDef mkt fill:#f6f5f1,stroke:#78716c,color:#0b0b0b
    classDef agent fill:#eff6ff,stroke:#2563eb,color:#0b0b0b
    classDef reg fill:#f5f3ff,stroke:#6d28d9,color:#0b0b0b
    classDef ass fill:#fff7ed,stroke:#c2410c,color:#0b0b0b
    class MKT mkt
    class INV,FIRM agent
    class REG reg
    class ASS ass
```

| Layer | Design | Theoretical Benchmark |
|---|---|---|
| **Investors (1,000)** | Profit-maximizing (`PM`) + Impact (`II`) with taste for *reported* ESG; quarterly pairwise imitation | Replicator dynamics & demand-system asset pricing |
| **Firms (200, 3 tiers)** | Choose costly delayed *real improvement*, cheap fast *inflation*, or *maintain* every 60 trading days; continuous NPV + zero-leakage `EmpiricalBeliefLearner` | Inspection games, Beta–Binomial Thompson sampling & reward-SNR barriers |
| **Regulator (1)** | Sets transparency `τ`, fines, subsidies, and audit schedules (uniform, `V`/`J`, hidden, or public `BayesianAuditFilter` + `G`-band menus) | Stackelberg commitment, restless multi-armed bandits & coarse signalling |
| **Assurance Providers (4)** | Pre-publication inspection under full or `50.5×` partial observability; assigned, client-chosen, rotated, hysteresis `γ`, or statutory floor `a_min` | Flip bifurcation, 3-cycles, fine insurance & Jensen cost savings |
| **Market Makers** | Multi-asset quasi order book with volatility-sensitive depth and daily cash/share conservation | Auditable microstructure (Stage 1 frozen v15 acceptance: `22/22`) |

**Swap the domain in one JSON.** Core simulation code contains zero ESG vocabulary (enforced by tests). Copy [`configs/domains/esg.json`](configs/domains/esg.json) to model **AI-washing** ([bundled](configs/domains/ai_washing.json)), **social disclosure** ([WBA bundled](configs/domains/wba_social_2023.json)), carbon claims, or earnings management.

---

## Try It in 30 Seconds

### 1. Zero Install — Live Browser Policy Desk

Open **[kanzaler123.github.io/financial-ABM](https://kanzaler123.github.io/financial-ABM/)** (English / 中文 toggle):
- Drag transparency, fines, and audit levers and watch the 200-firm sphere flip between greenwashing and real improvement.
- Inspect any firm's exact decision ticket (verified term-by-term against Python to ≤ 10⁻¹² relative error).
- Explore **Panel ④ (`MAS mechanisms §§29–32`)** for interactive Pareto frontiers, Stackelberg menus, and AI-washing replication.
- Click **Copy a link to this policy** to share the exact state via URL.

### 2. Run Your First Multi-Agent Policy Experiment Locally (10–30s)

Requires Python 3.12+ and Git:

```sh
git clone https://github.com/kanzaler123/financial-ABM.git
cd financial-ABM
python -m venv .venv
```

Activate `.venv` (`source .venv/bin/activate` on macOS/Linux · `.\.venv\Scripts\Activate.ps1` on Windows PowerShell · `.venv\Scripts\activate.bat` on Windows CMD), then run:

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,research]"
python -m abm.disclosure.experiments --spec configs/disclosure_quickstart_v1.json --output runs/quickstart --workers 2
```

In ~10–30 seconds you get `runs/quickstart/report.md` (paired contrasts with confidence intervals) and `policy_effects.png`.

> [!TIP]
> **Trigger the phase transition yourself:** open [`configs/disclosure_quickstart_v1.json`](configs/disclosure_quickstart_v1.json), change scenario `I`'s `"transparency"` from `0.6` to `0.3`, and rerun with `--output runs/quickstart_tau03`. Crossing below the threshold collapses the information gain from **~+0.37 SD** to **~+0.07 SD**, letting the fine overtake transparency. *(Quickstart uses a small uncalibrated 40-firm demo, not Stage F; inspect both `Completed trials` and `Trials failing core validation`.)*

### GPU and CPU Batch Acceleration

Core installation requires only `numpy` and `duckdb` and scales multi-seed Stage 1 sweeps across CPU cores (`numpy-mp`) with zero extra dependencies. Optional extras add dedicated **no-GPU** and **GPU** backends behind one unified API:

| Edition | Install command | Backend used | Best for |
|---|---|---|---|
| **Core (no-GPU, zero extra deps)** | `pip install -e .` | `numpy` / `numpy-mp` (0-ULP exact) | Default audits, CI, exact SHA-256 parity |
| **CPU accelerated (no-GPU)** | `pip install -e ".[cpu]"` | `numba:cpu` (fused multi-core LLVM JIT) | Laptops / servers without a GPU |
| **GPU accelerated (CUDA / MPS)** | `pip install -e ".[gpu]"` *(use CUDA PyTorch wheel on NVIDIA)* | `gpu:cuda` / `gpu:mps` (batched PyTorch, auto VRAM chunking) | Large multi-seed sweeps (`64–4,096+` trajectories) |

```sh
python -m abm.compute --info
python -m abm.compute --config configs/stage1.json --seeds 64 --days 1000 --backend auto
```

```python
import abm

# Auto-selects GPU for large batches when available, or falls back cleanly to CPU (no-GPU).
# Force a specific mode with backend="gpu" / backend="cpu" or the ABM_BACKEND env var.
batch = abm.simulate_batch("configs/stage1.json", seeds=64, backend="auto")
print(batch.summary())
```

---

## Calibration and Boundaries

**Policy directions and effect sizes deserve separate judgments.** In [Stage H2](reports/disclosure_persistence_estimation_20261026/README.md), all three tested rating-dynamics forms were rejected against Huazheng panels and the closest candidate (`Q`) failed parameter recovery. Rerunning Stage F under `Q` ([Stage H3](reports/disclosure_stage_h3_20261027/README.md)) preserved policy directions while shrinking raw magnitudes (archived point estimates, prior to code corrections):

| Contrast (equal-weighted true change) | Original Stage F (`δ = 0.2/yr`) | H3: Estimated persistence `Q` *(fit rejected)* | H3: Permanent improvements (`δ = 0`) |
|---|---:|---:|---:|
| Information minus penalty | `+0.205 SD` | `+0.003 SD` | `+0.077 SD` |
| Penalty minus baseline | `+0.125 SD` | `+0.014 SD` | `+0.021 SD` |
| Information minus baseline | `+0.331 SD` | `+0.017 SD` | `+0.097 SD` |

- **Open empirical joint calibration:** Deliberate-improvement persistence is unidentified from rating panels alone; matching the empirical financing association disrupts rating persistence ([Stage I](reports/disclosure_stage_i_20261027/README.md)); model investors respond more strongly than measured equity/fund counterparts ([Stage J](reports/disclosure_investor_response_20261028/README.md)). Auxiliary H2/I3 profile intervals require recomputation per the [correction workflow](docs/review_corrections_20261116.md).
- **Counterparty boundary:** The multi-asset book conserves cash and shares daily but allows negative market-maker cash without a borrowing limit; conservation does not imply solvency or validate liquidity-crisis forecasts.

---

## Pre-Registered Evidence Archive

Every policy experiment was frozen in the [research contract](docs/disclosure_research_contract.md) *before* execution, evaluated on disjoint paired seed blocks with Holm corrections, and archived byte-for-byte with SHA-256 manifests.

| Study | Scale & Seeds | Core Finding | Archive |
|---|---|---|---|
| **Stage F** — Main Policy Grid | `1,770` worlds (`41001–41030`) | `Info > Penalty > Baseline` across doses & decay ends; `τ* ≈ 0.57` threshold; `66% vs. 6%` large-vs-small washing | [Report](reports/disclosure_stage_f_20261014/README.md) · [Joint robustness](reports/disclosure_joint_robustness_20261023/README.md) |
| **Stage E.1** — Targeted Audits | `450` worlds (`42001–42030`) | Public `V`/`J` raise hit rates (`50%`/`69%`) yet lower true ESG (`−0.191`/`−0.136 SD`); hidden rules ≈ random (`5/5` supported) | [Report](reports/disclosure_targeted_audits_20261020/README.md) |
| **Stage E.2** — Assurance Providers | `540` worlds (`43001–43030`) | `16×` assigned `+0.273 SD`; client choice undoes `−0.199 SD` (`96.9%` at laxest provider); `100× < 16×` (`5/5` supported) | [Report](reports/disclosure_assurance_20261021/README.md) |
| **Stage D.3** — Learning Firms | `540` jobs (10× Q-learning) | `91/100` coverage; reward SNR barrier creates a `+19.9 pp` greenwashing trap (`P1` supported; Stage D not accepted) | [Report](reports/disclosure_learning_redo_20261021/README.md) |
| **MAS §§29–32** — Dynamic Mechanisms | `2,250` runs (`71001–77030`) | **`40/41` supported** (`1` unresolved `G5`): `S_obs` Stackelberg, `3`-bit menus, `EmpiricalBeliefLearner`, `50.5×` blindspot hysteresis (`−2.89 bp`), `Q` reversal & `AI-washing` | [§§29–31](reports/disclosure_mas_upgrade_20261125/README.md) · [§32](reports/disclosure_mas_upgrade_20261125/README_sec32.md) · [JSON](reports/disclosure_mas_upgrade_20261125/mas_upgrade_analysis.json) |
| **Stages I & J** — Empirical Anchors | 41,662 & 13,871 firm-years | Debt cost `−28.0 bp/SD`, equity cost `−14.5 bp/SD`, fund share `+0.12 pp/notch`; maps calibration tension honestly | [Stage I](reports/disclosure_stage_i_20261027/README.md) · [Stage J](reports/disclosure_investor_response_20261028/README.md) |
| **Stage 1** — Market Foundation | `800` formal runs (`v15`) | Frozen single-asset stylized-facts acceptance **`22/22`** (fat tails, volatility clustering, endogenous liquidity) | [v15 Analysis](reports/stage1_iter6_20260926/analysis.md) |

> [!NOTE]
> **Release `v0.4.0` (28 Nov 2026) & compute update:** `v0.4.0` added interactive **Panel ④** (`§§29–32`) to the live desk, dropped `scipy` from core `abm.disclosure`, accelerated `marginal_signal_value()`, and added quantitative risk-band rate announcements (`audit_band_rates_public`) plus joint targeted/Stackelberg audits with third-party assurance. Subsequent updates add hardware-adaptive CPU (`numba`) and GPU (`torch`) Stage 1 batch backends (`abm.compute`). Paper figures (`11` deterministic plots) are reproduced via [`paper/`](paper/README.md); the SSRN posting reflects an earlier working-paper revision pending sync.

<details>
<summary><b>Detailed Findings — Stage F (Information vs. Fines, Size Divide &amp; Thresholds)</b></summary>

> Confirmatory experiment (2026-10-15): 59 scenarios × 30 paired seeds (`41001–41030`), 1,770 worlds at contract scale (1,000 investors, 200 firms, 3,500 trading days), frozen in [research contract §20](docs/disclosure_research_contract.md) (`2b08f65`). Continuous NPV firms; every conclusion is conditional on the model's assumptions.

1. **Robust ordering: information > penalty > baseline** at tested doses (transparency `0.6` vs. `4×` fixed fine; doses are not matched on expected fine or implementation cost). Holds across decay ends (`0` and `0.2 SD/year`), initialization controls, equal-cost controls, and all four settings of the pre-registered [joint robustness test](reports/disclosure_joint_robustness_20261023/README.md) (contract §24), though under mean reversion information beats penalty by only `+0.004` to `+0.012 SD`.
2. **Magnitudes are a range.** Over days `1200–3500`, information raises true ESG over baseline by `+0.04` to `+0.33 SD`, penalty by `+0.005` to `+0.13 SD`, and information minus penalty by `+0.035` to `+0.21 SD` (spanning `δ = 0` to `0.2 SD/year`). Under mean-reversion sensitivity values, gains fall to `+0.02`–`+0.06 SD` over baseline.
3. **Policy works through market preference.** Impact investors' taste raises 14-year true ESG by `+0.79 SD [+0.74, +0.85]`; at zero taste under the equity-only financing contract, firms neither improve nor greenwash and all policies have zero effect.
4. **Transparency threshold (`τ* ≈ 0.57`).** With uniform washing costs and lasting improvement, greenwashing stops above `τ* ≈ 0.57` (Proposition 2 held in `16/16` grid cells); with heterogeneous washing costs it declines gradually (`7%` left at `0.6`); under mean reversion the threshold shifts to `~0.8`.
5. **Diminishing marginal deterrence of per-case fines.** `0 → CNY 10M` cuts washing from `91%` to `22%`, but `2× / 4× / 8×` stalls at `16% / 13% / 13%` because firms add inflation to already-open undetected cases. Fining every false report separately cuts `8×` washing to `0.8%`.
6. **Size gap comes from greenwashing, not costs.** Under baseline, `66%` of large-firm decisions are washing vs. `6%` for small firms (`−0.33 SD` less real improvement). A `1×` proportional fine removes the size gradient but leaves `84%` washing overall (`−0.34 SD` weaker than fixed fine at equal-amount reference).

*Limits:* Continuous NPV firms only; fixed random audits (`E.1`/`E.2` relax this); policy implementation costs unmodelled; `37` price-cap runs retained with unchanged verdicts. Full tables: [Stage F report (Chinese)](reports/disclosure_stage_f_20261014/README.md).

</details>

<details>
<summary><b>Detailed Findings — Stage E.1 (Targeted Audits, 450 Worlds)</b></summary>

> Pre-registered in [research contract §21](docs/disclosure_research_contract.md) (`962d1ee`): 15 scenarios × 30 new paired seeds (`42001–42030`), 450 worlds, equal expected 1% audit budget per period. Full tables: [Stage E.1 report (Chinese)](reports/disclosure_targeted_audits_20261020/README.md).

- **Public targeting lowers equal-weighted true ESG:** Value targeting `−0.191 SD [−0.222, −0.159]`, Jump targeting `−0.136 SD [−0.156, −0.116]`, despite raising audit hit rates from `28%` to `50%` and `69%`.
- **Displacement mechanism:** Value targeting lowers large-firm washing (`64% → 47%`) and raises value-weighted ESG (`+0.053 SD`), but pushes small-firm washing from `5% → 35%` (60% of firms), lowering equal-weighted true ESG.
- **Knowledge drives the loss:** Hiding either rule yields near-parity with random audits (`−0.005 SD` each, CIs include `0`); publishing the jump rule costs `0.131 SD` as firms keep inflation below the jump cutoff.
- **More random audits work:** Doubling random audits lifts true ESG by `+0.118 SD`; information still beats value targeting + `4×` fine by `+0.156 SD`. All 5 primary hypotheses supported (`Holm p ≤ 1.1 × 10⁻¹¹`).

</details>

<details>
<summary><b>Detailed Findings — Stage E.2 (Strategic Assurance Providers, 540 Worlds)</b></summary>

> Pre-registered in [research contract §22](docs/disclosure_research_contract.md) (`307168c`): 18 scenarios × 30 paired seeds (`43001–43030`), 540 worlds (v1 archive, `6f740df`; v2 ledger/stream updates in [`review_corrections_20261116.md`](docs/review_corrections_20261116.md#4-implementation-corrections-and-reproducibility)). Four reactive providers set quality annually against CNY 5M benchmark liability multiples (Securities Law Art. 213(3)). Full tables: [Stage E.2 report (Chinese)](reports/disclosure_assurance_20261021/README.md).

- **Strong liability + random assignment works:** `16×` assigned lifts true ESG `+0.273 SD [+0.234, +0.312]` and cuts washing `19.0% → 6.2%`.
- **Client choice erodes gains:** `−0.199 SD [−0.233, −0.165]` vs. assignment; washing rebounds to `21.0%`, with **96.9%** of assured washing decisions at that year's laxest provider.
- **Weak liability acts as fine insurance (`1×`):** `+0.046 SD [+0.035, +0.058]`, mean quality `0.014`; clean-state washing rises `+0.9 pp`.
- **Non-monotonic liability (`16×` > `100×`):** `1× +0.046`, `4× +0.145`, `10× +0.256`, `16× +0.273`, `100× +0.232 SD`; quality cycles cause washing to persist in `30/30` seeds.
- **Large-only mandate spills over:** Large−small gap improves `+0.563 SD`, but equal-weighted ESG rises only `+0.057 SD`. Information beats `ALL_R16` by `+0.028 SD [+0.018, +0.038]`. Voluntary assurance has zero uptake without investor assurance visibility. All 5 primary hypotheses supported (unchanged after excluding `29` price-guard runs).

</details>

<details>
<summary><b>Detailed Findings — Stage D.3 (Learning Firms &amp; Reward SNR Barrier, 540 Jobs)</b></summary>

> Pre-registered redo ([contract §23](docs/disclosure_research_contract.md), `8bb5d9e`): tabular Q-learning across 10 independent trainings × 2 state representations × 4 scenarios (`540/540` jobs). Full tables: [Stage D.3 report (Chinese)](reports/disclosure_learning_redo_20261021/README.md).

- **Not accepted (`91/100` coverage):** All 9 failures occur in post-policy tables (8 in large firms); training-seed variance exceeds validation-seed variance by `14–18×`.
- **Greenwashing trap (`P1` supported, `Holm p = 0.031`):** Under information policy, Q-learners wash `23.7%` vs. `3.8%` for discrete NPV (`+19.9 pp`), losing a median `0.042 bp` per decision — buried under reward noise (`P2–P5` unresolved; excluded from Stage F claims).

</details>

<details>
<summary><b>Detailed Findings — MAS Mechanism-Design Upgrades (Contract §§29–32, 2,250 Runs, 40/41 Supported)</b></summary>

> Seven pre-registered confirmatory studies (`ff10f5b`, `6144298`) on disjoint 30-seed blocks (`71001–77030`, `2,250` runs, `0` pre-switch parity mismatches across `2,010` pairs). **40/41 Holm-corrected primary hypotheses supported, 1/41 (`G5`) honestly unresolved; all 41 verdicts invariant to excluding price-cap hits.** Proofs: [Propositions 3–6](docs/disclosure_dynamic_propositions.md) · Reports: [§§29–31](reports/disclosure_mas_upgrade_20261125/README.md) · [§32](reports/disclosure_mas_upgrade_20261125/README_sec32.md) · [JSON](reports/disclosure_mas_upgrade_20261125/mas_upgrade_analysis.json).

- **§29 Bayesian RMAB-Stackelberg audits (`330` runs, `6/6`):** Public history-only `S_obs` beats random `B` (`+0.120 SD`), `V` (`+0.313 SD`), `J` (`+0.257 SD`), and hidden clearing `S_obs_hid` (`+0.128 SD` despite `23.8%` vs. `92.1%` hit rate); `S_obs_sig` beats `2×` random budget `A2` at `1×` capacity (`+0.032 SD`, `57.0%` of oracle gain).
- **§30 Zero-leakage online empirical-belief learning (`240` runs, `6/6`):** `EmpiricalBeliefLearner` (discounted Beta–Binomial + Thompson sampling) preserves transparency (`+0.355 SD`), `V`-displacement (`+16.9 pp` small, `−19.3 pp` large), assurance escape (`−0.048 SD`), and hysteresis (`+0.087 SD`), while mapping Stackelberg's quantitative-communication boundary (`EB_S_obs − EB_B = −0.050 SD`).
- **§31 Partial-observability `50.5×` blindspot & remedies (`450` runs, `6/6`):** Under `detected_bayes`, 3-cycles and escape (`q_gap = −0.0269`) persist; scrutiny hysteresis (`γ = 0.7`) cures both without banning choice (`26.7% → 3.2%`, `97.3%` of transparency), and annual rotation (`ALL_ROT16_bayes`) eliminates escape (`+0.259 SD`, `q_gap = 0.000`).
- **§32B Phase transition & resource-cost Pareto frontier (`330` runs, `6/6`):** Hysteresis (`γ = 0.7`) cuts firm+verifier cost by `−2.89 bp` (`5.55 → 2.66 bp`); statutory floors cross a sharp transition above `a_ins = 0.0346` (`m006 − m003 = +0.1125 SD`, `m015` hits `0%` washing) and save `73%–90%` verifier effort via Jensen's inequality when `a*` is known ex ante.
- **§32C-1 Communication granularity (`270` runs, `4/5` supported, `1` unresolved):** `G`-band menus retain `62.8%` (`G=5`) and `72.0%` (`G=8`, 3 bits) of `S_obs` gain; unquantified 2-band watchlist labels do not rescue empirical learners (`G5 = −0.012 SD`, `Holm p = 0.539`, `unresolved`).
- **§32A & §32C-2 Persistence `Q` & non-ESG `AI-washing` (`360` + `270` runs, `12/12`):** Under `Q(0.505, 0.423)`, `Q_S_obs` overtakes transparency (`+0.012 SD`) and hysteresis exceeds `3×` transparency's gain; high-noise signal filtering (`σ_r = 0.351`) maps the SNR limit (`−0.017 SD`). In [`ai_washing`](configs/domains/ai_washing.json), all 6 contrasts replicate on both full `n = 30` and clean `n = 15` subsets (`57.6% → 4.4%` washing; `+0.268 SD` over transparency).

</details>

<details>
<summary><b>Detailed Findings — Empirical Anchoring (Stages I &amp; J) &amp; Early Diagnostics</b></summary>

- **Stage I — Financing premium ([contract §26](docs/disclosure_research_contract.md), [estimate](reports/disclosure_financing_premium_20261027/README.md), [model](reports/disclosure_stage_i_20261027/README.md)):** Across 41,662 non-financial A-share firm-years (2009–2024), +1 SD Huazheng score associates with `−28.0 bp [23.4, 32.5]` lower next-year debt cost (`−11.9 bp` within-firm; `−0.6 bp` for CSI 300 alone; bond spreads `−6.8 bp`). Model's local equity-channel financing slope is `~2.2 bp/SD`; matching `25.75 bp/SD` via direct lender pricing preserves all 8 primary contrast signs (`8/8` Holm-supported) but pushes ratings to the ceiling (quarter lag rank autocorrelation `0.67` vs. `0.93` in data).
- **Stage J — Investor response ([contract §27](docs/disclosure_research_contract.md), [report](reports/disclosure_investor_response_20261028/README.md)):** Across 2023–2025 updates, +1 notch associates with `+0.12 pp [0.07, 0.17]` fund ownership (13,871 firm-years, sensitive to 2024 revision) and +1 SD with `−14.5 bp [3.0, 26.0]` implied cost of equity (6,160 firm-years; robust across 3 variants); 2-month returns show no significant response (`+0.14 pp [−0.17, +0.45]`). Model investor responses are stronger (`2.33%` quarterly price move; `32.4 bp/SD` dividend-yield slope).
- **Early diagnostics (pre-Stage B):** Securities Law Art. 197(2) CNY 10M cap ≈ `0.01%` of median CSI 300 cap ([evidence table](docs/disclosure_empirical_magnitudes_20261012.md)); initial dev fines were `~50×` statutory cap ([wash diagnosis](reports/disclosure_wash_diagnosis_20261012/README.md)); Schlag imitation rule fixed zero-taste drift ([Stage C report](reports/disclosure_imitation_diagnosis_20261013/README.md)).

</details>

<details>
<summary><b>Single-Asset Market Foundation (Stages 1–3), Local Web/Desktop UIs &amp; Offline Desk</b></summary>

Before adding multi-asset disclosure, Stage 1 validated stylized financial facts (fat tails, volatility clustering, endogenous liquidity): frozen **v15** passed **`22/22`** formal acceptance checks (`50` new seeds × `16` scenarios = `800` runs; [analysis](reports/stage1_iter6_20260926/analysis.md), [frozen source](reports/stage1_iter6_20260926/frozen_stage1_source.zip)). Stage 2 adds information graphs, investor bandits, and firm Q-learning ([report](reports/stage2_20260926/analysis.md)); Stage 3 replays SEC 8-K snapshots ([report](reports/stage3_20261003/analysis.md)).

**Web interface** (Stage 1–3 single-asset app; requires Node.js 22.12+):

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,web]"
cd web && npm ci && npm run build && cd ..
python -m abm.web --open
```

Opens `http://127.0.0.1:8765` (EN / 中文 toggle).

**Desktop interface** (PySide6 + VisPy):

```sh
python -m pip install -c requirements-lock.txt -e ".[plot,desktop]"
python -m abm.desktop --mode live --config configs/stage2.json --run-dir runs/stage2_live
python -m abm.desktop --mode replay --run-dir runs/stage2_live
```

**Offline static policy desk** (zero model dependencies):

```sh
python showcase/build.py --output _site
python -m http.server 8080 --bind 127.0.0.1 --directory _site
```

**Developers & empirical scripts:**
- Full dev & tests: `python -m pip install -c requirements-lock.txt -e ".[all,dev]"` then `python -m pytest`.
- Empirical scripts: `python -m pip install -c requirements-lock.txt -e ".[empirical]"` (licensed vendor inputs remain separate; public mechanism tests use synthetic data).

</details>

<details>
<summary><b>Research Roadmap</b></summary>

- [x] Single-asset market foundation (Stage 1): frozen v15 formal acceptance `22/22`
- [x] Multi-asset market (`57/60` PASS, `3` FAIL kept on record; `60/60` bit-exact order-flow replay) & CSI 300 empirical start (`300/300`)
- [x] Inspection-game propositions & capped fines (Stage B), Schlag imitation fix (Stage C), Q-learning redo (Stage D.3: `91/100`, not accepted)
- [x] Targeted audits (Stage E.1), strategic assurance providers (Stage E.2), formal policy grid (Stage F) & joint robustness (§24)
- [x] Empirical persistence (Stage H), financing premium (Stage I) & investor response (Stage J)
- [x] MAS theory & mechanism-design upgrades (§§29–32, Propositions 3–6, `2,250` runs, `40/41` supported) & 11-figure reproduction package ([`paper/`](paper/README.md))
- [x] Live interactive browser policy desk (`v0.4.0` Panels ①–④) & GPU/CPU batch compute backends (`abm.compute`)
- [ ] Rating disagreement
- [ ] Joint empirical calibration of persistence, financing incentives & investor responses
- [ ] Empirical enforcement intensity & cost estimation (Stage K), global sensitivity (Stage L), out-of-sample policy tests (Stage M), equal-cost & behavioural extensions (Stages N–O)

</details>

---

## Research Standards & Citation

- **Pre-registered:** Primary hypotheses, seeds, and designs are committed to [docs/disclosure_research_contract.md](docs/disclosure_research_contract.md) before execution.
- **Failures stay on record:** Rejected persistence dynamics, failed Q-learning coverage, and unresolved `G5` are preserved openly.
- **Traceable bytes:** Evidence archives preserve SHA-256 hashes; vendor datasets without redistribution licences are excluded while collection scripts and hash manifests remain included.

If you build on this code or paper, please cite:

```bibtex
@unpublished{lin2026greenwashing,
  title  = {Greenwashing Moves to Where Enforcement Is Weakest: Pre-Registered Experiments in an Artificial Market},
  author = {Lin, Ellis},
  year   = {2026},
  note   = {SSRN Working Paper 7640081; code repository: https://github.com/kanzaler123/financial-ABM},
  url    = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7640081}
}
```

Software citation metadata: [`CITATION.cff`](CITATION.cff).

## Documentation

| Reference | Language | Purpose |
|---|---|---|
| [Model source (`src/abm/disclosure/`)](src/abm/disclosure/) | Code | Multi-asset disclosure game, RMAB-Stackelberg auditor, assurance & learners |
| [Paper reproduction (`paper/`)](paper/README.md) | English | Deterministic 11-figure & descriptive-statistics reproduction |
| [Review corrections](docs/review_corrections_20261116.md) | English | Statistical corrections, implementation changes & pending recomputations |
| [Contribution guide](CONTRIBUTING.md) | English / 中文 | Setup, research rules & [`good first issue`](https://github.com/kanzaler123/financial-ABM/labels/good%20first%20issue) pointers |
| [Research contract](docs/disclosure_research_contract.md) | Chinese / English | Frozen pre-registered designs, assumptions & acceptance criteria |
| [Documentation index](docs/README.md) | Primarily Chinese | Plans, Propositions 1–6, technical notes & archived research |
| [Operating guide](OPERATIONS.md) | Chinese | Single-asset Stage 1–3 web/desktop application manual |
| [Showcase maintenance](showcase/README.md) | Chinese | Static browser desk build, source data & visual assets |

---

<sub>Financial ABM · Research prototype. Inspectable mechanisms, traceable evidence. Not investment advice.</sub>
