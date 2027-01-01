# Reinforcement Learning for Highway Driving: DQN vs. PPO on `highway-env`

**Standard RL Project (SRLP)** — *Symbolic and Evolutionary Artificial Intelligence*  
University of Pisa, A.Y. 2025/2026  
**Author:** Alessio Grillo

---

## Overview

This repository contains the code, experimental pipeline, and LaTeX presentation for a comparative study of **Deep Q-Network (DQN)** and **Proximal Policy Optimization (PPO)** on tactical highway driving in [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) (`highway-fast-v0`).

Because cumulative reward alone can mask unsafe driving habits (such as tailgating driven by the environment's positive survival offset), agents are evaluated across return, collision rate, unsafe following fraction (`THW < 1.0 s`), computational efficiency, CPU inference latency, and zero-shot generalisation under traffic and road-layout shifts.

### Research Questions
1. **RQ1 — DQN vs. PPO:** How do DQN and PPO compare in learning speed, final return, collision rate, and unsafe following?
2. **RQ2 — Reward Shaping:** Does a training-only time-headway penalty (`HeadwayPenalty`) on DQN reduce unsafe following without degrading the original task reward?
3. **RQ3 — Generalisation:** How well do the learned policies transfer when traffic density (`dense`) or lane count (`lanes_4`) changes?

---

## Extensions Built on Top of Existing Libraries

`HighwayEnv`, `Gymnasium`, and `Stable-Baselines3` are used as external dependencies (not forked). Starting from the DQN baseline settings in `HighwayEnv`'s `scripts/sb3_highway_dqn.py`, this project implements:

- **Safety-Aware Reward Shaping (`HeadwayPenalty`):** A custom training-only `gym.Wrapper` that computes bumper-to-bumper time headway ($\mathrm{THW} = \text{gap} / v_{\text{ego}}$) to the closest leader in the ego lane and subtracts $0.2 \max(0, 1 - \mathrm{THW}/1.5)$ when $\mathrm{THW} < 1.5\text{ s}$, while preserving the unshaped reward in `info["base_reward"]`.
- **Unified Multi-Seed Experimental Pipeline:** 15 independent training runs (5 seeds $\times$ 3 configurations: `DQN main`, `PPO main`, and `DQN shaped`) under matched transition budgets (100,000 transitions per run; 1,500,000 total), shared `[256, 256]` ReLU MLP architecture (with separate actor and critic networks for PPO), $\text{lr} = 5\cdot 10^{-4}$, and $\gamma = 0.8$, with automatic resume/skip support.
- **Multi-Scenario & Baseline Evaluation Suite:** Deterministic evaluation over 30 fixed-seed episodes per model across three scenarios (`nominal`, `dense`, and `lanes_4`) for the `main` policies (`DQN`, `PPO`) and on `nominal` for `DQN shaped`, alongside two no-learning reference policies (`random` and `idle`) to quantify reward-hacking offsets.
- **Statistical & Diagnostic Analysis:** Initial-state stochasticity verification, per-seed aggregation with 95% Student-$t$ confidence intervals, Welch's $t$-tests with Cohen's $d$ and per-metric Bonferroni correction, single-thread CPU inference latency benchmarking (100 warm-up + 500 timed calls), dense-traffic crash breakdown with RGB snapshots, and automated export of LaTeX tables and PDF figures.

---

## Repository Structure

```text
SEAI_Project/
├── RL_AutonomousDriving.ipynb   # Self-contained notebook (MDP, training, eval, stats, plots)
├── requirements.txt             # Python dependencies
└── experiments/
    ├── runs/                    # Trained models (model.zip), learning curves (curve.csv), and metadata (summary.json)
    ├── results/                 # Raw evaluation episodes, latency logs, and statistical test CSVs
    └── overleaf/                # Overleaf-ready presentation folder
        ├── main.tex             # 20-slide Beamer presentation source
        ├── presentation.pdf             # Compiled presentation PDF
        ├── figures/             # Auto-generated PDF figures and crash snapshot PNG
        └── tables/              # Auto-generated booktabs LaTeX tables
```

---

## How to Reproduce

### 1. Environment Setup
Install the required packages (`gymnasium>=1.0`, `highway-env>=1.10`, `stable-baselines3>=2.4`, `numpy`, `pandas`, `scipy`, `matplotlib`, `jinja2`):

```bash
pip install -r requirements.txt
```

Alternatively, open `RL_AutonomousDriving.ipynb` and run Section 7 with `INSTALL = True` (set `INSTALL = False` afterwards).

### 2. Smoke Test (Fast End-to-End Verification)
To verify the entire pipeline in a few minutes without overwriting full experiment outputs:
1. Set `SMOKE = True` in **Section 7** of `RL_AutonomousDriving.ipynb` (runs 2 seeds for 3,000 transitions into `smoke/`).
2. Restart the kernel and run all cells.

### 3. Full Experiment
1. Set `SMOKE = False` in **Section 7** (5 seeds $\times$ 3 configurations $\times$ 100,000 transitions).
2. Restart the kernel and run all cells from top to bottom.
   - Completed training runs containing `summary.json` are skipped automatically.
   - Analysis cells in **Section 14** can also be re-run standalone directly from the saved CSV/JSON files in `experiments/results/` (after running **Section 7** for imports and paths).
   - All figures and tables are exported directly to `experiments/overleaf/{figures,tables}`, ready to recompile `experiments/overleaf/main.tex` into the presentation PDF.

---

## References and Software

1. HighwayEnv: E. Leurent, *An Environment for Autonomous Driving Decision-Making*, 2018. <https://github.com/Farama-Foundation/HighwayEnv>
2. Gymnasium: M. Towers et al., arXiv:2407.17032, 2024. <https://github.com/Farama-Foundation/Gymnasium>
3. Stable-Baselines3: A. Raffin et al., JMLR 22(268), 2021. <https://github.com/DLR-RM/stable-baselines3>
4. DQN: V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 518, 2015.
5. PPO and GAE: J. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017; J. Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.
6. P. Henderson et al., *Deep Reinforcement Learning That Matters*, Proc. 32nd AAAI Conference on Artificial Intelligence (AAAI-18), 2018.
7. R. Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, Advances in Neural Information Processing Systems 34 (NeurIPS), 2021.
8. J. Cohen, *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.), Lawrence Erlbaum Associates, 1988.
9. Farama Foundation, HighwayEnv, `scripts/sb3_highway_dqn.py` (starting point for DQN network, learning rate, buffer, batch size, gamma, and update schedule). <https://github.com/Farama-Foundation/HighwayEnv/blob/master/scripts/sb3_highway_dqn.py>
