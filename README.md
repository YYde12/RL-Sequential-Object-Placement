# ![Sequential Object Placement using Reinforcement Learning — Yu Yu, TU Darmstadt](assets/cover.png)

**Can a packing agent make better decisions if it first rules out poor placements?** In sequential packing, the next piece is unknown and every placement is final. A move that fits today can leave a gap that no later piece can reach.

This thesis combines **MaskablePPO** with a contact-based heuristic. On the 10 × 16 board, the policy filled **94.12%** of the available area on average. In the 15 × 10 × 8 container, it achieved **86.17%** mean fill, **11.29 percentage points** above the best heuristic.

[Algorithm](#algorithm) · [Results](#results) · [Quick start](#quick-start) · [Training](#training) · [Code guide](#code-guide) · [Reference](#reference)

| 2D · Tetromino packing | 3D · Suitcase packing |
|:---:|:---:|
| [![2D pieces stacking in a rectangular grid](media/packing-2d.gif)](media/packing-2d.mp4) | [![Suitcases filling a simulated container](media/packing-3d.gif)](media/packing-3d.mp4) |
| [Watch full video · 61 s](media/packing-2d.mp4) | [Watch full video · 23 s](media/packing-3d.mp4) |

*Previews play at roughly 2× speed. Each video shows individual runs. The tables below report averages across test sequences.*

> **Public release** · Includes 2D source code and a runnable baseline. The 3D implementation is confidential. Only its demonstration and aggregate results are shared.

## Algorithm

**The heuristic narrows the choices. The policy makes the decision.** The actor produces a score for every column and rotation. In parallel, the environment checks which moves fit and ranks them by contact. MaskablePPO applies the resulting mask before selecting a move.

[![2D policy and geometry branches. In this example 34 of 40 actions fit, and 20 remain after contact ranking.](assets/architecture.png)](assets/architecture.svg)

*Worked example from the 2D environment after 17 greedy placements on a 10 × 16 board, seed 42. Each mask column represents a horizontal position and each row a relative rotation. The policy branch illustrates how PPO would use this observation. [Open vector diagram](assets/architecture.svg)*

### What happens to the 40 actions?

| Filter | Decision | Actions left in this example |
|---|---|---:|
| 1 · Width | Does the rotated piece stay inside the side walls? | 34 |
| 2 · Vertical drop | Can the piece land without penetration or overflow? | 34 |
| 3 · Contact | Which legal moves have the strongest contact with the floor, walls or existing pieces? | 20 |

The second filter rejects no additional moves in this example. Near the top of a full board it can reject many. The third filter deliberately excludes some legal moves. That can simplify exploration, although it can also remove a useful choice.

<details>
<summary><strong>Implementation details · state, actions, reward and termination</strong></summary>

- **State.** A 4 × 4 piece bitmap contributes 16 inputs. A padded 10 × 16 occupancy grid contributes 160. Cells outside the active board are marked occupied. The default training generator shuffles 13 copies of each of five piece types.
- **Action.** Each column has four relative quarter-turns. For action 13, integer division by four gives column 3 and the remainder gives one quarter-turn from the spawn orientation.
- **Contact score.** The code counts left, right and bottom contacts, excluding edges internal to the new piece. A lower integer mean cell height breaks ties. The thesis calls the approach Maximum Touching Area (MTA). The supplied code uses MCA for its contact score.
- **Reward.** A valid placement earns 1. Each new complete row earns the board width. The height penalty is 0.05 times the mean height of the placed cells. Each additional hole costs 2. Completed rows remain occupied.
- **Termination.** When no placement fits, the mask exposes action zero so the failure branch can end the episode. A full board or exhausted sequence also ends it. During training, the environment can stop early when holes exceed the board width. The failure penalty depends on the unused fraction.

See [the environment implementation](rl_tetris_env.py) for the exact branches.

</details>

## Results

### How does the policy compare with the best heuristic?

The main evaluation uses 100 test sequences with the same placement rules and sequences for each method. Fill rate is occupied area in 2D or occupied volume in 3D, divided by container capacity. Differences below use percentage points (pp).

| Selected experiments | MaskablePPO-MTA | Best heuristic | Difference |
|---|---:|---:|---:|
| 2D · 10 × 16 | **94.12%** | 93.78% | +0.34 pp |
| 2D · 9 × 16 | **93.50%** | 93.47% | +0.03 pp |
| 3D · 20 × 20 × 20 | **86.97%** | 86.48% | +0.49 pp |
| 3D · 15 × 10 × 8 | **86.17%** | 74.88% | **+11.29 pp** |
| 3D · 10 × 8 × 6 | **81.44%** | 71.79% | +9.65 pp |

*Thesis Tables 5.2–5.5. Differences use the displayed means. These comparisons are descriptive.*

On the 10 × 16 board the policy placed an average of **37.65 pieces**, compared with **37.51** for the best heuristic. The largest 3D margin occurred in the medium container (15 × 10 × 8). The policy packed **12.37 suitcases** on average, compared with **10.00** for the best heuristic.

### Does contact ranking improve the learned policy?

This ablation keeps the learning approach fixed and changes the action filter. The baseline here is MaskablePPO with feasibility checks alone.

![Adding contact ranking raises mean fill by 0.50, 0.78 and 1.03 percentage points as the board narrows.](assets/ablation.png)

The gain increased as the board narrowed, from **0.50 pp** at width 10 to **1.03 pp** at width 8.

<details>
<summary><strong>View mean and minimum fill rates · thesis Table 5.1</strong></summary>

| Grid | Mean · feasibility | Mean · ranked | Minimum · feasibility | Minimum · ranked |
|---|---:|---:|---:|---:|
| 10 × 16 | 93.62% | 94.12% | 87.50% | 87.50% |
| 9 × 16 | 92.72% | 93.50% | 83.33% | 86.11% |
| 8 × 16 | 91.25% | 92.28% | 78.12% | 84.38% |

The minimum is the lowest observed fill in the test set. On the 8 × 16 board it increased by 6.26 pp.

</details>

## Quick start

Run a **contact-greedy baseline** locally with Python 3.12. It uses the highest-ranked candidate at every step and needs no GPU or checkpoint.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --width 10 --seed 42
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Try widths 8, 9 or 10.

**Example output** from a single baseline episode

```text
10x16 | seed 42 | 38 placements | fill 95.00%
```

This individual score is not directly comparable to a trained policy’s mean over 100 sequences.

## Training

The default job requests **22 million environment steps**. For a short trial, reduce `total_timesteps` in [train.py](train.py) before starting. One rollout collects 16,384 transitions.

```bash
python -m pip install -r training.txt
python train.py
```

<details>
<summary><strong>Training configuration and TensorBoard</strong></summary>

| Setting | Default |
|---|---|
| Policy | MaskablePPO · MLP |
| Parallelism | 8 CPU workers × 2,048 steps |
| Board sizes | 8 × 16, 9 × 16, 10 × 16 |
| Batch size / seed | 128 / 42 |
| Learning rate | Linear decay from 0.0003 to 0.00005 |
| Discount / entropy coefficient | 0.99 / 0.02 |
| Normalization | Rewards only |

Run `tensorboard --logdir tetris_tensorboard` to inspect training logs.

</details>

<details>
<summary><strong>Checkpoint playback and fine-tuning</strong></summary>

After training, run `python test.py` in a graphical session. The script loads `tetris_models/seed_42/maskable_ppo_dynamicSize_final.zip` and displays an 8 × 16 episode.

The separate [fine-tuning experiment](fine_tuning.py) uses a **16 × 16 maximum canvas**. Set `MODEL_PATH` and `VEC_NORM_PATH` to compatible model and normalization files before running it. The default 10 × 16 checkpoint has different input and action dimensions.

</details>

### Reproducibility

- **Verified locally** — The greedy demo ran on all three supported widths with seeds 42, 43 and 44.
- **Reported in the thesis** — The benchmark scores come from the original experiments. Full policy training, checkpoint evaluation and fine-tuning have not been independently repeated for this release.
- **Video scope** — The 2D recording includes a 13 × 16 board from a separate run. The default training range ends at width 10. The full thesis, pretrained weights and normalization files are excluded.

## Code guide

| Start with | Purpose |
|---|---|
| [demo.py](demo.py) | Try a single greedy episode |
| [rl_tetris_env.py](rl_tetris_env.py) | Inspect cached rotations, masking, rewards and the Gymnasium API |
| [heuristic_env.py](heuristic_env.py) | Explore the separate heuristic environment |
| [visualize_tetris.py](visualize_tetris.py) | Inspect geometry transformations and rendering helpers |
| [train.py](train.py) | Train the masked policy and save checkpoints |
| [test.py](test.py) | Watch a trained policy with a piece preview |
| [fine_tuning.py](fine_tuning.py) | Continue a compatible wider-board experiment |

## Reference

Yu Yu (2026). *Sequential Object Placement using Reinforcement Learning*. Master's thesis, Computational Engineering, Technische Universität Darmstadt. Submitted 7 December 2026.
