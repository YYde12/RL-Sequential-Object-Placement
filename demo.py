"""Small deterministic contact-greedy baseline. No model or training required."""
import argparse
import numpy as np
from rl_tetris_env import TetrisEnv


def run(width, seed):
    env = TetrisEnv((width, 16), (width, 16))
    obs, _ = env.reset(seed=seed)
    assert obs.shape == env.observation_space.shape
    count = 0
    for _ in range(65):
        mask = env.action_masks(top_k=1)
        assert mask.sum() == 1
        before = env.voxel_map.copy()
        obs, _, done, truncated, _ = env.step(int(np.argmax(mask)))
        assert np.all(env.voxel_map[before])
        count += int(env.voxel_map.sum() > before.sum())
        if done or truncated:
            break
    print(f"{width}x16 | seed {seed} | {count} placements | fill {env.voxel_map.mean():.2%}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, choices=[8, 9, 10], default=10)
    args = parser.parse_args()
    run(args.width, args.seed)
