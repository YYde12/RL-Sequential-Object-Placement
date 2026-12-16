import os
import numpy as np
import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed 
from rl_tetris_env import TetrisEnv

# 🌟 【新增】：自定义回调函数，确保 VecNormalize 的统计数据与模型同步保存
class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, name_prefix: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"{self.name_prefix}_{self.num_timesteps}_steps.pkl")
            self.training_env.save(path)
            if self.verbose > 0:
                print(f"[{self.num_timesteps} steps] VecNormalize stats saved to {path}")
        return True

# 🌟【ActionMasker 提取函数】：必须定义在 make_env 之前，且在模块顶层（SubprocVecEnv 序列化需要）
def mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()

def make_env(rank, seed=0): 
    def _init():
        env_seed = seed + rank
        # Initialize the environment with the possible minimum and maximum grid sizes
        env = TetrisEnv(min_grid_size=(8, 16), max_grid_size=(10, 16))
        # 🌟【核心修复】：在进入多进程前，用 ActionMasker 包装环境
        env = ActionMasker(env, mask_fn)
        
        env.action_space.seed(env_seed)
        env.reset(seed=env_seed)
        
        return env
        
    set_random_seed(seed)
    return _init

def linear_lr_schedule(lr_start: float = 3e-4, lr_end: float = 5e-5):
    """
    线性学习率衰减调度器。
    SB3 会在每次更新前调用此函数，传入 progress_remaining ∈ [1.0, 0.0]：
      - 训练开始时 progress_remaining = 1.0 → 返回 lr_start (3e-4)
      - 训练结束时 progress_remaining = 0.0 → 返回 lr_end   (5e-5)
    """
    def schedule(progress_remaining: float) -> float:
        return lr_end + (lr_start - lr_end) * progress_remaining
    return schedule

if __name__ == "__main__":
    models_dir = "./tetris_models/"
    os.makedirs(models_dir, exist_ok=True)

    num_cpu = 8
    total_timesteps = 22000000

    # 五次独立训练使用不同的 base_seed
    seeds = [42] #123, 224, 377, 999

    for run_idx, base_seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"🚀  Run {run_idx + 1}/{len(seeds)} | Base Seed: {base_seed}")
        print(f"{'='*60}")

        # 每个 run 独立的日志目录和模型目录，便于 TensorBoard 对比
        run_log_dir    = f"./tetris_tensorboard/seed_{base_seed}/"
        run_models_dir = f"{models_dir}/seed_{base_seed}/"
        os.makedirs(run_log_dir, exist_ok=True)
        os.makedirs(run_models_dir, exist_ok=True)

        # 构建环境
        env = SubprocVecEnv([make_env(i, seed=base_seed) for i in range(num_cpu)])
        env = VecMonitor(env, run_log_dir)

        # 🌟 【新增】：套上 VecNormalize 包装器
        # norm_obs=False: 因为你的状态已经是 0 和 1 的矩阵，不需要归一化
        # norm_reward=True: 开启奖励归一化，极大稳定 Critic 网络
        # clip_reward=10.0: 防止极端大奖或重罚导致梯度爆炸
        env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

        # 1. 模型保存回调
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=run_models_dir,
            name_prefix="maskable_ppo_tetris"
        )

        # 2. 🌟 【新增】：VecNormalize 统计数据保存回调
        save_vecnorm_callback = SaveVecNormalizeCallback(
            save_freq=50000,
            save_path=run_models_dir,
            name_prefix="vecnormalize_tetris"
        )

        # 3. 组合回调
        callback_list = CallbackList([checkpoint_callback, save_vecnorm_callback])

        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=run_log_dir,
            device='cpu',
            learning_rate=linear_lr_schedule(lr_start=3e-4, lr_end=5e-5),  # 线性衰减: 3e-4 → 5e-5
            batch_size=128,
            n_steps=2048,
            ent_coef=0.02,
            gamma=0.99,
            seed=base_seed
        )

        try:
            model.learn(
                total_timesteps=total_timesteps,
                callback=callback_list,  # 使用组合后的 callback
                progress_bar=True
            )
            # 训练结束时的最终保存
            model.save(f"{run_models_dir}/maskable_ppo_dynamicSize_final")
            env.save(f"{run_models_dir}/vecnormalize_dynamicSize_final.pkl")
            print(f"✅ Run {run_idx + 1}/{len(seeds)} (seed={base_seed}) completed successfully!")

        except KeyboardInterrupt:
            # 意外中断时的紧急保存
            print(f"\n⚠️ Keyboard interrupt at Run {run_idx + 1}/{len(seeds)} (seed={base_seed}), saving immediately...")
            model.save(f"{run_models_dir}/maskable_ppo_dynamicSize_interrupted")
            env.save(f"{run_models_dir}/vecnormalize_dynamicSize_interrupted.pkl")
            print("Current progress has been saved.")
            break  # 中断后退出整个 seed 循环

        finally:
            env.close()

    print("\n🎉  All runs finished!")