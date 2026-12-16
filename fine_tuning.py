import os
import torch
import torch.nn as nn
import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed 
from rl_tetris_env import TetrisEnv

# 🌟 【新增】：同步保存微调期间的归一化统计数据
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
            # 这里的 training_env 实际上是被 VecNormalize 包裹的 env
            self.training_env.save(path)
            if self.verbose > 0:
                print(f"[{self.num_timesteps} steps] VecNormalize stats saved to {path}")
        return True

# 1. Environment factory with Seed control
def make_env(rank, seed=42):
    def _init():
        env_seed = seed + rank
        env = TetrisEnv(min_grid_size=(8, 16), max_grid_size=(16, 16))
        
        env.action_space.seed(env_seed)
        env.reset(seed=env_seed)
        return env
        
    set_random_seed(seed)
    return _init

if __name__ == "__main__":
    log_dir = "./tetris_tensorboard/"
    models_dir = "./tetris_models/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # ================= Training Configuration =================
    LOAD_MODEL = True  
    MODEL_PATH = "tetris_models/ppo_nonPenetratingDropping-discrete_masked/shape1-4_size8-16x16y/maskable_ppo_tetris_50000000_steps.zip" 
    # 🌟 【新增】：对应的归一化数据路径 (请确保文件名与你训练时保存的匹配)
    VEC_NORM_PATH = "tetris_models/ppo_nonPenetratingDropping-discrete_masked/shape1-4_size8-16x16y/vecnormalize_tetris_50000000_steps.pkl" 
    if not LOAD_MODEL or not all(os.path.isfile(p) for p in (MODEL_PATH, VEC_NORM_PATH)):
        raise SystemExit("Set LOAD_MODEL and provide an existing model and matching VecNormalize file for a 16x16 canvas.")
    
    NEW_LEARNING_RATE = 5e-5  
    NEW_ENT_COEF = 0.01         
    BASE_SEED = 42
    # ==========================================================

    # 2. Initialize parallel environments for training
    num_cpu = 8
    env = SubprocVecEnv([make_env(i, seed=BASE_SEED) for i in range(num_cpu)])
    env = VecMonitor(env, filename=os.path.join(log_dir, "train_monitor.log"))

    # 🌟 【核心修改】：加载或初始化 VecNormalize
    if LOAD_MODEL and os.path.exists(VEC_NORM_PATH):
        print(f"🔄 Loading VecNormalize stats from: {VEC_NORM_PATH}")
        # 加载历史均值和方差，继续训练并允许更新统计数据
        env = VecNormalize.load(VEC_NORM_PATH, env)
        env.training = True 
        env.norm_reward = True
    else:
        print("⚠️ No VecNormalize stats found! Starting fresh normalization.")
        env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # Create an independent evaluation environment 
    eval_env = DummyVecEnv([make_env(999, seed=BASE_SEED + 1000)]) 
    eval_env = VecMonitor(eval_env, filename=os.path.join(log_dir, "eval_monitor.log"))
    
    # 🌟 【核心修改】：评估环境也必须加载相同的归一化数据！
    # 评估时不更新统计数据 (training=False)，且不需要奖励归一化 (norm_reward=False)
    if LOAD_MODEL and os.path.exists(VEC_NORM_PATH):
        eval_env = VecNormalize.load(VEC_NORM_PATH, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
    else:
        eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False)

    # 3. Callback configuration
    checkpoint_callback = CheckpointCallback(
        save_freq=50000, 
        save_path=models_dir,
        name_prefix="maskable_ppo_finetune" 
    )

    # 🌟 【新增】：保存微调时的 VecNormalize 统计数据
    save_vecnorm_callback = SaveVecNormalizeCallback(
        save_freq=50000, 
        save_path=models_dir, 
        name_prefix="vecnormalize_finetune"
    )

    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=models_dir,      
        log_path=log_dir,                     
        eval_freq=10000,                      
        deterministic=True,                   
        render=False,
        n_eval_episodes=50                    
    )
    
    # 🌟 【修改】：将所有 Callback 组合起来
    callback_list = CallbackList([checkpoint_callback, save_vecnorm_callback, eval_callback])

    # 4. Define or Load the model
    reset_timesteps = True 
    
    if LOAD_MODEL and os.path.exists(MODEL_PATH):
        print(f"🔄 Loading existing model from: {MODEL_PATH}")
        
        custom_objects = {
            "ent_coef": NEW_ENT_COEF
        }
                
        model = MaskablePPO.load(
            MODEL_PATH, 
            env=env, 
            device='auto',
            custom_objects=custom_objects, 
            print_system_info=True,
        )
        
        model.learning_rate = NEW_LEARNING_RATE
        model.lr_schedule = lambda _: NEW_LEARNING_RATE 
        for param_group in model.policy.optimizer.param_groups:
            param_group["lr"] = NEW_LEARNING_RATE
            
        print(f"📉 Learning rate successfully updated to: {NEW_LEARNING_RATE}, ent_coef to: {NEW_ENT_COEF}")
        reset_timesteps = False 

    # 5. Start training / Fine-tuning
    total_timesteps = 24000000
    print(f"🚀 [Fine-Tuning MaskablePPO Policy] Training for {total_timesteps} steps on {num_cpu} CPU cores...")
    if not reset_timesteps:
        print("➡️ Continuing from previous timesteps (TensorBoard curves will append).")

    try:
        model.learn(
            total_timesteps=total_timesteps, 
            callback=callback_list, # 🌟 【修改】：使用组合的 callback_list
            progress_bar=True,
            reset_num_timesteps=reset_timesteps 
        )
        model.save(f"{models_dir}/maskable_ppo_finetune_final")
        env.save(f"{models_dir}/vecnormalize_finetune_final.pkl") # 🌟 保存最终归一化数据
        print("✅ Fine-tuning completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⚠️ Keyboard interrupt detected, saving model immediately...")
        model.save(f"{models_dir}/maskable_ppo_finetune_interrupted")
        env.save(f"{models_dir}/vecnormalize_finetune_interrupted.pkl") # 🌟 紧急保存归一化数据
        print("Current progress has been saved.")