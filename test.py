import time
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sb3_contrib import MaskablePPO
from rl_tetris_env import TetrisEnv
from stable_baselines3.common.utils import set_random_seed 

# 🎨 现代感 Hex 调色板
SHAPE_COLORS = {
    0: '#F39C12',  # L
    1: '#9B59B6',  # T
    2: '#F1C40F',  # Square
    3: '#00BCD4',  # Bar
    4: '#3498DB',  # 反向 L
    5: '#E74C3C',  # Z
    6: '#2ECC71'   # 反向 Z
}

def play_game(model_path, num_episodes=5, render=True, base_seed=42):
    """
    Evaluates a trained MaskablePPO model on the Tetris environment,
    with a 'Current Piece' preview window.
    """
    set_random_seed(base_seed)
    
    env = TetrisEnv(min_grid_size=(8, 16), max_grid_size=(10, 16), Test = True)
    env.action_space.seed(base_seed)
    
    print(f"Loading model from: {model_path}")
    try:
        model = MaskablePPO.load(model_path)
    except FileNotFoundError:
        print("❌ Model file not found, please check the path.")
        return
    
    all_rewards = []
    all_steps = []

    if render:
        plt.ion()
        # 布局设计：左边占大部分画主图，右边画小图
        fig = plt.figure(figsize=(10, 10))
        gs = gridspec.GridSpec(4, 3, figure=fig)
        
        # 主游戏区 (占据左侧两列，跨越所有行)
        ax_main = fig.add_subplot(gs[:, 0:2])
        # 当前方块预览区 (占据右侧一列的上面一部分)
        ax_preview = fig.add_subplot(gs[0:1, 2])
        
        # 预留右下方空白区域写文字 (可选)
        ax_info = fig.add_subplot(gs[1:, 2])
        ax_info.axis('off')
    
    print(f"🚀 Start testing {num_episodes} games with Base Seed {base_seed}...")
    
    for i in range(num_episodes):
        episode_seed = base_seed + i
        obs, _ = env.reset(seed=episode_seed)
        
        color_map = np.full((env.W, env.H), -1, dtype=int)
        
        done = False
        total_reward = 0  
        
        while not done:
            # 1. 获取当前方块的类型和出生时的随机旋转状态
            current_type = env.current_obj_type
            spawn_rot = env.current_spawn_rot
            
            # 2. 从环境缓存中提取该方块在出生状态下的网格坐标
            piece_cache = env.piece_cache[current_type][spawn_rot]
            piece_dx = piece_cache['dx']
            piece_dy = piece_cache['dy']
            piece_color = SHAPE_COLORS.get(current_type, 'gray')
            
            # --- 渲染当前方块预览图 ---
            if render:
                ax_preview.clear()
                # 设定一个 4x4 的小框来展示方块
                ax_preview.set_xlim(0, 4)
                ax_preview.set_ylim(0, 4)
                ax_preview.set_xticks([])
                ax_preview.set_yticks([])
                ax_preview.set_title("Current Piece", fontsize=12, fontweight='bold')
                
                # 将方块画在 4x4 网格的中央 (做简单的偏移居中)
                offset_x = (4 - (piece_cache['max_dx'] + 1)) / 2
                offset_y = (4 - (piece_cache['max_dy'] + 1)) / 2
                
                for px, py in zip(piece_dx, piece_dy):
                    rect = plt.Rectangle((px + offset_x, py + offset_y), 1, 1, 
                                         facecolor=piece_color, edgecolor='white', linewidth=1.5)
                    ax_preview.add_patch(rect)
            
            # --- 运行模型预测并执行动作 ---
            current_action_masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=current_action_masks, deterministic=True)
            
            x_target = int(action / 4)
            rot_idx = int(action % 4)
            
            # 记录执行动作前的旧地图
            prev_voxel_map = env.voxel_map.copy()
            
            print(f"Action: (X={x_target}, Rot_idx={rot_idx}) | Type: {current_type} | Rot: {spawn_rot}")
            
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

            # 对比地图差异，涂上颜色
            new_blocks = env.voxel_map & ~prev_voxel_map
            color_map[new_blocks] = current_type

            # --- 渲染主游戏区 ---
            if render:
                ax_main.clear()
                ax_main.set_xlim(0, env.W)
                ax_main.set_ylim(0, env.H)
                ax_main.set_title(f"Reinforcement Learning: MaskablePPO\nEpisodes {i+1} (Grid: {env.W}x{env.H} | Seed {episode_seed})\nPieces: {env.steps - 1}", fontsize=14)
                ax_main.grid(True, linestyle='--', alpha=0.3)
                ax_main.set_xticks(range(env.W + 1))
                ax_main.set_yticks(range(env.H + 1))

                for x in range(env.W):
                    for y in range(env.H):
                        if env.voxel_map[x, y]:
                            shape_id = color_map[x, y]
                            color = SHAPE_COLORS.get(shape_id, 'gray')
                            
                            rect = plt.Rectangle((x, y), 1, 1, facecolor=color, edgecolor='white', linewidth=1.5)
                            ax_main.add_patch(rect)
                
                # 更新状态文本
                ax_info.clear()
                ax_info.axis('off')
                info_text = (f"X: {x_target}\n"
                             f"Rot: {rot_idx}\n\n"
                             f"Step Reward: {reward:.1f}\n"
                             f"Total Score: {total_reward:.1f}")
                ax_info.text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center')
                
                plt.draw()
                # 稍微放慢一点动画速度，方便你看清方块和放置过程
                plt.pause(0.02) 

        all_rewards.append(total_reward)

        if env.voxel_map.all(): 
            final_pieces = env.steps
        else:
            final_pieces = env.steps - 1 if env.steps > 0 else 0
        all_steps.append(final_pieces)

        print(f"✅ Game {i+1} Finished | Grid: {env.W}x{env.H} | Total Pieces: {final_pieces} | Score: {total_reward:.1f}")
        
        if render:
            time.sleep(1.5)

    if render:
        plt.ioff()
        plt.show()

    print("\n" + "="*40)
    print(f"📊 Test Results Summary ({num_episodes} Rounds)")
    print(f"Average Score:  {np.mean(all_rewards):.2f}")
    print(f"Average Pieces: {np.mean(all_steps):.2f}")
    print(f"Max Pieces:     {np.max(all_steps)}")
    print("="*40)

if __name__ == "__main__":
    model_path = "tetris_models/seed_42/maskable_ppo_dynamicSize_final.zip"
    
    play_game(model_path, num_episodes=1, render=True, base_seed=40000)