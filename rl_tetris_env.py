import gymnasium as gym
import random
from gymnasium import spaces
from shapely.geometry import Polygon, Point, box
import numpy as np
from visualize_tetris import transform_object, get_min_max, get_occupied_voxels
from scipy.ndimage import label

def update_heightmap_by_area(height_map, poly, W, H):
    """
    Compute the exact intersection area between the polygon and each 1x1 grid cell.
    """
    minx, miny, maxx, maxy = poly.bounds
    
    start_x = max(0, int(np.floor(minx)))
    end_x = min(W - 1, int(np.floor(maxx)))
    start_y = max(0, int(np.floor(miny)))
    end_y = min(H - 1, int(np.floor(maxy)))
    
    for x in range(start_x, end_x + 1):
        for y in range(start_y, end_y + 1):
            cell_poly = box(x, y, x + 1, y + 1)
            if poly.intersects(cell_poly):
                try:
                    clean_poly = poly if poly.is_valid else poly.buffer(0)
                    intersection_area = clean_poly.intersection(cell_poly).area
                    if intersection_area > 1e-4:
                        height_map[x, y] += intersection_area
                except Exception as e:
                    print(f"Warning: Cell area computation failed: {e}")
                    
    return height_map

class TetrisEnv(gym.Env):
    def __init__(self, min_grid_size=(8, 16), max_grid_size=(10, 16), Test = False):
        super(TetrisEnv, self).__init__()
        self.min_W, self.min_H = min_grid_size
        self.max_W, self.max_H = max_grid_size
        # Initial default size
        self.W, self.H = self.min_W, self.min_H 

        self.test = Test
        
        self.shapes = {
            0: np.array([[0, 0, 2, 2, 1, 1, 0], [0, 3, 3, 2, 2, 0, 0]]), # L
            1: np.array([[0, 0, 1, 1, 2, 2, 3, 3, 0], [0, 1, 1, 2, 2, 1, 1, 0, 0]]), # T
            2: np.array([[0, 0, 2, 2], [0, 2, 2, 0]]), # Square
            3: np.array([[0, 0, 4, 4], [0, 1, 1, 0]]), # Bar
            4: np.array([[0, 0, 1, 1, 2, 2, 0], [0, 3, 3, 1, 1, 0, 0]]), # L
            5: np.array([[0, 0, 1, 1, 2, 2, 1, 1, 0], [0, 2, 2, 3, 3, 1, 1, 0, 0]]), # z
            6: np.array([[0, 0, 1, 1, 3, 3, 2, 2, 0], [0, 1, 1, 2, 2, 1, 1, 0, 0]]) # z
        }
        # Precompute the relative occupied cells for all pieces (voxel cache)
        self.piece_cache = {}
        for obj_id, shape in self.shapes.items():
            self.piece_cache[obj_id] = {}
            for rot_idx, angle in enumerate([0, 90, 180, 270]):
                oriented = np.round(transform_object(shape, angle, [0, 0])).astype(int)
                min_x, max_x, min_y, max_y = get_min_max(oriented)
                
                # Shift to the local origin (0, 0)
                shifted_pos = oriented.copy()
                shifted_pos[0, :] -= min_x
                shifted_pos[1, :] -= min_y
                
                # [Only during initialization] call the most expensive Shapely polygon conversion
                # to obtain the occupied grid cells
                rows, cols = get_occupied_voxels(shifted_pos)
                self.piece_cache[obj_id][rot_idx] = {
                    'dx': rows.astype(int),
                    'dy': cols.astype(int),
                    'max_dx': rows.max(),
                    'max_dy': cols.max()
                }
        # Initial rotation
        self.current_spawn_rot = 0

        # Action space: fixed to all possible choices under the maximum width
        # (max_W * 4 rotation states)
        self.action_space = spaces.Discrete(self.max_W * 4)
        
        # Observation space: local features (9) + global container with maximum size (max_W * max_H)
        obs_len = 16 + self.max_W * self.max_H
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(obs_len,), dtype=np.float32)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # [Core logic]: Randomly generate the board size between the specified minimum and maximum sizes for the current episode, test with fixed size
        if self.test == True:
            self.W = 8
            self.H = 16
        else:
            self.W = self.np_random.integers(self.min_W, self.max_W + 1)
            self.H = self.np_random.integers(self.min_H, self.max_H + 1)
        
        # Create the actual working area based on the current sampled W and H
        self.voxel_map = np.zeros((self.W, self.H), dtype=bool)
        self.steps = 0
        self.last_full_lines_count = 0

        # train
        pieces_0 = [0] * 13
        pieces_1 = [1] * 13
        pieces_2 = [2] * 13
        pieces_3 = [3] * 13
        pieces_4 = [4] * 13
        # pieces_5 = [5] * 6
        # pieces_6 = [6] * 6
        self.all_sequences = pieces_0 + pieces_1 + pieces_2 + pieces_3 + pieces_4
        self.np_random.shuffle(self.all_sequences)
        # 【新增】：为第一个出生的方块赋予 0-3 的随机初始旋转
        self.current_spawn_rot = self.np_random.integers(0, 4)

        self.seq_index = 0
        self.current_obj_type = self.all_sequences[self.seq_index]

        return self._get_obs(), {}

    def _decode_action(self, action: int):
        # 1. 解析出目标 X 坐标和相对旋转次数
        x_target = int(action // 4)
        relative_rot_idx = int(action % 4) # 这是 AI 输出的"相对旋转次数" (0, 1, 2, 3)
        
        # 2. 【核心修改】：计算真正的绝对旋转索引
        # 绝对状态 = (出生状态 + 相对旋转次数) % 4
        absolute_rot_idx = (self.current_spawn_rot + relative_rot_idx) % 4
        
        # 3. 获取对应的真实物理角度
        angle = [0, 90, 180, 270][absolute_rot_idx]
        
        # 返回 absolute_rot_idx 而不是 relative_rot_idx，
        # 这样 action_masks 和 step 就能直接拿到正确的真实缓存和角度！
        return x_target, absolute_rot_idx, angle

    def _drop_from_cache(self, rot_idx: int, x_target: int):
        """
        纯缓存版落子，完全绕开 Shapely。
        直接使用 piece_cache 里预计算好的网格偏移执行重力下落。
        供 action_masks 内部高频调用，速度远快于 _get_lowest_legal_pos。

        Returns
        -------
        success : bool
        final_rows : np.ndarray | None   — 落定后的 X 网格索引
        final_cols : np.ndarray | None   — 落定后的 Y 网格索引
        """
        cache     = self.piece_cache[self.current_obj_type][rot_idx]
        base_rows = cache['dx']           # 相对 x 偏移（零点化）
        base_cols = cache['dy']           # 相对 y 偏移（零点化）
        max_dy    = cache['max_dy'] + 1   # 方块高度（格数）

        start_y_idx = self.H - max_dy
        if start_y_idx < 0:
            return False, None, None

        current_rows  = base_rows + x_target
        current_y_idx = start_y_idx

        while True:
            current_cols = base_cols + current_y_idx

            # 出生碰撞检测（死局）
            if self.voxel_map[current_rows, current_cols].any():
                return False, None, None

            next_y_idx = current_y_idx - 1
            next_cols  = base_cols + next_y_idx

            if next_cols.min() < 0:                              # 条件 A：触底
                break
            if self.voxel_map[current_rows, next_cols].any():   # 条件 B：碰地形
                break

            current_y_idx = next_y_idx

        return True, current_rows, base_cols + current_y_idx

    # def action_masks(self) -> np.ndarray:
    #     """
    #     极速重力版动作掩码。
    #     因为方块不可穿透，只要方块在容器顶部“出生”时没有碰撞，它就一定能顺着重力找到合法的落脚点。
    #     所以我们只需进行 O(1) 的出生点验证，速度极快！
    #     """
    #     valid_actions = np.zeros(self.action_space.n, dtype=bool)

    #     for action in range(self.action_space.n):
    #         x_target, rot_idx, _ = self._decode_action(action)
            
    #         # 直接提取预计算的缓存
    #         cache = self.piece_cache[self.current_obj_type][rot_idx]
    #         dx = cache['dx']
    #         dy = cache['dy']
    #         max_dx = cache['max_dx'] + 1   # shape weight
    #         max_dy = cache['max_dy'] + 1   # shape height
            
    #         # 【第 1 级过滤：水平边界安全检查】
    #         # 如果方块的右边缘超出了容器宽度，不可行
    #         if x_target < 0 or x_target + max_dx > self.W:
    #             continue
                
    #         # 【第 2 级过滤：出生点碰撞检查】
    #         # obj_height 在网格索引中等同于 max_dy + 1
    #         start_y_idx = self.H - max_dy
            
    #         # 如果方块自身比容器还高（虽然不可能，做个安全防范）
    #         if start_y_idx < 0:
    #             continue
                
    #         # 计算方块在天花板贴顶时的绝对坐标
    #         current_rows = dx + x_target
    #         current_cols = dy + start_y_idx
            
    #         # 见证奇迹的时刻：
    #         # 如果方块一出生，它占据的格子就已经有地形方块了，说明这一列已经彻底堆满到了天花板，动作不可行。
    #         # 反之，只要出生点是空的，重力就保证它绝对可行！
    #         if not self.voxel_map[current_rows, current_cols].any():
    #             valid_actions[action] = True

    #     return valid_actions
    
    def action_masks(self, top_k: int = 20) -> np.ndarray:
        """
        MCA (Maximum Contact Area) 动作掩码。
        枚举所有合法动作 → 纯缓存落子(无 Shapely) → 计算接触面积(不含顶部) → 取 Top-K 置 True。
 
        接触面积定义：新方块每个格子与 左/右/底 三个方向中
          - 贴容器边界(墙/地)
          - 贴已有地形方块
        的面数之和，越大表示放置越稳定。
 
        Parameters
        ----------
        top_k : int
            保留 MCA 分数最高的前 K 个动作，默认 20。
 
        Returns
        -------
        np.ndarray[bool], shape=(action_space.n,)
            合法且属于 Top-K MCA 的动作为 True，其余为 False。
        """
        W, H = self.W, self.H
        scored: list[tuple[int, int]] = []   # (mca_score, action)
 
        for action in range(self.action_space.n):
            x_target, rot_idx, _ = self._decode_action(action)
 
            # ── 第 1 关：水平边界 ──────────────────────────────────────
            cache  = self.piece_cache[self.current_obj_type][rot_idx]
            max_dx = cache['max_dx'] + 1   # 方块宽度（格数）
            if x_target < 0 or x_target + max_dx > W:
                continue
 
            # ── 第 2 & 3 关：纯缓存落子（无 Shapely，极速）────────────
            success, rows, cols = self._drop_from_cache(rot_idx, x_target)
            if not success:
                continue
 
            # ── 计算 MCA 分数（左/右/底，不含顶部）──────────────────
            # new_blocks 用于排除"自身格子互算"的干扰
            new_blocks = np.zeros((W, H), dtype=bool)
            new_blocks[rows, cols] = True
 
            score = 0
            for gx, gy in zip(rows, cols):
                for ddx, ddy in ((1, 0), (-1, 0), (0, -1)):
                    nx, ny = gx + ddx, gy + ddy
                    if nx < 0 or nx >= W or ny < 0 or ny >= H:
                        score += 1                          # 贴墙或贴地
                    elif self.voxel_map[nx, ny] and not new_blocks[nx, ny]:
                        score += 1                          # 贴已有地形
 
            # 次优先级：落点越低越优先（avg_y 越小越好）
            avg_y = int(cols.mean())
            scored.append((score, avg_y, action))
 
        # ── Top-K 筛选 ────────────────────────────────────────────────
        valid_actions = np.zeros(self.action_space.n, dtype=bool)
 
        if not scored:
            # 真死局：没有任何合法落点。
            # 全 False 会让 MaskablePPO 直接抛 AssertionError 崩溃，
            # 因此保底开放 action 0，让 step() 走到失败分支自然结局。
            valid_actions[0] = True
            return valid_actions
 
        # 主排序：MCA 分数降序；次排序：落点平均 Y 升序（越低越优先）
        scored.sort(key=lambda t: (-t[0], t[1]))
        for _, _, action in scored[:top_k]:
            valid_actions[action] = True
 
        return valid_actions

    def step(self, action):
        self.steps += 1
        old_holes = self._count_holes()
        
        x_target, _, angle = self._decode_action(int(action))
        
        # [Safety guard]: in case a non-masked algorithm calls the environment,
        # terminate immediately with a negative reward for out-of-bound actions
        if x_target >= self.W:
            return self._get_obs(), -50.0, True, False, {}

        shape = self.shapes[self.current_obj_type]
        
        success, final_pos, rows, cols = self._get_lowest_legal_pos(shape, x_target, angle)
        
        reward = 0
        terminated = False
        
        if success:
            
            # update voxel_map
            self.voxel_map[rows, cols] = True

            # base reward
            reward += 1
            # Full-line reward (lines are not cleared)
            current_full_lines = self._count_full_lines()
            new_lines = current_full_lines - self.last_full_lines_count
            self.last_full_lines_count = current_full_lines 
            if new_lines > 0:
                reward += new_lines * self.W

            # Height penalty
            avg_height = cols.mean()
            reward -= 0.05 * avg_height

            # holes penalty
            new_holes = self._count_holes()
            hole_diff = new_holes - old_holes
            if hole_diff > 0:
                reward -= hole_diff * 2
            elif hole_diff < 0:
                reward += abs(hole_diff) * 2

            # fine tuning
            if self.test == False:
                if new_holes > self.W :
                    terminated = True
                    fill_ratio = np.sum(self.voxel_map) / (self.W * self.H)
                    reward -= 50 * (1 - fill_ratio)
                    return self._get_obs(), reward, terminated, False, {}
            
            # final reward 
            if self.voxel_map.all():
                terminated = True
                reward += self.H * self.W
        else:
            # fail penalty
            terminated = True
            fill_ratio = np.sum(self.voxel_map) / (self.W * self.H)
            reward -= 50 * (1 - fill_ratio)
            return self._get_obs(), reward, terminated, False, {}

        self.seq_index += 1
        if self.seq_index >= len(self.all_sequences):
            terminated = True
            fill_ratio = np.sum(self.voxel_map) / (self.W * self.H)
            reward -= 50 * (1 - fill_ratio)
        else:
            self.current_obj_type = self.all_sequences[self.seq_index]
            # 【新增】：为后续抽到的每一个方块赋予随机初始旋转
            self.current_spawn_rot = self.np_random.integers(0, 4)
            
        return self._get_obs(), reward, terminated, False, {}

    def _get_lowest_legal_pos(self, shape, x_target: int, angle_deg: int):
        """
        极速自顶向下扫描：使用预计算的相对网格，完美映射顶点坐标到网格索引。
        """
        # 1. 获取旋转后的顶点包围盒
        oriented = np.round(transform_object(shape, angle_deg, [0, 0])).astype(int)
        min_x, max_x, min_y, max_y = get_min_max(oriented)
        
        # 物块的实际占据宽度和高度（以网格个数计）
        obj_width = max_x - min_x
        obj_height = max_y - min_y

        # 2. X和Y的边界拦截 (使用你的顶点逻辑)
        if x_target < 0 or x_target + obj_width > self.W:
            return False, None, None, None
        if obj_height > self.H:
            return False, None, None, None

        # 3. 获取归零后的"基础网格索引"和"基础顶点" (跳过循环里的多边形计算)
        base_pos = oriented.copy()
        base_pos[0, :] -= min_x
        base_pos[1, :] -= min_y
        base_rows, base_cols = get_occupied_voxels(base_pos)

        # 4. 根据你的数学推导，将顶点平移转化为网格索引的平移
        # 顶点 X 偏移是 x_target，所以网格的起始 X 索引也是 x_target
        start_x_idx = x_target
        # 顶点 Y 对齐天花板是 self.H，减去自身高度，得到起始底部的网格 Y 索引
        start_y_idx = self.H - obj_height 

        current_rows = base_rows + start_x_idx
        current_y_idx = start_y_idx

        # 5. Drop loop: 纯 Numpy 矩阵极速下落
        while True:
            # 当前高度的网格索引
            current_cols = base_cols + current_y_idx
            
            # 起点碰撞检测 (如果是死局，方块一出来就撞了)
            if self.voxel_map[current_rows, current_cols].any():
                return False, None, None, None
                
            # 探测下一格
            next_y_idx = current_y_idx - 1
            next_cols = base_cols + next_y_idx

            # 条件 A: 触底
            if next_cols.min() < 0:
                break
                
            # 条件 B: 碰到下方的地形
            if self.voxel_map[current_rows, next_cols].any():
                break

            # 安全，继续下落
            current_y_idx = next_y_idx

        # 6. 组装并返回你需要的数据格式
        final_rows = current_rows
        final_cols = base_cols + current_y_idx
        
        # 恢复出真实的物理顶点坐标返回
        final_pos = base_pos.copy()
        final_pos[0, :] += start_x_idx
        final_pos[1, :] += current_y_idx

        return True, final_pos, final_rows, final_cols

    def _get_obs(self):
        # [Core logic]: create an all-True matrix based on max_W and max_H
        occupancy_map = np.ones((self.max_W, self.max_H), dtype=bool)
        # Fill the bottom-left area with the currently active voxel_map
        occupancy_map[:self.W, :self.H] = self.voxel_map
        # Flatten the padded map so the observation dimension is always fixed
        occupancy_map_flatten = occupancy_map.flatten().astype(np.float32)

        # 使用生成时的随机旋转状态
        cache = self.piece_cache[self.current_obj_type][self.current_spawn_rot]
        rows = cache['dx']
        cols = cache['dy']
        # 维持你完美的 4x4 逻辑，因为无论怎么转，你的方块都不会超出 4x4 的网格！
        local_mask = np.zeros((4, 4), dtype=np.float32)
        valid = (rows < 4) & (cols < 4)
        local_mask[rows[valid], cols[valid]] = 1.0
        piece_obs = local_mask.flatten()

        return np.concatenate([piece_obs, occupancy_map_flatten], axis=0)

    def _count_full_lines(self):
        full_lines = 0
        for y in range(self.H):
            if self.voxel_map[:, y].all():
                full_lines += 1
        return full_lines

    def _count_holes(self): 
        """ Simple hole counting: empty cells below the highest occupied cell in each column. """ 
        holes = 0 
        for x in range(self.W): 
            col = self.voxel_map[x, :] 
            occupied_indices = np.where(col)[0] 
            if len(occupied_indices) > 0: 
                max_h = occupied_indices.max() 
                holes += np.sum(~col[:max_h]) 
        return holes
    
    def _get_bumpiness(self):
        """计算相邻列的高度差之和（平整度）"""
        heights = np.zeros(self.W)
        for x in range(self.W):
            col = self.voxel_map[x, :]
            occupied_indices = np.where(col)[0]
            if len(occupied_indices) > 0:
                heights[x] = occupied_indices.max() + 1
        
        # 计算相邻列的高度差的绝对值之和
        bumpiness = np.sum(np.abs(heights[:-1] - heights[1:]))
        return bumpiness