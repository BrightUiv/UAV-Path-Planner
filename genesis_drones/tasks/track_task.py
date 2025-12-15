import genesis as gs
import torch
from rsl_rl.env.vec_env import VecEnv
from tensordict import TensorDict
import statistics
from collections import deque


def gs_rand_float(lower, upper, shape, device):
    """生成指定范围内的均匀分布随机浮点数"""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class Track_task(VecEnv):
    """无人机目标追踪任务环境类"""
    
    def __init__(self, genesis_env, env_config, train_config, task_config, num_envs=None):
        """
        初始化无人机追踪任务环境
        
        Args:
            genesis_env: Genesis仿真环境实例
            env_config: 环境配置参数
            train_config: 训练配置参数
            task_config: 任务配置参数
            num_envs: 并行环境数量
        """
        # 初始化配置
        self.genesis_env = genesis_env
        self.env_config = env_config
        self.task_config = task_config
        self.train_config = train_config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 维度设置
        if num_envs is None:  # 无人机的并行数量
            self.num_envs = self.env_config.get("num_envs", 1)
        else:
            self.num_envs = num_envs
        self.num_actions = task_config["num_actions"]  # 动作空间维度
        self.num_commands = task_config["num_commands"]  # 目标指令维度
        self.num_obs = task_config["num_obs"]  # 观测空间维度

        # 任务参数
        self.max_horizon_vel = self.task_config.get("max_horizon_vel", 2.0)  # 最大水平速度
        self.max_vertical_vel = self.task_config.get("max_vertical_vel", 1.0)  # 最大垂直速度
        self.max_episode_length = self.task_config.get("max_episode_length", 1500)  # 最大回合步数
        self.reward_scales = task_config.get("reward_scales", {})  # 奖励缩放系数
        self.obs_scales = task_config.get("obs_scales", {})  # 观测缩放系数
        self.command_cfg = self.task_config.get("command_cfg", {})  # 目标指令生成配置
        self.step_dt = self.env_config.get("dt", 0.01)  # 仿真时间步长
        self.gamma = self.train_config["algorithm"]["gamma"]  # 折扣因子

        # 数据缓冲区
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.reward_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.command_buf = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.crash_condition_buf = torch.ones((self.num_envs,), device=self.device, dtype=bool)  # 坠机标志
        self.cur_pos_error = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)  # 当前位置误差
        self.last_pos_error = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)  # 上一帧位置误差
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)

        # 奖励记录
        self.reward_functions = dict()
        self.episode_reward_sums = dict()
        self._register_reward_fun()
        self.reward_buffer_for_log = {name: deque(maxlen=10) for name in self.reward_functions.keys()}
        self.extras = dict()

        # 计数器
        self.cur_iter = 1
        self.step_cnt = 0
        self.num_steps_per_env = self.task_config.get("num_steps_per_env", 100)

        self.pi = torch.tensor(torch.pi, dtype=gs.tc_float, device=self.device)

    def compute_reward(self):
        """计算所有奖励项并累加到奖励缓冲区"""
        for name, reward_func in self.reward_functions.items():
            reward = reward_func() * self._scale(name)
            self.reward_buf += torch.nan_to_num(reward, nan=-100, posinf=1.0, neginf=-1.0)
            self.episode_reward_sums[name] += reward

    def _scale(self, name):
        """
        获取奖励缩放系数，在第150轮时增大角速度奖励权重
        
        Args:
            name: 奖励项名称
        Returns:
            缩放后的奖励系数
        """
        if self.cur_iter == 150 and name == "agular": 
            self.reward_scales[name] *= 5.0
        base = self.reward_scales[name]     
        return base * self.step_dt

    def _reward_target(self):
        """
        计算目标追踪奖励
        - 惩罚位置误差的平方
        - 奖励误差减小的趋势
        - 到达目标时给予额外奖励
        """
        target_reward = -torch.sum(torch.square(self.cur_pos_error), dim=1) * 0.1
        target_reward += torch.sum(torch.abs(self.last_pos_error) - torch.abs(self.cur_pos_error), dim=1)
        target_reward[self._at_target()] += 20
        return target_reward

    def _reward_smooth(self):
        """计算动作平滑度奖励，惩罚动作的剧烈变化"""
        smooth_reward_rpy = torch.norm(self.actions[:, :3] - self.last_actions[:, :3], dim=1)
        smooth_reward_thrust = torch.abs(self.actions[:, 3] - self.last_actions[:, 3]) * 5.0
        smooth_reward = smooth_reward_rpy + smooth_reward_thrust
        return smooth_reward
    
    def _reward_vel(self):
        """计算速度惩罚，限制水平和垂直方向的最大速度"""
        horizon_vel = torch.norm(self.genesis_env.drone.odom.world_linear_vel[:, :2], dim=1)
        vertical_vel = torch.abs(self.genesis_env.drone.odom.world_linear_vel[:, 2])
        hor_reward = -torch.relu(horizon_vel - self.max_horizon_vel)
        ver_reward = -torch.relu(vertical_vel - self.max_vertical_vel)
        vel_reward = hor_reward + ver_reward
        return vel_reward

    def _reward_angular(self):
        """计算角加速度惩罚，鼓励平稳飞行"""
        angular_reward = torch.sum(torch.abs(self.genesis_env.drone.odom.body_ang_acc), dim=1)
        return angular_reward

    def _reward_yaw(self):
        """计算偏航角惩罚，鼓励保持航向稳定"""
        yaw = self.genesis_env.drone.odom.body_euler[:, 2]
        yaw_reward = torch.exp(self.task_config["yaw_lambda"] * torch.abs(yaw)) - 1
        return yaw_reward

    def _reward_crash(self):
        """计算坠机惩罚"""
        crash_reward = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_reward[self.crash_condition_buf] = 1
        return crash_reward
    
    def _reward_alive(self):
        """存活奖励：每一步存活都给予正奖励，鼓励无人机保持飞行"""
        alive_reward = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_float)
        alive_reward[self.crash_condition_buf] = 0  # 坠机时无奖励
        return alive_reward
    
    def _reward_height(self):
        """高度保持奖励：鼓励无人机保持在目标高度附近"""
        target_height = 1.0  # 目标高度
        current_height = self.genesis_env.drone.odom.world_pos[:, 2]
        height_error = torch.abs(current_height - target_height)
        height_reward = torch.exp(-2.0 * height_error)  # 指数衰减奖励
        return height_reward
    
    def _reward_lazy(self):
        """计算懒惰惩罚，惩罚无人机长时间停留在低空"""
        lazy_reward = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        condition = self.genesis_env.drone.odom.world_pos[:, 2] < 0.1
        lazy_reward[condition] = self.episode_length_buf[condition] / self.max_episode_length
        return -lazy_reward

    def _reward_obstacle(self):
        """
        计算避障奖励
        - 距离障碍物越近，惩罚越大
        - 碰撞障碍物时给予大惩罚
        """
        drone_pos = self.genesis_env.drone.odom.world_pos  # [num_envs, 3]
        min_dist = self._get_min_obstacle_distance(drone_pos)
        
        # 安全距离阈值
        safe_distance = self.task_config.get("obstacle_safe_distance", 0.5)
        collision_distance = self.task_config.get("obstacle_collision_distance", 0.2)
        
        # 计算避障奖励
        obstacle_reward = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        
        # 接近障碍物时的渐进惩罚
        close_mask = min_dist < safe_distance
        obstacle_reward[close_mask] = -(safe_distance - min_dist[close_mask]) / safe_distance
        
        # 碰撞惩罚
        collision_mask = min_dist < collision_distance
        obstacle_reward[collision_mask] = -1.0
        
        return obstacle_reward

    def _get_min_obstacle_distance(self, drone_pos):
        """
        计算无人机到最近障碍物的距离
        
        Args:
            drone_pos: 无人机位置 [num_envs, 3]
        Returns:
            min_dist: 到最近障碍物的距离 [num_envs]
        """
        # 获取障碍物位置列表
        obstacle_positions = self.task_config.get("obstacle_positions", [])
        obstacle_radius = self.task_config.get("obstacle_radius", 0.15)
        
        if len(obstacle_positions) == 0:
            # 如果没有配置障碍物，返回大距离
            return torch.ones((self.num_envs,), device=self.device) * 100.0
        
        # 转换为tensor [num_obstacles, 3]
        obs_pos = torch.tensor(obstacle_positions, device=self.device, dtype=gs.tc_float)
        
        # 计算无人机到每个障碍物的水平距离 (只考虑XY平面)
        # drone_pos: [num_envs, 3], obs_pos: [num_obstacles, 3]
        drone_xy = drone_pos[:, :2].unsqueeze(1)  # [num_envs, 1, 2]
        obs_xy = obs_pos[:, :2].unsqueeze(0)       # [1, num_obstacles, 2]
        
        # 计算距离并减去障碍物半径
        distances = torch.norm(drone_xy - obs_xy, dim=2) - obstacle_radius  # [num_envs, num_obstacles]
        
        # 取最小距离
        min_dist, _ = torch.min(distances, dim=1)  # [num_envs]
        
        return min_dist
        
    def _resample_commands(self, envs_idx):
        """
        设置目标位置指令 - 固定终点模式
        
        Args:
            envs_idx: 需要设置目标的环境索引
        """
        # 固定终点: (0, -10, 0.5)
        goal_pos = self.task_config.get("goal_position", [0.0, -10.0, 0.5])
        self.command_buf[envs_idx, 0] = goal_pos[0]  # X = 0
        self.command_buf[envs_idx, 1] = goal_pos[1]  # Y = -10
        self.command_buf[envs_idx, 2] = goal_pos[2]  # Z = 0.5

    def _register_reward_fun(self):
        """注册所有奖励函数并初始化奖励累计器"""
        for name in self.reward_scales.keys():
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_reward_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

    def _at_target(self):
        """
        检测哪些无人机已到达目标位置
        
        Returns:
            到达目标的环境索引
        """
        at_target = ((torch.norm(self.cur_pos_error, dim=1) < self.task_config["target_thr"]).nonzero(as_tuple=False).flatten())
        return at_target

    def step(self, action):
        """
        执行一步仿真
        
        Args:
            action: 动作张量 [num_envs, num_actions]
        Returns:
            observations: 观测值
            reward_buf: 奖励
            reset_buf: 重置标志
            extras: 额外信息
        """
        self.reward_buf[:] = 0.0
        self.step_cnt += 1
        if self.step_cnt == self.num_steps_per_env + 1:
            self.step_cnt = 0
            self.cur_iter = self.cur_iter + 1

        # 裁剪动作到有效范围
        self.actions = torch.clip(action, -self.task_config["clip_actions"], self.task_config["clip_actions"])
        exec_actions = self.actions
        
        # 更新目标位置并执行仿真步
        if self.genesis_env.target is not None:
            self.genesis_env.target.set_pos(self.command_buf, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        self.genesis_env.step(exec_actions)
        self.episode_length_buf += 1

        # 计算位置误差
        self.last_pos_error[:] = self.command_buf - self.genesis_env.drone.odom.last_world_pos
        self.cur_pos_error[:] = self.command_buf - self.genesis_env.drone.odom.world_pos
        
        # 检测终止条件：姿态过大、位置偏离过远、接近地面
        self.crash_condition_buf = (
            (torch.abs(self.genesis_env.drone.odom.body_euler[:, 1]) > self.task_config["termination_if_pitch_greater_than"])
            | (torch.abs(self.genesis_env.drone.odom.body_euler[:, 0]) > self.task_config["termination_if_roll_greater_than"])
            | (torch.abs(self.cur_pos_error[:, 0]) > self.task_config["termination_if_x_greater_than"])
            | (torch.abs(self.cur_pos_error[:, 1]) > self.task_config["termination_if_y_greater_than"])
            | (torch.abs(self.cur_pos_error[:, 2]) > self.task_config["termination_if_z_greater_than"])
            | (self.genesis_env.drone.odom.world_pos[:, 2] < self.task_config["termination_if_close_to_ground"])
        )
        
        # 判断是否需要重置：超时、坠机或数据异常
        self.reset_buf = (
            (self.episode_length_buf > self.max_episode_length) 
            | self.crash_condition_buf 
            | self.genesis_env.drone.odom.has_nan
        )
        
        # 计算奖励、重置环境、更新观测
        self.compute_reward()
        self.reset(self.reset_buf.nonzero(as_tuple=False).flatten())
        self._resample_commands(self._at_target())
        self._update_obs()
        self.last_actions[:] = self.actions[:]  

        return self.get_observations(), self.reward_buf, self.reset_buf, self.extras

    def reset(self, env_idx=None):
        """
        重置指定环境
        
        Args:
            env_idx: 需要重置的环境索引，None表示重置所有环境
        Returns:
            重置后的观测值
        """
        if env_idx is None:
            reset_range = torch.arange(self.num_envs, device=self.device)
        else:
            reset_range = env_idx

        self.genesis_env.reset(reset_range)
        self.last_actions[reset_range] = 0.0
        self.episode_length_buf[reset_range] = 0
        self.reset_buf[reset_range] = True
        self._update_extras(reset_range)
        self._resample_commands(reset_range)
        return self.get_observations()

    def get_observations(self):
        """
        获取当前观测值
        
        Returns:
            TensorDict格式的观测数据
        """
        group_obs = TensorDict({
            "state": self.obs_buf}, batch_size=self.num_envs
        )
        return group_obs

    def _update_obs(self):
        """更新观测缓冲区，拼接所有观测信息"""
        self.obs_buf = torch.cat(
            [
                self.genesis_env.drone.odom.world_pos,      # 世界坐标位置
                self.command_buf,                            # 目标位置
                self.cur_pos_error,                          # 位置误差
                self.genesis_env.drone.odom.body_quat,       # 机体四元数
                self.genesis_env.drone.odom.world_linear_vel, # 世界坐标线速度
                self.genesis_env.drone.odom.body_ang_vel,    # 机体角速度
                self.last_actions,                           # 上一帧动作
            ],
            axis=-1,
        )

    def get_privileged_observations(self):
        """获取特权观测（用于教师-学生训练），当前未实现"""
        return None
    
    def _update_extras(self, env_idx=None):
        """
        更新额外日志信息，记录各奖励项的平均值
        
        Args:
            env_idx: 需要更新的环境索引
        """
        if env_idx is None:
            reset_range = torch.arange(self.num_envs, device=self.device)
        else:
            reset_range = env_idx
        self.extras["episode"] = {}

        for key in self.episode_reward_sums.keys():
            rewards = self.episode_reward_sums[key][reset_range].cpu().numpy().tolist()
            self.reward_buffer_for_log[key].extend(rewards)

            if len(self.reward_buffer_for_log[key]) > 0:
                mean_reward = statistics.mean(self.reward_buffer_for_log[key])
            else:
                mean_reward = 0.0

            self.extras["episode"]["reward_" + key] = mean_reward
            self.episode_reward_sums[key][reset_range] = 0.0
