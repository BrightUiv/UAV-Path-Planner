"""
无人机轨迹追踪RL训练入口脚本
功能：加载配置 → 创建环境 → 创建任务 → PPO训练
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import shutil
import yaml
from genesis_drones.env.genesis_env import Genesis_env
from genesis_drones.tasks.track_task import Track_task
from rsl_rl.runners import OnPolicyRunner
import time
from datetime import datetime
import genesis as gs
import warp as wp


def main():
    """
    主训练函数
    流程：初始化Genesis → 创建日志目录 → 加载配置 → 创建环境和任务 → 启动PPO训练
    """
    # 初始化Genesis仿真引擎，设置日志级别为warning减少输出
    gs.init(logging_level="warning")

    # ========== 创建日志目录 ==========
    timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    log_dir = f"logs/track_rl/track_{timestamp}"
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # 生成TensorBoard启动脚本，方便查看训练曲线
    bash_content = f"""#!/bin/bash
    tensorboard --logdir="{log_dir}"
    """
    bash_path = "scripts/shell/launch_tb.bash"
    with open(bash_path, "w") as f:
        f.write(bash_content)

    # ========== 加载配置文件 ==========
    # 环境配置：并行数量、仿真参数、可视化设置等
    with open("config/track_rl/genesis_env.yaml", "r", encoding="utf-8") as file:
        env_config = yaml.load(file, Loader=yaml.FullLoader)

    # RL配置：观测空间、动作空间、奖励权重、PPO超参数、网络结构等
    with open("config/track_rl/rl_env.yaml", "r", encoding="utf-8") as file:
        rl_config = yaml.load(file, Loader=yaml.FullLoader)

    # 飞行控制配置：PID参数、电机参数等
    with open("config/track_rl/flight.yaml", "r", encoding="utf-8") as file:
        flight_config = yaml.load(file, Loader=yaml.FullLoader)

    # 提取任务配置和训练配置
    task_config = rl_config["task"]      # 观测/动作/奖励相关
    train_config = rl_config["train"]    # PPO算法/网络结构相关

    # ========== 创建环境和任务 ==========
    # Genesis物理仿真环境：包含无人机、场景、PID控制器
    genesis_env = Genesis_env(
        env_config = env_config, 
        flight_config = flight_config,
    )

    # RL任务封装：定义观测、奖励、终止条件
    track_task = Track_task(
        genesis_env = genesis_env, 
        env_config = env_config, 
        task_config = task_config,
        train_config = train_config,
    )

    # ========== 创建PPO训练器并开始训练 ==========
    # OnPolicyRunner：来自rsl_rl库，封装了PPO算法和ActorCritic网络
    runner = OnPolicyRunner(track_task, train_config, log_dir, device="cuda:0")
    
    # 可选：加载预训练模型继续训练
    # runner.load("logs/track_rl/track_2025-10-15_00:49:51/model_5900.pt")
    
    # 开始训练，max_iterations从配置文件读取（默认5000次）
    runner.learn(num_learning_iterations=train_config["max_iterations"], init_at_random_ep_len=True)


if __name__ == "__main__":
    # 启用Warp反向传播日志（用于调试）
    wp.config.enable_backward_log = True
    main()


    