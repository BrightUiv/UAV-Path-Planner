import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import torch
import yaml
import genesis as gs
from genesis_drones.env.genesis_env import Genesis_env
from genesis_drones.tasks.track_task import Track_task
from rsl_rl.runners import OnPolicyRunner

def main():
    gs.init(logging_level="warning")
    max_sim_step = 10000


    with open("config/track_rl/genesis_env.yaml", "r", encoding="utf-8") as file:
        env_config = yaml.load(file, Loader=yaml.FullLoader)

    with open("config/track_rl/rl_env.yaml", "r", encoding="utf-8") as file:
        rl_config = yaml.load(file, Loader=yaml.FullLoader)

    with open("config/track_rl/flight.yaml", "r", encoding="utf-8") as file:
        flight_config = yaml.load(file, Loader=yaml.FullLoader)

    task_config = rl_config["task"]
    train_config = rl_config["train"]


    genesis_env = Genesis_env(
        env_config = env_config, 
        flight_config = flight_config,
        num_envs=1,
    )

    track_task = Track_task(
        genesis_env = genesis_env, 
        env_config = env_config, 
        task_config = task_config,
        train_config = train_config,
        num_envs=1,
    )

    runner = OnPolicyRunner(track_task, train_config, "", device="cuda:0")
    
    # ========== 加载训练好的模型 ==========
    # 修改为你最新训练的模型路径
    model_path = "logs/track_rl/track_2025-12-12_22-13-19/model_4999.pt"
    runner.load(model_path)
    print(f"已加载模型: {model_path}")
    
    policy = runner.get_inference_policy(device="cuda:0")
    obs = track_task.reset()    # tensordict

    with torch.no_grad():
        for step in range(max_sim_step):
            actions = policy(obs)
            obs, rews, dones, infos = track_task.step(actions)
            
            # 打印飞行状态（每100步打印一次）
            if step % 100 == 0:
                pos = genesis_env.drone.odom.world_pos[0].cpu().numpy()
                print(f"Step {step}: 位置 x={pos[0]:.2f}, y={pos[1]:.2f}, z={pos[2]:.2f}")

if __name__ == "__main__" :
    main()


    