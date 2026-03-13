# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Licensed under the BSD-3-Clause License.

import argparse
import random
import torch

from isaaclab.app import AppLauncher

# 1. 创建参数解析器并启动 AppLauncher
parser = argparse.ArgumentParser(description="在稠密障碍物场景中模拟悬停无人机。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""必须在 AppLauncher 启动后导入其他库"""
import isaacsim.core.utils.prims as prim_utils
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets import CRAZYFLIE_CFG
from isaaclab.sensors import RayCaster, RayCasterCfg, patterns
def design_scene():
    """设计场景：生成地面、灯光和随机柱阵。"""

    # ---------------- 地面 ----------------
    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func("/World/defaultGroundPlane", cfg_ground)

    # ---------------- 灯光 ----------------
    cfg_light_distant = sim_utils.DistantLightCfg(
        intensity=3000.0,
        color=(0.75, 0.75, 1.0),
    )
    cfg_light_distant.func(
        "/World/lightDistant",
        cfg_light_distant,
        translation=(0.0, 0.0, 20.0),
    )

    # ---------------- 障碍物组织节点 ----------------
    prim_utils.create_prim("/World/Obstacles", "Xform")

    # ---------------- 场景参数 ----------------
    AREA_X = 40.0
    AREA_Y = 10.0
    NUM_OBSTACLES = random.randint(100, 130)
    MIN_RADIUS = 0.3
    MAX_RADIUS = 1

    # ---------------- 生成障碍物（拒绝采样以避免重叠） ----------------
    placed = []  # 列表项: (x, y, radius)
    max_attempts_per_obstacle = 50
    min_clearance = 0.01  # 额外间隙，避免紧贴

    for i in range(NUM_OBSTACLES):
        placed_ok = False
        attempts = 0
        while not placed_ok and attempts < max_attempts_per_obstacle:
            attempts += 1
            radius = random.uniform(MIN_RADIUS, MAX_RADIUS)
            height = random.uniform(1.0, 4.0)  # 增加高度，更具挑战性

            x = random.uniform(-AREA_X / 2.0, AREA_X / 2.0)
            y = random.uniform(-AREA_Y / 2.0, AREA_Y / 2.0)

            # 避开无人机起飞位置 (中心 2x2 米区域)
            if abs(x) < 1.0 and abs(y) < 1.0:
                continue

            # 检查与已放置障碍物是否重叠（二维平面检查）
            collision = False
            for (px, py, pr) in placed:
                dx = x - px
                dy = y - py
                dist2 = dx * dx + dy * dy
                min_dist = (radius + pr + min_clearance)
                if dist2 < (min_dist * min_dist):
                    collision = True
                    break
            if collision:
                continue

            # 通过检查：放置该障碍物
            z = height / 2.0
            cfg_cylinder = sim_utils.CylinderCfg(
                radius=radius,
                height=height,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
            )

            cfg_cylinder.func(
                f"/World/Obstacles/Obstacle_{i}",
                cfg_cylinder,
                translation=(x, y, z),
            )
            placed.append((x, y, radius))
            placed_ok = True

        if not placed_ok:
            # 如果在限定次数内无法放置，跳过该编号并继续
            print(f"[WARN] 无法为 Obstacle_{i} 找到不重叠的位置，已跳过（尝试 {attempts} 次）")

    print(f"[INFO] 已在场景中布置了障碍物。")

def main():
    """主函数"""
    # 初始化仿真上下文 (步长 0.005s 以保证无人机物理稳定)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    
    # 设计场景 (生成障碍物)
    design_scene()

    # ---------------- 无人机配置与生成 ----------------
    # 配置无人机位置（设置在 Z=1.5 米高处）
    robot_cfg = CRAZYFLIE_CFG.replace(prim_path="/World/Crazyflie")
    robot_cfg.spawn.func("/World/Crazyflie", robot_cfg.spawn, translation=(0.0, 0.0, 1.5))
    
    # 创建无人机句柄
    robot = Articulation(robot_cfg)
    # ---------------- 激光雷达 (RayCaster) 配置 ----------------
    # 按照 80 (水平) x 40 (垂直) = 3200 采样点配置，使用高飞论文的推荐参数
# ---------------- 修正后的激光雷达配置 ----------------
    lidar_cfg = RayCasterCfg(
        prim_path="/World/Crazyflie",
        update_period=0.02,
        # 新增必填项 1: 指定射线检测的目标范围（正则表达式）
        # RayCaster currently supports one mesh prim path; use Obstacles group
        mesh_prim_paths=["/World/Obstacles"], 
        # 新增必填项 2: 是否只跟随偏航角（False 表示随无人机晃动而晃动）
        attach_yaw_only=False,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        pattern_cfg=patterns.LidarPatternCfg(
            channels=40,
            vertical_fov_range=(-30.0, 30.0),
            horizontal_fov_range=(0.0, 360.0),
            horizontal_res=4.5,
        ),
        debug_vis=True,
        max_distance=10.0,
    )
    # 设置摄像机视角跟随无人机
    sim.set_camera_view(eye=[3.0, 3.0, 3.0], target=[0.0, 0.0, 1.0])

    # 播放仿真
    sim.reset()

    # 在重置并确保机器人已生成后再实例化 RayCaster，避免在 timeline PLAY 回调中找不到 prim
    lidar = RayCaster(cfg=lidar_cfg)
    # 尝试初始化（带重试），确保内部属性如 `_view`、`drift` 等被设置
    import time
    initialized = False
    for _ in range(5):
        try:
            lidar._initialize_callback(None)
        except Exception:
            pass
        # 验证必需字段是否存在
        if hasattr(lidar, "_view") and hasattr(lidar, "drift"):
            initialized = True
            break
        time.sleep(0.2)

    if not initialized:
        print("[WARN] RayCaster 未能在启动期间完成初始化，后续 update() 将重试初始化。")
    else:
        # 如果需要调试可视化，在初始化完成后再开启，避免回调访问未初始化的数据
        if not args_cli.headless:
            lidar.set_debug_vis(True)

    # ---------------- 计算悬浮参数 ----------------
    # 查找四个螺旋桨实体的 ID (基于名称正则匹配)
    prop_body_ids = robot.find_bodies("m.*_prop")[0]
    # 获取机器人总质量
    robot_mass = robot.root_physx_view.get_masses().sum()
    # 获取重力大小
    gravity = torch.tensor(sim.cfg.gravity, device=sim.device).norm()

    print("[INFO]: 场景和无人机设置完成，开始运行...")

    # 物理仿真循环
    sim_dt = sim.get_physics_dt()
    count = 0
    
    while simulation_app.is_running():
        # 每 2000 步自动重置 (约 10 秒)
        if count % 2000 == 0:
            count = 0
            # 重置无人机状态到初始位置和姿态
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
            robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
            robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:])
            robot.reset()
            print(">>>>>>>> 环境重置")

        # ---------------- 悬浮控制逻辑 ----------------
        # 准备作用力张量: [环境数量, 4个螺旋桨, 3维向量(XYZ)]
        forces = torch.zeros(robot.num_instances, 4, 3, device=sim.device)
        torques = torch.zeros_like(forces)
        
        # 为每个螺旋桨分配推力 = 总重力的 1/4 (沿机身 Z 轴向上)
        forces[..., 2] = robot_mass * gravity / 4.0
        
        # 将推力应用到螺旋桨 body 上
        robot.set_external_force_and_torque(forces, torques, body_ids=prop_body_ids)
        
        # 将数据写入仿真器
        robot.write_data_to_sim()
        
        # 执行物理步进
        sim.step()
        # 确保 lidar 已初始化后再调用 update（初始化可能在 timeline 回调中失败）
        if not hasattr(lidar, "drift") or not lidar.is_initialized:
            try:
                lidar._initialize_callback(None)
            except Exception:
                pass
        if hasattr(lidar, "drift"):
            lidar.update(sim_dt)
            distances = lidar.data.distances
            # 打印数据预览 (例如打印前 5 个点的距离)
            if count % 100 == 0:
                print(f"Lidar Data Shape: {distances.shape}, Sample: {distances[0, :5]}")
        # 更新内部缓冲区
        robot.update(sim_dt)
        count += 1

if __name__ == "__main__":
    main()
    simulation_app.close()# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Licensed under the BSD-3-Clause License.

import argparse
import random
import torch

from isaaclab.app import AppLauncher

# 1. 创建参数解析器并启动 AppLauncher
parser = argparse.ArgumentParser(description="在稠密障碍物场景中模拟悬停无人机。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""必须在 AppLauncher 启动后导入其他库"""
import isaacsim.core.utils.prims as prim_utils
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets import CRAZYFLIE_CFG

def design_scene():
    """设计场景：生成地面、灯光和随机柱阵。"""

    # ---------------- 地面 ----------------
    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func("/World/defaultGroundPlane", cfg_ground)

    # ---------------- 灯光 ----------------
    cfg_light_distant = sim_utils.DistantLightCfg(
        intensity=3000.0,
        color=(0.75, 0.75, 1.0),
    )
    cfg_light_distant.func(
        "/World/lightDistant",
        cfg_light_distant,
        translation=(0.0, 0.0, 20.0),
    )

    # ---------------- 障碍物组织节点 ----------------
    prim_utils.create_prim("/World/Obstacles", "Xform")

    # ---------------- 场景参数 ----------------
    AREA_X = 40.0
    AREA_Y = 10.0
    NUM_OBSTACLES = random.randint(100, 130)
    MIN_RADIUS = 0.5
    MAX_RADIUS = 1.2

    # ---------------- 生成障碍物 ----------------
    for i in range(NUM_OBSTACLES):
        radius = random.uniform(MIN_RADIUS, MAX_RADIUS)
        height = random.uniform(1.0, 4.0) # 增加高度，更具挑战性

        x = random.uniform(-AREA_X / 2.0, AREA_X / 2.0)
        y = random.uniform(-AREA_Y / 2.0, AREA_Y / 2.0)
        
        # 避开无人机起飞位置 (中心 2x2 米区域)
        if abs(x) < 1.0 and abs(y) < 1.0:
            continue

        z = height / 2.0

        cfg_cylinder = sim_utils.CylinderCfg(
            radius=radius,
            height=height,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
        )

        cfg_cylinder.func(
            f"/World/Obstacles/Obstacle_{i}",
            cfg_cylinder,
            translation=(x, y, z),
        )

    print(f"[INFO] 已在场景中布置了障碍物。")

def main():
    """主函数"""
    # 初始化仿真上下文 (步长 0.005s 以保证无人机物理稳定)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    
    # 设计场景 (生成障碍物)
    design_scene()

    # ---------------- 无人机配置与生成 ----------------
    # 配置无人机位置（设置在 Z=1.5 米高处）
    robot_cfg = CRAZYFLIE_CFG.replace(prim_path="/World/Crazyflie")
    robot_cfg.spawn.func("/World/Crazyflie", robot_cfg.spawn, translation=(0.0, 0.0, 1.5))
    
    # 创建无人机句柄
    robot = Articulation(robot_cfg)

    # 设置摄像机视角跟随无人机
    sim.set_camera_view(eye=[3.0, 3.0, 3.0], target=[0.0, 0.0, 1.0])

    # 播放仿真
    sim.reset()

    # ---------------- 计算悬浮参数 ----------------
    # 查找四个螺旋桨实体的 ID (基于名称正则匹配)
    prop_body_ids = robot.find_bodies("m.*_prop")[0]
    # 获取机器人总质量
    robot_mass = robot.root_physx_view.get_masses().sum()
    # 获取重力大小
    gravity = torch.tensor(sim.cfg.gravity, device=sim.device).norm()

    print("[INFO]: 场景和无人机设置完成，开始运行...")

    # 物理仿真循环
    sim_dt = sim.get_physics_dt()
    count = 0
    
    while simulation_app.is_running():
        # 每 2000 步自动重置 (约 10 秒)
        if count % 2000 == 0:
            count = 0
            # 重置无人机状态到初始位置和姿态
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
            robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
            robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:])
            robot.reset()
            print(">>>>>>>> 环境重置")

        # ---------------- 悬浮控制逻辑 ----------------
        # 准备作用力张量: [环境数量, 4个螺旋桨, 3维向量(XYZ)]
        forces = torch.zeros(robot.num_instances, 4, 3, device=sim.device)
        torques = torch.zeros_like(forces)
        
        # 为每个螺旋桨分配推力 = 总重力的 1/4 (沿机身 Z 轴向上)
        forces[..., 2] = robot_mass * gravity / 4.0
        
        # 将推力应用到螺旋桨 body 上
        robot.set_external_force_and_torque(forces, torques, body_ids=prop_body_ids)
        
        # 将数据写入仿真器
        robot.write_data_to_sim()
        
        # 执行物理步进
        sim.step()
        
        # 更新内部缓冲区
        robot.update(sim_dt)
        count += 1

if __name__ == "__main__":
    main()
    simulation_app.close()