# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 文件级注释：
# 本文件实现了 UnicycleAccelCurvatureActionSpace，即「独轮车（Unicycle）运动学模型」
# 下以「加速度（acceleration）」和「曲率（curvature）」作为控制输入的动作空间。
# 独轮车模型状态量为 (x, y, theta, v)，控制量为 (a, kappa)：
#   - a（加速度）：控制速度的变化率 dv/dt。
#   - kappa（曲率）：控制朝向角的变化率 dtheta/ds（s 为弧长）。
# 该类继承自 ActionSpace，实现了轨迹 <-> 动作 的双向转换：
#   - traj_to_action：从参考轨迹反解出 (a, kappa) 序列（基于最小二乘 + Tikhonov 正则化平滑）。
#   - action_to_traj：由 (a, kappa) 序列正向积分得到轨迹 (x, y, theta)。
# 转换过程中使用了多种平滑正则项（对 theta、v、a、kappa 的不同阶差分），以获得稳定的动作序列。

# 导入 PyTorch 核心库
import torch
# 导入动作空间抽象基类
from alpamayo_r1.action_space.action_space import ActionSpace
# 导入工具函数：
#   - dxy_theta_to_v: 根据位置增量与朝向反解速度（含初始速度 v0）
#   - dxy_theta_to_v_without_v0: 同上但不使用初始速度 v0（从历史估计 v0）
#   - solve_xs_eq_y: 求解 x*s = y 的最小二乘问题（带平滑正则）
#   - theta_smooth: 对朝向角序列进行平滑
#   - unwrap_angle: 角度解卷绕（确保相邻角度差在 (-pi, pi]）
from alpamayo_r1.action_space.utils import (
    dxy_theta_to_v,
    dxy_theta_to_v_without_v0,
    solve_xs_eq_y,
    theta_smooth,
    unwrap_angle,
)
# 导入旋转相关工具：
#   - rot_2d_to_3d: 将 2D 旋转角（绕 z 轴）扩展为 3D 旋转矩阵
#   - rotation_matrix_torch: 由偏航角构造 2D 旋转矩阵
#   - so3_to_yaw_torch: 从 SO(3) 旋转矩阵提取偏航角（yaw）
from alpamayo_r1.geometry.rotation import (
    rot_2d_to_3d,
    rotation_matrix_torch,
    so3_to_yaw_torch,
)
# 导入日志工具，支持分布式训练下的 rank 感知日志
from alpamayo_r1.common import logging

# 创建当前模块的 rank 感知 logger，rank_zero_only=False 表示所有进程都输出日志
logger = logging.RankedLogger(__name__, rank_zero_only=False)
# 设置日志级别为 INFO
logger.setLevel("INFO")


class UnicycleAccelCurvatureActionSpace(ActionSpace):
    """Unicycle Kinematic Model with acceleration and curvature as control inputs."""

    # 中文类级注释：
    # 独轮车运动学模型动作空间，控制输入为 (加速度 a, 曲率 kappa)。
    # 状态量：x（x 坐标）、y（y 坐标）、theta（朝向角）、v（速度）。
    # 控制量：a（加速度，dv/dt）、kappa（曲率，dtheta/ds）。
    # 动作形状为 (n_waypoints, 2)，即每个未来时刻对应一对 (a, kappa)。
    # 该类提供了：
    #   - 构造函数：配置归一化统计量、物理边界、时间步长、平滑正则参数等。
    #   - get_action_space_dims：返回动作空间维度 (n_waypoints, 2)。
    #   - is_within_bounds：检查归一化动作反归一化后是否在物理边界内。
    #   - _v_to_a: 由速度序列反解加速度序列（带平滑）。
    #   - _theta_v_a_to_kappa: 由朝向、速度、加速度反解曲率序列（带平滑）。
    #   - estimate_t0_states: 从历史轨迹估计 t0 时刻的初始状态（如 v0）。
    #   - traj_to_action: 轨迹 -> 动作 的反向求解。
    #   - action_to_traj: 动作 -> 轨迹 的正向积分。

    def __init__(
        self,
        accel_mean: float = 0.0,
        accel_std: float = 1.0,
        curvature_mean: float = 0.0,
        curvature_std: float = 1.0,
        accel_bounds: tuple[float, float] = (-9.8, 9.8),  # min and max bounds for accel
        curvature_bounds: tuple[float, float] = (-0.2, 0.2),  # min and max bounds for curvature
        dt: float = 0.1,
        n_waypoints: int = 64,
        theta_lambda: float = 1e-6,
        theta_ridge: float = 1e-8,
        v_lambda: float = 1e-6,
        v_ridge: float = 1e-4,
        a_lambda: float = 1e-4,
        a_ridge: float = 1e-4,
        kappa_lambda: float = 1e-4,
        kappa_ridge: float = 1e-4,
    ):
        """Initialize the UnicycleAccelCurvatureActionSpace.

        Args:
            accel_mean: Mean for normalizing acceleration.
            accel_std: Std for normalizing acceleration.
            curvature_mean: Mean for normalizing curvature.
            curvature_std: Std for normalizing curvature.
            accel_bounds: Acceleration bounds (min, max).
                This value is used to check if the acceleration is within bounds.
            curvature_bounds: Curvature bounds (min, max).
                This value is used to check if the curvature is within bounds.
            dt: Time step interval.
            n_waypoints: Number of waypoints in the trajectory.
            theta_lambda: Lambda parameter for theta smoothing.
            theta_ridge: Ridge parameter for theta smoothing.
            v_lambda: Lambda parameter for velocity smoothing.
            v_ridge: Ridge parameter for velocity smoothing.
            a_lambda: Lambda parameter for acceleration smoothing.
            a_ridge: Ridge parameter for acceleration smoothing.
            kappa_lambda: Lambda parameter for curvature smoothing.
            kappa_ridge: Ridge parameter for curvature smoothing.
        """
        # 中文方法注释：
        # 构造函数。
        # 参数说明：
        #   accel_mean (float): 加速度归一化用的均值。
        #   accel_std (float): 加速度归一化用的标准差。
        #   curvature_mean (float): 曲率归一化用的均值。
        #   curvature_std (float): 曲率归一化用的标准差。
        #   accel_bounds (tuple[float, float]): 加速度的物理上下限 (min, max)，用于边界检查。
        #   curvature_bounds (tuple[float, float]): 曲率的物理上下限 (min, max)，用于边界检查。
        #   dt (float): 离散时间步长（秒），轨迹相邻点的时间间隔。
        #   n_waypoints (int): 未来轨迹的路点数（动作序列长度）。
        #   theta_lambda (float): theta 平滑项的权重 lambda。
        #   theta_ridge (float): theta 平滑项的 ridge（岭回归）正则系数。
        #   v_lambda (float): 速度平滑项的权重 lambda。
        #   v_ridge (float): 速度平滑项的 ridge 正则系数。
        #   a_lambda (float): 加速度平滑项的权重 lambda。
        #   a_ridge (float): 加速度平滑项的 ridge 正则系数。
        #   kappa_lambda (float): 曲率平滑项的权重 lambda。
        #   kappa_ridge (float): 曲率平滑项的 ridge 正则系数。
        # 返回值：无（None）。

        # 调用父类 nn.Module 的初始化
        super().__init__()
        # 将加速度归一化均值注册为 buffer（随模型移动设备、随 state_dict 保存）
        self.register_buffer("accel_mean", torch.tensor(accel_mean))
        # 将加速度归一化标准差注册为 buffer
        self.register_buffer("accel_std", torch.tensor(accel_std))
        # 将曲率归一化均值注册为 buffer
        self.register_buffer("curvature_mean", torch.tensor(curvature_mean))
        # 将曲率归一化标准差注册为 buffer
        self.register_buffer("curvature_std", torch.tensor(curvature_std))
        # 保存加速度物理边界 (min, max)，不作为 buffer（仅用于判断）
        self.accel_bounds = accel_bounds
        # 保存曲率物理边界 (min, max)，不作为 buffer
        self.curvature_bounds = curvature_bounds
        # 保存离散时间步长
        self.dt = dt
        # 保存未来轨迹路点数（动作序列长度）
        self.n_waypoints = n_waypoints
        # 以下保存各物理量的平滑正则参数（lambda 为平滑权重，ridge 为岭回归系数）
        self.theta_lambda = theta_lambda      # theta 平滑权重
        self.theta_ridge = theta_ridge        # theta 岭回归系数
        self.v_lambda = v_lambda              # 速度平滑权重
        self.v_ridge = v_ridge                # 速度岭回归系数
        self.a_lambda = a_lambda              # 加速度平滑权重
        self.a_ridge = a_ridge                # 加速度岭回归系数
        self.kappa_lambda = kappa_lambda      # 曲率平滑权重
        self.kappa_ridge = kappa_ridge        # 曲率岭回归系数

    def get_action_space_dims(self) -> tuple[int, int]:
        """Get the dimensions of the action space."""
        # 中文方法注释：
        # 返回动作空间的维度形状（不含 batch 维）。
        # 返回值：
        #   tuple[int, int]: (n_waypoints, 2)，即 n_waypoints 个时刻，每时刻 2 个控制量 (a, kappa)。
        return (self.n_waypoints, 2)

    def is_within_bounds(self, action: torch.Tensor) -> torch.Tensor:
        """Check if a normalized action is within bounds.

        Args:
            action: (..., N, 2)

        Returns:
            is_within_bounds: (...,)
        """
        # 中文方法注释：
        # 检查归一化动作反归一化后是否在物理边界内。
        # 输入 action 为归一化后的动作（均值为0、方差为1 的标准化形式），
        # 需先反归一化为真实物理量，再与 accel_bounds / curvature_bounds 比较。
        # 参数说明：
        #   action (torch.Tensor): 归一化后的动作，形状 (..., N, 2)，最后一维为 (a_norm, kappa_norm)。
        # 返回值：
        #   is_within_bounds (torch.Tensor): 布尔张量，形状 (...,)，
        #       表示每个 batch 的所有时刻控制量是否都在物理边界内。

        # 取出归一化后的加速度分量，形状 (..., N)
        accel = action[..., 0]
        # 取出归一化后的曲率分量，形状 (..., N)
        kappa = action[..., 1]
        # 将加速度均值移至与 accel 相同的设备
        accel_mean = self.accel_mean.to(accel.device)
        # 将加速度标准差移至与 accel 相同的设备
        accel_std = self.accel_std.to(accel.device)
        # 将曲率均值移至与 kappa 相同的设备
        kappa_mean = self.curvature_mean.to(kappa.device)
        # 将曲率标准差移至与 kappa 相同的设备
        kappa_std = self.curvature_std.to(kappa.device)
        # 反归一化加速度：a_real = a_norm * std + mean
        accel = accel * accel_std + accel_mean
        # 反归一化曲率：kappa_real = kappa_norm * std + mean
        kappa = kappa * kappa_std + kappa_mean
        # 检查加速度是否在 [accel_min, accel_max] 内，逐元素布尔张量 (..., N)
        is_accel_within_bounds = (accel >= self.accel_bounds[0]) & (accel <= self.accel_bounds[1])
        # 检查曲率是否在 [curvature_min, curvature_max] 内，逐元素布尔张量 (..., N)
        is_kappa_within_bounds = (kappa >= self.curvature_bounds[0]) & (
            kappa <= self.curvature_bounds[1]
        )
        # 对所有时刻取逻辑与，再在最后一维（时刻维）取全部为 True，得到 (...,) 形状的结果
        # 表达式拆解：先 & 得到每个时刻 accel 和 kappa 同时满足条件的布尔，
        #           再 dim=-1 取所有时刻都满足，得到每个 batch 的最终判断
        return torch.all(is_accel_within_bounds & is_kappa_within_bounds, dim=-1)

    @torch.no_grad()
    @torch.amp.autocast(device_type="cuda", enabled=False)
    def _v_to_a(self, v: torch.Tensor) -> torch.Tensor:
        """Compute the acceleration from the velocity.

        Define:
            Δv_t = v_t+1 - v_t

        According to the kinematic model
            Δv_t = dt * a_t

        => solve it by single-constrained solver

        Args:
            v: (..., N+1)

        Returns:
            a: (..., N)
        """
        # 中文方法注释：
        # 由速度序列反解加速度序列。
        # 运动学关系：Δv_t = v_{t+1} - v_t = dt * a_t，即 a_t = Δv_t / dt。
        # 但直接差分会引入噪声，因此用带平滑正则的最小二乘求解（Tikhonov 正则化）。
        # 参数说明：
        #   v (torch.Tensor): 速度序列，形状 (..., N+1)，包含 N+1 个时刻的速度。
        # 返回值：
        #   a (torch.Tensor): 加速度序列，形状 (..., N)，包含 N 个时刻的加速度。
        # 装饰器说明：
        #   @torch.no_grad(): 不计算梯度（推理/数据处理场景）。
        #   @torch.amp.autocast(device_type="cuda", enabled=False): 禁用 cuda 自动混合精度，
        #       保证数值精度（求解线性方程对精度敏感）。

        # 计算速度差分并除以 dt 得到「直接」加速度估计 dv，形状 (..., N)
        dv = (v[..., 1:] - v[..., :-1]) / self.dt  # (..., N)
        # NOTE: for Tikhonov regularization
        # 1st order means we want small jerk
        # 2nd order means we want small difference between jerk
        # We use 2nd order here as we do not want to penalize the jerk itself directly but only
        # smoothness of the jerk.
        # 中文注释：Tikhonov 正则化的阶数含义：
        #   1 阶：惩罚 jerk（加速度的差分）本身，使其绝对值小。
        #   2 阶：惩罚 jerk 的差分（即加速度的二阶差分），只要求 jerk 平滑而不要求其绝对值小。
        # 此处采用 2 阶，因为我们不希望直接压制 jerk 大小，只希望 jerk 平滑。
        # 调用 solve_xs_eq_y 求解 x*s = y 形式的最小二乘问题：
        #   - s=1（因为关系式为 a * 1 = dv）
        #   - y=dv（目标加速度）
        #   - lam=a_lambda（平滑权重）
        #   - ridge=a_ridge（岭回归系数）
        #   - w_smooth2=1.0（启用 2 阶平滑）
        a = solve_xs_eq_y(
            s=torch.ones_like(dv),
            y=dv,
            dt=self.dt,
            lam=self.a_lambda,
            ridge=self.a_ridge,
            w_smooth1=None,
            w_smooth2=1.0,
            w_smooth3=None,
        )
        return a

    @torch.no_grad()
    @torch.amp.autocast(device_type="cuda", enabled=False)
    def _theta_v_a_to_kappa(
        self,
        theta: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the curvature from the theta, v, a, jerk.

        The kappa is computed by

            s = dt * v + dt^2 * a / 2
            kappa = dtheta / s

        where dtheta is the unwrapped heading difference.

        Args:
            theta: (..., N+1) unwrapped heading
            v: (..., N+1) velocity
            a: (..., N) acceleration

        Returns:
            kappa: (..., N)
        """
        # 中文方法注释：
        # 由朝向角、速度、加速度反解曲率序列。
        # 推导：弧长增量 s = dt * v + (dt^2 / 2) * a（梯形/二阶积分位移），
        #       曲率 kappa = dtheta / s（朝向角变化率除以弧长）。
        # 同样使用带平滑正则的最小二乘求解，避免直接差分噪声放大。
        # 参数说明：
        #   theta (torch.Tensor): 朝向角序列（已解卷绕），形状 (..., N+1)。
        #   v (torch.Tensor): 速度序列，形状 (..., N+1)。
        #   a (torch.Tensor): 加速度序列，形状 (..., N)。
        # 返回值：
        #   kappa (torch.Tensor): 曲率序列，形状 (..., N)。

        # 计算朝向角差分 dtheta，形状 (..., N)
        dtheta = theta[..., 1:] - theta[..., :-1]  # (..., N)
        # 取出时间步长
        dt = self.dt
        # 计算每个时刻的弧长增量 s = dt*v + (dt^2/2)*a，形状 (..., N)
        # 注意 v 用前 N 个时刻（v[..., :-1]），与 a 对齐
        s = dt * v[..., :-1] + (dt**2) / 2.0 * a  # (..., N)

        # 数据项权重，全 1（所有时刻同等重要），形状与 dtheta 相同
        w = torch.ones_like(dtheta)
        # NOTE: for Tikhonov regularization
        # 1st order means we want small kappa 1st order difference
        # 2nd order means we want small kappa 2nd order difference
        # 中文注释：Tikhonov 正则化阶数含义：
        #   1 阶：惩罚 kappa 的一阶差分（使 kappa 相邻变化小）。
        #   2 阶：惩罚 kappa 的二阶差分（使 kappa 变化率平滑，而非 kappa 本身绝对值小）。
        # 此处用 2 阶，使 kappa 序列平滑。
        # 调用 solve_xs_eq_y 求解 kappa * s = dtheta 的最小二乘问题：
        #   - s=弧长增量, y=dtheta, w_data=w（数据权重）
        #   - w_smooth2=1.0（启用 2 阶平滑）
        #   - lam=kappa_lambda, ridge=kappa_ridge
        return solve_xs_eq_y(
            s=s,
            y=dtheta,
            w_data=w,
            w_smooth1=None,
            w_smooth2=1.0,
            w_smooth3=None,
            lam=self.kappa_lambda,
            ridge=self.kappa_ridge,
            dt=self.dt,
        )

    @torch.no_grad()
    @torch.amp.autocast(device_type="cuda", enabled=False)
    def estimate_t0_states(
        self, traj_history_xyz: torch.Tensor, traj_history_rot: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Estimate the t0 states from the trajectory history."""
        # 中文方法注释：
        # 从历史轨迹估计 t0 时刻（当前时刻）的初始状态。
        # 当前实现估计初始速度 v0，方法是对历史轨迹用最小二乘反解速度序列，
        # 取最后一个历史时刻的速度作为 v0。
        # 参数说明：
        #   traj_history_xyz (torch.Tensor): 历史轨迹位置，形状 (..., N_hist, 3)。
        #   traj_history_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (..., N_hist, 3, 3)。
        # 返回值：
        #   dict[str, torch.Tensor]: 包含初始状态的字典，键 "v" 对应初始速度 v0，
        #       形状 (...,)。
        # 装饰器说明：禁用梯度计算和 cuda 自动混合精度。

        # 提取历史轨迹的 xy 分量，形状 (..., N_hist, 2)
        full_xy = traj_history_xyz[..., :2]  # (..., N_hist, 2)
        # 计算相邻位置的位移增量 dxy，形状 (..., N_hist-1, 2)
        dxy = full_xy[..., 1:, :] - full_xy[..., :-1, :]  # (..., N_hist-1, 2)
        # 从历史旋转矩阵提取偏航角 theta，形状 (..., N_hist)
        theta = so3_to_yaw_torch(traj_history_rot)
        # 对偏航角进行解卷绕，确保相邻角度差在 (-pi, pi]，避免跨 ±pi 时跳变
        theta = unwrap_angle(theta)

        # 调用 dxy_theta_to_v_without_v0 反解速度序列（不需要预先给定 v0），形状 (..., N_hist)
        # 该函数通过梯形积分关系 + 3 阶 Tikhonov 平滑求解
        v = dxy_theta_to_v_without_v0(
            dxy=dxy, theta=theta, dt=self.dt, v_lambda=self.v_lambda, v_ridge=self.v_ridge
        )  # (..., N+1)
        # 取速度序列的最后一个值作为 t0 时刻的初始速度 v0，形状 (...,)
        v_t0 = v[..., -1]
        # 返回包含 v0 的字典
        return {"v": v_t0}

    @torch.no_grad()
    @torch._dynamo.disable()
    @torch.amp.autocast(device_type="cuda", enabled=False)
    def traj_to_action(
        self,
        traj_history_xyz: torch.Tensor,
        traj_history_rot: torch.Tensor,
        traj_future_xyz: torch.Tensor,
        traj_future_rot: torch.Tensor,
        t0_states: dict[str, torch.Tensor] | None = None,
        output_all_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Transform the future trajectory to the action space.

        Here we assume the traj_history_xyz[..., -1, :] is the current position and is all zeros.

        Args:
            traj_history_xyz: (..., T, 3)
            traj_history_rot: (..., T, 3, 3)
            traj_future_xyz: (..., T, 3)
            traj_future_rot: (..., T, 3, 3)
            t0_states: initial state estimate
            output_all_states: whether to output all the states

        Returns:
            action: (..., T, 2)
        """
        # 中文方法注释：
        # 将未来轨迹转换为动作空间动作（核心反向求解）。
        # 求解链路：轨迹 (x,y,theta) -> 速度 v -> 加速度 a -> 曲率 kappa，
        # 然后对 (a, kappa) 做归一化（零均值单位方差）。
        # 假设：traj_history_xyz[..., -1, :] 是当前位置（t0），且为全零（参考系原点）。
        # 参数说明：
        #   traj_history_xyz (torch.Tensor): 历史轨迹位置，形状 (..., T_hist, 3)。
        #   traj_history_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (..., T_hist, 3, 3)。
        #   traj_future_xyz (torch.Tensor): 未来轨迹位置，形状 (..., T_fut, 3)。
        #   traj_future_rot (torch.Tensor): 未来轨迹旋转矩阵，形状 (..., T_fut, 3, 3)。
        #   t0_states (dict[str, torch.Tensor] | None): 预先估计的初始状态（含 v0），
        #       若为 None 则内部调用 estimate_t0_states 估计。
        #   output_all_states (bool): 是否额外输出所有中间状态（v, a, theta）。
        # 返回值：
        #   - 若 output_all_states=False: 返回归一化动作张量，形状 (..., T_fut, 2)。
        #   - 若 output_all_states=True: 返回元组 (action, all_states)，
        #     其中 all_states 形状 (..., T_fut, 3)，最后一维为 (v, a, theta)。
        # 装饰器说明：
        #   @torch._dynamo.disable(): 禁用 torch.compile 编译该函数（含动态控制流不适合编译）。

        # Validate inputs
        # 输入校验：未来轨迹长度必须等于配置的 n_waypoints
        if traj_future_xyz.shape[-2] != self.n_waypoints:
            raise ValueError(
                f"future trajectory must have length {self.n_waypoints} "
                f"but got {traj_future_xyz.shape[-2]}"
            )

        # 若未提供 t0 初始状态，则从历史轨迹估计（主要是 v0）
        if t0_states is None:
            t0_states = self.estimate_t0_states(traj_history_xyz, traj_history_rot)

        # Concatenate last history and future
        # NOTE: we assume the traj_history_xyz[..., -1, :] is the current position and it is all
        # zero.
        # 中文注释：拼接历史轨迹的最后一个点（t0 位置）与未来轨迹，作为完整的位移序列。
        # 假设 t0 位置全零（参考系原点），这样拼接后第一个位移从 0 出发。
        # full_xy 形状 (..., N+1, 2)，其中 N = n_waypoints
        full_xy = torch.cat([traj_history_xyz[..., -1:, :], traj_future_xyz], dim=-2)[
            ..., :2
        ]  # (..., N+1, 2)

        # 计算相邻路点的位移增量 dxy，形状 (..., N, 2)
        dxy = full_xy[..., 1:, :] - full_xy[..., :-1, :]  # (..., N, 2)
        # 对未来轨迹的朝向角进行平滑（带 3 阶 Tikhonov 正则），得到 theta 序列
        # theta_smooth 内部先从旋转矩阵提取 yaw 并解卷绕，再求解平滑后的 theta
        theta = theta_smooth(
            traj_future_rot=traj_future_rot,
            dt=self.dt,
            theta_lambda=self.theta_lambda,
            theta_ridge=self.theta_ridge,
        )

        # 从 t0_states 取出初始速度 v0，形状 (...,)
        v0 = t0_states["v"]
        # 由位移增量 dxy 与朝向 theta 反解速度序列 v（含初始速度 v0 约束），形状 (..., N+1)
        # 原理：梯形积分关系 Δp_t = (dt/2)*(v_t*u_t + v_{t+1}*u_{t+1})，u=[cos,sin]
        v = dxy_theta_to_v(
            dxy=dxy, theta=theta, v0=v0, dt=self.dt, v_lambda=self.v_lambda, v_ridge=self.v_ridge
        )  # (..., N+1)

        # 由速度序列 v 反解加速度 a，形状 (..., N)
        accel = self._v_to_a(v)  # (..., N+1), (..., N)

        # 由 (theta, v, a) 反解曲率 kappa，形状 (..., N)
        kappa = self._theta_v_a_to_kappa(theta, v, accel)  # (..., N)

        # normalize acceleration and kappa
        # 归一化加速度和曲率（零均值、单位方差）
        # 将归一化统计量移至对应设备
        accel_mean = self.accel_mean.to(accel.device)
        accel_std = self.accel_std.to(accel.device)
        kappa_mean = self.curvature_mean.to(kappa.device)
        kappa_std = self.curvature_std.to(kappa.device)
        # 加速度归一化：(a - mean) / std
        accel = (accel - accel_mean) / accel_std
        # 曲率归一化：(kappa - mean) / std
        kappa = (kappa - kappa_mean) / kappa_std

        # 根据是否输出中间状态返回不同结果
        if not output_all_states:
            # 默认：仅返回归一化动作，将 a 和 kappa 在最后一维堆叠，形状 (..., N, 2)
            return torch.stack([accel, kappa], dim=-1)  # (..., N, 2)
        else:
            # 额外输出所有中间状态：动作 + (v, a, theta) 堆叠
            # 注意 v 和 theta 取前 N 个时刻（与 a 对齐，去掉 N+1 中的最后一个）
            return torch.stack([accel, kappa], dim=-1), torch.stack(
                [v[:, :-1], accel, theta[:, :-1]], dim=-1
            )

    def action_to_traj(
        self,
        action: torch.Tensor,
        traj_history_xyz: torch.Tensor,
        traj_history_rot: torch.Tensor,
        t0_states: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform the action space to the trajectory.

        Args:
            action: (..., T, 2)
            traj_history_xyz: (..., T, 3)
            traj_history_rot: (..., T, 3, 3)
            t0_states: initial state estimate

        Returns:
            traj_future_xyz: (..., T, 3)
            traj_future_rot: (..., T, 3, 3)
        """
        # 中文方法注释：
        # 将动作空间动作转换为未来轨迹（核心正向积分）。
        # 这是 traj_to_action 的逆过程：由归一化的 (a, kappa) 反归一化后，
        # 依次积分得到 速度 v -> 朝向 theta -> 位置 (x, y)。
        # 参数说明：
        #   action (torch.Tensor): 归一化动作，形状 (..., T, 2)，最后一维为 (a_norm, kappa_norm)。
        #   traj_history_xyz (torch.Tensor): 历史轨迹位置，形状 (..., T_hist, 3)（用于取 batch 形状、z 坐标、估计 v0）。
        #   traj_history_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (..., T_hist, 3, 3)。
        #   t0_states (dict[str, torch.Tensor] | None): 预先估计的初始状态（含 v0）。
        # 返回值：
        #   tuple[torch.Tensor, torch.Tensor]：
        #     - traj_future_xyz (torch.Tensor): 未来轨迹位置，形状 (..., T, 3)。
        #     - traj_future_rot (torch.Tensor): 未来轨迹旋转矩阵，形状 (..., T, 3, 3)。

        # 拆分动作张量：加速度分量 accel 和曲率分量 kappa，形状均为 (..., T)
        accel, kappa = action[..., 0], action[..., 1]

        # 将归一化统计量移至对应设备
        accel_mean = self.accel_mean.to(accel.device)
        accel_std = self.accel_std.to(accel.device)
        kappa_mean = self.curvature_mean.to(kappa.device)
        kappa_std = self.curvature_std.to(kappa.device)
        # 反归一化加速度：a_real = a_norm * std + mean
        accel = accel * accel_std + accel_mean
        # 反归一化曲率：kappa_real = kappa_norm * std + mean
        kappa = kappa * kappa_std + kappa_mean

        # 若未提供初始状态，则从历史轨迹估计 v0
        if t0_states is None:
            t0_states = self.estimate_t0_states(traj_history_xyz, traj_history_rot)

        # 取出初始速度 v0，形状 (...,)
        v0 = t0_states["v"]
        # 取出时间步长
        dt = self.dt

        # 预计算 0.5 * dt^2 项，用于位移积分中的加速度二次项
        dt_2_term = 0.5 * (self.dt**2)
        # 速度积分：v_{t+1} = v_t + a_t * dt，使用 cumsum 累加得到速度序列
        # 拼接 v0 作为第一个速度值，得到完整速度序列 velocity，形状 (..., N+1)
        velocity = torch.cat(
            [
                v0.unsqueeze(-1),
                (v0.unsqueeze(-1) + torch.cumsum(accel * dt, dim=-1)),
            ],
            dim=-1,
        )  # (..., N+1)
        # 初始偏航角设为 0（参考系中 t0 朝向为 0），形状 (...,)
        initial_yaw = torch.zeros_like(v0)
        # 朝向角积分：theta_{t+1} = theta_t + kappa_t * v_t * dt + kappa_t * a_t * (dt^2/2)
        # 第一项 kappa*v*dt 是基于当前速度的角速度积分，
        # 第二项 kappa*a*(dt^2/2) 是加速度对角速度的二阶修正。
        # 拼接 initial_yaw 作为第一个朝向值，得到完整 theta 序列，形状 (..., N+1)
        theta = torch.cat(
            [
                initial_yaw.unsqueeze(-1),
                (
                    initial_yaw.unsqueeze(-1)
                    + torch.cumsum(kappa * velocity[..., :-1] * dt, dim=-1)
                    + torch.cumsum(kappa * accel * dt_2_term, dim=-1)
                ),
            ],
            dim=-1,
        )  # (..., N+1)
        # 预计算 0.5 * dt 项，用于梯形法位置积分
        half_dt_term = 0.5 * dt
        # 初始 x 坐标设为 0（参考系原点），形状 (...,)
        initial_x = torch.zeros_like(v0)
        # 初始 y 坐标设为 0，形状 (...,)
        initial_y = torch.zeros_like(v0)
        # x 位置积分（梯形法）：x_t = x_0 + sum(0.5*dt*(v_t*cos(theta_t) + v_{t+1}*cos(theta_{t+1})))
        # 即每段位移用前后速度与朝向的平均（梯形积分）。
        # cumsum 沿时间维累加，得到每个时刻的 x 坐标，形状 (..., N)
        x = (
            initial_x.unsqueeze(-1)
            + torch.cumsum(velocity[..., :-1] * torch.cos(theta[..., :-1]) * half_dt_term, dim=-1)
            + torch.cumsum(velocity[..., 1:] * torch.cos(theta[..., 1:]) * half_dt_term, dim=-1)
        )  # (..., N)
        # y 位置积分（梯形法）：与 x 类似，但用 sin(theta) 而非 cos(theta)
        # 形状 (..., N)
        y = (
            initial_y.unsqueeze(-1)
            + torch.cumsum(velocity[..., :-1] * torch.sin(theta[..., :-1]) * half_dt_term, dim=-1)
            + torch.cumsum(velocity[..., 1:] * torch.sin(theta[..., 1:]) * half_dt_term, dim=-1)
        )  # (..., N)
        # 取出 batch 维度形状（去掉最后两个维度 T_hist 和 3）
        batch_dim = traj_history_xyz.shape[:-2]
        # 创建未来轨迹位置张量，初始化为全零，形状 (*batch_dim, n_waypoints, 3)
        traj_future_xyz = torch.zeros(
            *batch_dim,
            self.n_waypoints,
            3,
            device=traj_history_xyz.device,
            dtype=traj_history_xyz.dtype,
        )
        # 填充 x 坐标（第 0 通道）
        traj_future_xyz[..., 0] = x
        # 填充 y 坐标（第 1 通道）
        traj_future_xyz[..., 1] = y
        # Handle only_xy case for output
        # z 坐标直接沿用历史轨迹最后一个时刻的 z 值（假设未来 z 不变，仅 xy 运动）
        traj_future_xyz[..., 2] = traj_history_xyz[..., -1:, 2]

        # 由朝向角 theta（去掉第一个 t0 时刻）构造 2D 旋转矩阵，再扩展为 3D 旋转矩阵
        # rotation_matrix_torch: 由 yaw 构造 2x2 旋转矩阵
        # rot_2d_to_3d: 将 2D 旋转（绕 z 轴）扩展为 3x3 旋转矩阵
        traj_future_rot = rot_2d_to_3d(rotation_matrix_torch(theta[..., 1:]))

        # 返回未来轨迹的位置和旋转矩阵
        return traj_future_xyz, traj_future_rot
