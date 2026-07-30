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
# 本文件提供了动作空间（action_space）模块的通用数值工具函数。
# 主要功能包括：
#   1. 角度处理：unwrap_angle（角度解卷绕，确保相邻差在 (-pi, pi]）。
#   2. 差分算子构造：first_order_D / second_order_D / third_order_D，
#      分别构造 1/2/3 阶差分矩阵 D，用于 Tikhonov 正则化中的平滑项。
#   3. 矩阵构造：construct_DTD，构造 D^T s D 形式的稠密平滑矩阵（多阶组合）。
#   4. 线性方程求解器：
#      - solve_single_constraint：求解带单点初始约束的最小二乘 + 平滑问题。
#      - solve_xs_eq_y：求解 x*s = y 形式的最小二乘 + 平滑问题（含奇异性处理）。
#   5. 运动学反解工具：
#      - dxy_theta_to_v_without_v0：由位移增量与朝向反解速度（无需 v0）。
#      - dxy_theta_to_v：同上但带初始速度 v0 约束。
#      - theta_smooth：对朝向角序列进行平滑。
# 这些函数服务于 UnicycleAccelCurvatureActionSpace，将轨迹反解为 (加速度, 曲率) 动作。

# 导入 einops 库，用于优雅的张量操作（einsum 缩并）
import einops
# 导入 PyTorch 核心库
import torch
# 导入旋转工具：
#   - round_2pi_torch: 将角度规整到 (-pi, pi] 范围
#   - so3_to_yaw_torch: 从 SO(3) 旋转矩阵提取偏航角
from alpamayo_r1.geometry.rotation import round_2pi_torch, so3_to_yaw_torch

# 导入日志工具，支持分布式训练下的 rank 感知日志
from alpamayo_r1.common import logging

# 创建当前模块的 rank 感知 logger，rank_zero_only=False 表示所有进程都输出日志
logger = logging.RankedLogger(__name__, rank_zero_only=False)
# 设置日志级别为 INFO
logger.setLevel("INFO")


def unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    """Unwrap the last dimension of the tensor to make sure the diff is in (-pi, pi]."""
    # 中文函数注释：
    # 角度解卷绕：对张量最后一维的角度序列进行解卷绕，
    # 确保相邻角度差落在 (-pi, pi] 范围内，避免角度在 ±pi 处发生跳变。
    # 参数说明：
    #   phi (torch.Tensor): 输入角度序列，形状 (..., L)，单位弧度。
    # 返回值：
    #   torch.Tensor: 解卷绕后的角度序列，形状同输入 (..., L)，
    #       第一个点保持不变，后续点通过累加修正后的差分得到。
    # 算法：保留第一个角度，对相邻差分用 round_2pi_torch 规整到 (-pi, pi]，
    #       再用 cumsum 累加还原。

    # 计算相邻角度差 d，形状 (..., L-1)
    d = torch.diff(phi, dim=-1)
    # 将差分规整到 (-pi, pi] 范围，消除 2pi 倍数的跳变
    d = round_2pi_torch(d)
    # 保留第一个角度 phi[..., :1]，再拼接第一个角度加上累加修正差分后的结果
    # 即 theta[t] = theta[0] + sum_{i<t} d[i]，形状 (..., L)
    return torch.cat([phi[..., :1], phi[..., :1] + torch.cumsum(d, dim=-1)], dim=-1)


def first_order_D(
    N: int,
    lead_shape: tuple[int, ...],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the banded matrix for the first-order smoothing term."""
    # 中文函数注释：
    # 构造一阶差分矩阵 D1，用于 Tikhonov 正则化的一阶平滑项。
    # D1 形状 (..., N-1, N)，每行实现一阶向后差分：D1[i, i] = -1, D1[i, i+1] = 1。
    # 即 (D1 @ x)[i] = x[i+1] - x[i]，表示序列的一阶差分（速度、jerk 等）。
    # 参数说明：
    #   N (int): 待求解变量序列的长度。
    #   lead_shape (tuple[int, ...]): 输出矩阵的前导 batch 形状（用于批量构造）。
    #   device (torch.device): 输出矩阵所在设备，默认 CPU。
    #   dtype (torch.dtype): 输出矩阵数据类型，默认 float32。
    # 返回值：
    #   torch.Tensor: 一阶差分矩阵，形状 (*lead_shape, N-1, N)。

    # 创建全零矩阵 D，形状 (*lead_shape, N-1, N)
    D = torch.zeros(*lead_shape, N - 1, N, dtype=dtype, device=device)
    # 行索引 0..N-2
    rows = torch.arange(N - 1, device=device)
    # 对角线位置 (i, i) 填 -1
    D[..., rows, rows] = -1.0
    # 超对角线位置 (i, i+1) 填 +1，从而每行表示 x[i+1]-x[i]
    D[..., rows, rows + 1] = 1.0
    return D


def second_order_D(
    N: int,
    lead_shape: tuple[int, ...],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the banded matrix for the second-order smoothing term."""
    # 中文函数注释：
    # 构造二阶差分矩阵 D2，用于 Tikhonov 正则化的二阶平滑项。
    # D2 形状 (..., N-2, N)，每行实现二阶差分：D2[i,i]=-1, D2[i,i+1]=2, D2[i,i+2]=-1。
    # 即 (D2 @ x)[i] = x[i+2] - 2*x[i+1] + x[i]，表示序列的二阶差分（加速度、jerk 的差分等）。
    # 参数说明：
    #   N (int): 待求解变量序列的长度。
    #   lead_shape (tuple[int, ...]): 输出矩阵的前导 batch 形状。
    #   device (torch.device): 输出矩阵所在设备，默认 CPU。
    #   dtype (torch.dtype): 输出矩阵数据类型，默认 float32。
    # 返回值：
    #   torch.Tensor: 二阶差分矩阵，形状 (*lead_shape, max(N-2, 0), N)。

    # 创建全零矩阵 D，行数为 max(N-2, 0)（防止 N<2 时报错），形状 (*lead_shape, max(N-2,0), N)
    D = torch.zeros(*lead_shape, max(N - 2, 0), N, dtype=dtype, device=device)
    # 行索引 0..max(N-3, 0)
    rows = torch.arange(max(N - 2, 0), device=device)
    # 对角线 (i, i) 填 -1
    D[..., rows, rows] = -1.0
    # 第一超对角线 (i, i+1) 填 +2
    D[..., rows, rows + 1] = 2.0
    # 第二超对角线 (i, i+2) 填 -1，从而每行表示 x[i+2]-2x[i+1]+x[i]
    D[..., rows, rows + 2] = -1.0
    return D


def third_order_D(
    N: int,
    lead_shape: tuple[int, ...],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the banded matrix for the third-order smoothing term."""
    # 中文函数注释：
    # 构造三阶差分矩阵 D3，用于 Tikhonov 正则化的三阶平滑项。
    # D3 形状 (..., N-3, N)，每行实现三阶差分：
    #   D3[i,i]=-1, D3[i,i+1]=3, D3[i,i+2]=-3, D3[i,i+3]=1。
    # 即 (D3 @ x)[i] = x[i+3] - 3*x[i+2] + 3*x[i+1] - x[i]，
    # 表示序列的三阶差分（jerk 的差分、snap 等），用于平滑 jerk 本身。
    # 参数说明：
    #   N (int): 待求解变量序列的长度。
    #   lead_shape (tuple[int, ...]): 输出矩阵的前导 batch 形状。
    #   device (torch.device): 输出矩阵所在设备，默认 CPU。
    #   dtype (torch.dtype): 输出矩阵数据类型，默认 float32。
    # 返回值：
    #   torch.Tensor: 三阶差分矩阵，形状 (*lead_shape, max(N-3, 0), N)。

    # 创建全零矩阵 D，行数为 max(N-3, 0)（防止 N<3 时报错）
    D = torch.zeros(*lead_shape, max(N - 3, 0), N, dtype=dtype, device=device)
    # 行索引 0..max(N-4, 0)
    rows = torch.arange(max(N - 3, 0), device=device)
    # 对角线 (i, i) 填 -1
    D[..., rows, rows] = -1.0
    # 第一超对角线 (i, i+1) 填 +3
    D[..., rows, rows + 1] = 3.0
    # 第二超对角线 (i, i+2) 填 -3
    D[..., rows, rows + 2] = -3.0
    # 第三超对角线 (i, i+3) 填 +1，从而每行表示 x[i+3]-3x[i+2]+3x[i+1]-x[i]
    D[..., rows, rows + 3] = 1.0
    return D


@torch.amp.autocast(device_type="cuda", enabled=False)
@torch.no_grad()
@torch._dynamo.disable()
def construct_DTD(
    N: int,
    lead: tuple[int, ...],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    w_smooth1: float | torch.Tensor | None = None,
    w_smooth2: float | torch.Tensor | None = None,
    w_smooth3: float | torch.Tensor | None = None,
    lam: float = 1e-3,
    dt: float = 1.0,
) -> torch.Tensor:
    """Construct the dense matrix D^T s D for multiple orders of smoothing.

    Explanation of the smoothing lambda term:

    For 1st/2nd/3rd smoothing term, we are multiplying the DTD by 1/dt**2, 1/dt**4 and 1/dt**6
    respectively. The reason is that, for example for the 2nd order smoothing term, we are
    minimizing the following term:
        sum_i={0, ..., N-1} lambda * w_smooth2_i * (d^2 x_i / dt^2)**2
    After taking the derivative, we will get the following on the LHS in the normal equation:
        lambda / dt**4 * w_smooth2_i * DTD_2nd.
    Similar explanation applies to the 1st and 3rd order smoothing terms.

    Args:
        N: int, the length of the solving variables.
        lead: tuple, the shape of the leading dimensions of the output matrix.
        device: torch.device, the device of the output matrix.
        dtype: torch.dtype, the dtype of the output matrix.
        w_smooth1: float | torch.Tensor | None, the weight for the first-order smoothing term.
        w_smooth2: float | torch.Tensor | None, the weight for the second-order smoothing term.
        w_smooth3: float | torch.Tensor | None, the weight for the third-order smoothing term.
        lam: float, the weight for the smoothing term.
        dt: float, the time step.

    Returns:
        DTD: torch.Tensor, the dense matrix D^T s D for multiple orders of smoothing.
    """
    # 中文函数注释：
    # 构造稠密的平滑矩阵 D^T s D（多阶组合），用于法方程中的 Tikhonov 正则项。
    # 该矩阵将加到 A^T A + ridge*I 上，形成法方程的左端项。
    # 平滑 lambda 的解释：
    #   1/2/3 阶平滑项分别乘以 1/dt^2、1/dt^4、1/dt^6。
    #   原因：例如 2 阶平滑最小化 sum lambda*w*(d^2x/dt^2)^2，
    #         求导后法方程左端出现 lambda/dt^4 * w * DTD_2nd。1/3 阶同理。
    # 参数说明：
    #   N (int): 待求解变量序列长度。
    #   lead (tuple[int, ...]): 输出矩阵的前导 batch 形状。
    #   device (torch.device): 输出矩阵所在设备。
    #   dtype (torch.dtype): 输出矩阵数据类型。
    #   w_smooth1 (float | torch.Tensor | None): 1 阶平滑权重；为 None 表示不启用 1 阶。
    #   w_smooth2 (float | torch.Tensor | None): 2 阶平滑权重；为 None 表示不启用 2 阶。
    #   w_smooth3 (float | torch.Tensor | None): 3 阶平滑权重；为 None 表示不启用 3 阶。
    #   lam (float): 平滑项总体权重。
    #   dt (float): 时间步长（用于 dt 的幂次归一化）。
    # 返回值：
    #   DTD (torch.Tensor): 多阶组合的稠密平滑矩阵，形状 (*lead, N, N)。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 初始化 DTD 为全零矩阵，形状 (*lead, N, N)
    DTD = torch.zeros(*lead, N, N, dtype=dtype, device=device)
    # ===== 1 阶平滑项 =====
    if w_smooth1 is not None:
        # 计算 1 阶平滑的 lambda/dt^2 系数（推导见函数 docstring）
        lam_1 = lam / dt**2
        # 若权重为标量，则广播为与 D1 行数相同形状的张量
        if isinstance(w_smooth1, float):
            w_smooth1_tensor = torch.full(
                (*lead, max(N - 1, 0)), w_smooth1, dtype=dtype, device=device
            )
        else:
            # 否则直接使用提供的张量权重
            w_smooth1_tensor = w_smooth1
        # 构造 1 阶差分矩阵 D1，形状 (*lead, N-1, N)
        D1 = first_order_D(N, lead, device=device, dtype=dtype)
        # 累加 lam_1 * (D1*w)^T @ D1 到 DTD
        # einsum "... i j, ... i k -> ... j k" 表示对 i 维求和（矩阵乘法）
        # D1 * w_smooth1_tensor.unsqueeze(-1) 将每行乘以对应权重
        DTD += lam_1 * einops.einsum(
            D1 * w_smooth1_tensor.unsqueeze(-1), D1, "... i j, ... i k -> ... j k"
        )

    # ===== 2 阶平滑项 =====
    if w_smooth2 is not None:
        # 计算 2 阶平滑的 lambda/dt^4 系数
        lam_2 = lam / dt**4
        # 若权重为标量，广播为张量
        if isinstance(w_smooth2, float):
            w_smooth2_tensor = torch.full(
                (*lead, max(N - 2, 0)), w_smooth2, dtype=dtype, device=device
            )
        else:
            w_smooth2_tensor = w_smooth2
        # 构造 2 阶差分矩阵 D2，形状 (*lead, N-2, N)
        D2 = second_order_D(N, lead, device=device, dtype=dtype)
        # 累加 lam_2 * (D2*w)^T @ D2 到 DTD
        DTD += lam_2 * einops.einsum(
            D2 * w_smooth2_tensor.unsqueeze(-1), D2, "... i j, ... i k -> ... j k"
        )

    # ===== 3 阶平滑项 =====
    if w_smooth3 is not None:
        # 计算 3 阶平滑的 lambda/dt^6 系数
        lam_3 = lam / dt**6
        # 若权重为标量，广播为张量
        if isinstance(w_smooth3, float):
            w_smooth3_tensor = torch.full(
                (*lead, max(N - 3, 0)), w_smooth3, dtype=dtype, device=device
            )
        else:
            w_smooth3_tensor = w_smooth3
        # 构造 3 阶差分矩阵 D3，形状 (*lead, N-3, N)
        D3 = third_order_D(N, lead, device=device, dtype=dtype)

        # 累加 lam_3 * (D3*w)^T @ D3 到 DTD
        DTD += lam_3 * einops.einsum(
            D3 * w_smooth3_tensor.unsqueeze(-1), D3, "... i j, ... i k -> ... j k"
        )

    # 返回组合后的稠密平滑矩阵
    return DTD


@torch.amp.autocast(device_type="cuda", enabled=False)
@torch.no_grad()
@torch._dynamo.disable()
def solve_single_constraint(
    x_init: torch.Tensor,
    x_target: torch.Tensor,
    w_data: torch.Tensor | None = None,
    w_smooth1: float | torch.Tensor | None = None,
    w_smooth2: float | torch.Tensor | None = None,
    w_smooth3: float | torch.Tensor | None = None,
    lam: float = 1e-3,
    ridge: float = 0.0,
    dt: float = 1.0,
) -> torch.Tensor:
    """Solve a single-point constrained sequence with multiple orders of smoothing.

    This function solves the following problem:
        min_x={x_1, ..., x_N} sum_i={0, ..., N-1} w_data_i (x_i - x_target_i)**2 + smooth_terms
        subject to:
            x_0 = x_init

    Args:
        x_init: the initial value.
        x_target: the target value.
        w_data: the weight for the data term.
        w_smooth1: the weight for the first-order smoothing term.
        w_smooth2: the weight for the second-order smoothing term.
        w_smooth3: the weight for the third-order smoothing term.
        lam: the weight for the smoothing term.
        ridge: the ridge for regularization.
        dt: the time step.

    Returns:
        x: the solved value.
    """
    # 中文函数注释：
    # 求解带单点初始约束的最小二乘 + 多阶平滑问题。
    # 优化问题：min_{x_1..x_N} sum_i w_data_i*(x_i - x_target_i)^2 + smooth_terms
    #          subject to: x_0 = x_init（首点固定为 x_init）。
    # 通过将 x_0 视为已知常数，对 x_1..x_N 求解法方程。
    # 参数说明：
    #   x_init (torch.Tensor): 初始值 x_0，形状 (...,)（每个 batch 一个标量）。
    #   x_target (torch.Tensor): 目标值序列，形状 (..., N)，待拟合的参考。
    #   w_data (torch.Tensor | None): 数据项权重，形状 (..., N)；为 None 时全 1。
    #   w_smooth1/w_smooth2/w_smooth3: 1/2/3 阶平滑权重，None 表示不启用。
    #   lam (float): 平滑项总体权重。
    #   ridge (float): 岭回归（L2）正则系数。
    #   dt (float): 时间步长。
    # 返回值：
    #   x (torch.Tensor): 求解得到的序列，形状 (..., N+1)（包含固定的 x_0）。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 取出目标张量的设备和数据类型
    device, dtype = x_target.device, x_target.dtype
    # 解析前导 batch 形状 lead 和序列长度 N
    *lead, N = x_target.shape
    # 校验：序列长度必须为正
    if N <= 0:
        raise ValueError("x_mid must have a positive last-dimension length N.")
    # 若未提供数据权重，则使用全 1 权重
    if w_data is None:
        w_data = torch.ones_like(x_target)
    # 将 x_init 转为张量并匹配 dtype/device
    x_init = torch.as_tensor(x_init, dtype=dtype, device=device)

    # Solve the normal equation
    # (A^TA + D^TD + ridge * I) x = A^T b
    # 求解法方程：(A^T A + D^T D + ridge*I) x = A^T b
    # 构造数据项矩阵 A_data = I（单位阵），形状 (*lead, N, N)
    A_data = torch.eye(N, dtype=dtype, device=device).expand(*lead, N, N)
    # 加权数据矩阵 A_w = A * w（每列乘以对应权重）
    Aw_data = A_data * w_data.unsqueeze(-1)
    # 在禁用 cuda 自动混合精度的上下文中计算，保证数值稳定
    with torch.amp.autocast(device_type="cuda", enabled=False):
        # 计算 A^T A = sum_i A_w[i,j] * A[i,k]，形状 (*lead, N, N)
        ATA = einops.einsum(Aw_data, A_data, "... i j, ... i k -> ... j k")
        # 计算右端项 rhs = A^T b = sum_i A_w[i,j] * x_target[i]，形状 (*lead, N)
        rhs = einops.einsum(Aw_data, x_target, "... i j, ... i -> ... j")

    # The dim is N + 1 because we have x_init as the first element
    # 中文注释：DTD 维度为 N+1，因为序列包含固定的 x_0
    # 构造平滑矩阵 DTD，对应 N+1 长度的序列（含 x_init 列/行）
    DTD = construct_DTD(
        N + 1,
        lead,
        device=device,
        dtype=dtype,
        w_smooth1=w_smooth1,
        w_smooth2=w_smooth2,
        w_smooth3=w_smooth3,
        lam=lam,
        dt=dt,
    )
    # 从 rhs 中减去 x_init 对应的耦合项：DTD[1:, 0] * x_init
    # 这是因为 x_0 固定，需将其影响移到右端
    rhs -= DTD[..., 1:, 0] * x_init.unsqueeze(-1)

    # 岭回归正则项 ridge*I，形状 (*lead, N, N)
    ridge_term = ridge * torch.eye(N, dtype=dtype, device=device).expand(*lead, N, N)
    # strip off the x_init term
    # 中文注释：从 DTD 中剥离 x_0 对应的行列，得到 (*lead, N, N) 的左端矩阵
    lhs = ATA + DTD[..., 1:, 1:] + ridge_term

    # Cholesky 分解左端矩阵 L（要求对称正定）
    L = torch.linalg.cholesky(lhs)
    # 用 Cholesky 求解线性方程组，再压缩最后一维，得到 x_1..x_N，形状 (*lead, N)
    x = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)  # (..., N)

    # 拼接固定的 x_0 与求解得到的 x_1..x_N，得到完整序列，形状 (..., N+1)
    x = torch.cat([x_init.unsqueeze(-1), x], dim=-1)  # (..., N+1)
    return x


@torch.amp.autocast(device_type="cuda", enabled=False)
@torch.no_grad()
@torch._dynamo.disable()
def solve_xs_eq_y(
    s: torch.Tensor,
    y: torch.Tensor,
    w_data: torch.Tensor | None = None,
    w_smooth1: float | torch.Tensor | None = None,
    w_smooth2: float | torch.Tensor | None = None,
    w_smooth3: float | torch.Tensor | None = None,
    lam: float = 1e-3,
    ridge: float = 0.0,
    dt: float = 1.0,
) -> torch.Tensor:
    """Solve the following problem:

    min_x={x_0, ..., x_N-1} sum_i={0, ..., N-1} w_data_i (x_i * s_i - y_i)**2 + smooth_terms

    Args:
        s (..., N): the slope
        y (..., N): the y-value
        w_data (..., N): the weight for the data term
        w_smooth1: the weight for the first-order smoothing term
        w_smooth2: the weight for the second-order smoothing term
        w_smooth3: the weight for the third-order smoothing term
        lam: the weight for smoothness term
        ridge: the ridge for regularization
        dt: the time step

    Returns:
        x: the solved value.
    """
    # 中文函数注释：
    # 求解 x*s = y 形式的最小二乘 + 多阶平滑问题（无初始约束）。
    # 优化问题：min_{x_0..x_{N-1}} sum_i w_data_i*(x_i*s_i - y_i)^2 + smooth_terms。
    # 数据项为 (x_i * s_i - y_i)^2，其中 s 是斜率/系数，y 是目标值。
    # 通过 Cholesky 分解法方程求解；若矩阵奇异则增大 ridge 重试。
    # 参数说明：
    #   s (torch.Tensor): 斜率/系数序列，形状 (..., N)。
    #   y (torch.Tensor): 目标值序列，形状 (..., N)。
    #   w_data (torch.Tensor | None): 数据项权重，形状 (..., N)；为 None 时全 1。
    #   w_smooth1/w_smooth2/w_smooth3: 1/2/3 阶平滑权重。
    #   lam (float): 平滑项总体权重。
    #   ridge (float): 岭回归正则系数（用于处理奇异性）。
    #   dt (float): 时间步长。
    # 返回值：
    #   x (torch.Tensor): 求解得到的序列，形状 (..., N)。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 取出目标张量的设备和数据类型
    device, dtype = y.device, y.dtype
    # 解析前导 batch 形状 lead 和序列长度 N
    *lead, N = y.shape
    # 若未提供数据权重，则使用全 1 权重
    if w_data is None:
        w_data = torch.ones_like(y)
    # 校验：数据权重形状必须与 y 相同
    if w_data.shape != y.shape:
        raise ValueError("w_data must have the same shape as y")

    # Solve the normal equation
    # (A^TA + D^TD + ridge * I) x = A^T b
    # 求解法方程：(A^T A + D^T D + ridge*I) x = A^T b
    # 构造数据项矩阵 A_data = diag(s)，即对角矩阵对角线为 s，形状 (*lead, N, N)
    A_data = torch.diag_embed(s)
    # 加权数据矩阵 A_w = A * w（每列乘以对应权重）
    Aw_data = A_data * w_data.unsqueeze(-1)
    # 在禁用 cuda 自动混合精度的上下文中计算
    with torch.amp.autocast(device_type="cuda", enabled=False):
        # 计算 A^T A = sum_i A_w[i,j] * A[i,k]，形状 (*lead, N, N)
        ATA = einops.einsum(Aw_data, A_data, "... i j, ... i k -> ... j k")
        # 计算右端项 rhs = A^T b = sum_i A_w[i,j] * y[i]，形状 (*lead, N)
        rhs = einops.einsum(Aw_data, y, "... i j, ... i -> ... j")

    # 构造平滑矩阵 DTD，形状 (*lead, N, N)
    DTD = construct_DTD(
        N,
        lead,
        device=device,
        dtype=dtype,
        w_smooth1=w_smooth1,
        w_smooth2=w_smooth2,
        w_smooth3=w_smooth3,
        lam=lam,
        dt=dt,
    )

    # NOTE: Since there is no terminal constraint, we need to handle the singularity case by
    # increasing the ridge term.
    # 中文注释：由于没有终端约束，矩阵可能奇异，
    # 通过逐步增大 ridge 系数来处理奇异性（岭回归正则化）。
    # L 初始化为 None，进入循环
    L = None
    while L is None:
        try:
            # 构造岭回归正则项 ridge*I，形状 (*lead, N, N)
            ridge_term = ridge * torch.eye(N, dtype=dtype, device=device).expand(*lead, N, N)
            # 左端矩阵 lhs = A^T A + D^T D + ridge*I
            lhs = ATA + DTD + ridge_term
            # Ensure dtype consistency for torch.compile fake tensor meta pass
            # 中文注释：确保 rhs 与 lhs 数据类型一致（torch.compile fake tensor 元信息检查要求）
            if rhs.dtype != lhs.dtype:
                rhs = rhs.to(lhs.dtype)
            # 尝试 Cholesky 分解（要求对称正定）
            L = torch.linalg.cholesky(lhs)
        except RuntimeError as e:
            # 分解失败（矩阵非正定/奇异），记录错误
            logger.error(f"Error in cholesky decomposition: {e}", exc_info=True)
            # 增大 ridge 系数 10 倍以增强正则化
            ridge *= 10
            logger.warning(f"Resolving singularity using ridge {ridge}")

    # 用 Cholesky 求解线性方程组，压缩最后一维，得到解 x，形状 (..., N)
    return torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)  # (..., N)


@torch.no_grad()
@torch.amp.autocast(device_type="cuda", enabled=False)
@torch._dynamo.disable()
def dxy_theta_to_v_without_v0(
    dxy: torch.Tensor,
    theta: torch.Tensor,
    dt: float = 1.0,
    v_lambda: float = 1e-4,
    v_ridge: float = 1e-4,
) -> torch.Tensor:
    """Given the dxy and theta, compute the velocity.
    The velocity is defined by the trapezoidal integration:

    define:
        u_t = [cos theta_t, sin theta_t]
        Δp_t = p_t+1 - p_t
    We have:
        Δp_t = dt / 2 * (v_t u_t + v_t+1 u_t+1)
        v_t u_t + v_t+1 u_t+1 = 2 * Δp_t / dt
    => Solve v_t, t=0, ..., N by least squares

    This function is shared by the accel and jerk curvature action spaces.

    Args:
        dxy: (..., N, 2) p_t+1 - p_t for t=0, ..., N
        theta: (..., N+1)
        dt: float, the time step
        v_lambda: float, the lambda for the velocity smoothing term
        v_ridge: float, the ridge for the velocity regularization term

    Returns:
        v: (..., N+1) the estimated velocity from 0 to N
    """
    # 中文函数注释：
    # 由位移增量 dxy 和朝向角 theta 反解速度序列 v（无需预先给定 v0）。
    # 基于梯形积分关系：Δp_t = (dt/2) * (v_t*u_t + v_{t+1}*u_{t+1})，
    #   其中 u_t = [cos(theta_t), sin(theta_t)]。
    # 整理得 v_t*u_t + v_{t+1}*u_{t+1} = 2*Δp_t/dt，构成关于 v 的线性方程组，
    # 通过最小二乘 + 3 阶 Tikhonov 平滑求解（不固定 v0，整体求解所有速度）。
    # 该函数被加速度动作空间和 jerk 曲率动作空间共享使用。
    # 参数说明：
    #   dxy (torch.Tensor): 相邻位置差 p_{t+1}-p_t，形状 (..., N, 2)。
    #   theta (torch.Tensor): 朝向角序列，形状 (..., N+1)。
    #   dt (float): 时间步长。
    #   v_lambda (float): 速度平滑项权重。
    #   v_ridge (float): 速度岭回归正则系数。
    # 返回值：
    #   v (torch.Tensor): 估计的速度序列，形状 (..., N+1)。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 解析前导 batch 形状 lead、序列长度 N 和 xy 维度（=2）
    *lead, N, _ = dxy.shape
    # 取出设备和数据类型
    device, dtype = dxy.device, dxy.dtype
    # 计算右端项 g = 2/dt * dxy，形状 (..., N, 2)
    g = 2 / dt * dxy  # (..., N, 2)

    # 数据项权重 w，全 1（所有时刻同等重要），形状 (..., N)
    w = torch.ones_like(dxy[..., 0])

    # solve the normal equation
    # (A^TA + D^TD + ridge * I) x = A^T b
    # 中文注释：求解法方程 (A^T A + D^T D + ridge*I) x = A^T b
    # 构造数据项矩阵 A_data，形状 (*lead, 2N, N+1)
    # 每个时刻 t 对应两行（cos 行和 sin 行），对应 v_t 和 v_{t+1} 两列
    A_data = torch.zeros(*lead, 2 * N, N + 1, dtype=dtype, device=device)
    # 右端项 b_data：将 g 展平最后一维 (..., N, 2) -> (..., 2N)
    b_data = g.flatten(start_dim=-2)
    # 预计算 cos(theta) 和 sin(theta)
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    # cos 行索引：0, 2, 4, ..., 2N-2
    cos_rows = 2 * torch.arange(N, device=device)
    # sin 行索引：1, 3, 5, ..., 2N-1
    sin_rows = 2 * torch.arange(N, device=device) + 1
    # 列索引：0, 1, ..., N-1
    cols = torch.arange(N, device=device)
    # 填充 cos 行的第 t 列为 cos(theta_t)
    A_data[..., cos_rows, cols] = cos_theta[..., :-1]
    # 填充 cos 行的第 t+1 列为 cos(theta_{t+1})
    A_data[..., cos_rows, cols + 1] = cos_theta[..., 1:]
    # 填充 sin 行的第 t 列为 sin(theta_t)
    A_data[..., sin_rows, cols] = sin_theta[..., :-1]
    # 填充 sin 行的第 t+1 列为 sin(theta_{t+1})
    A_data[..., sin_rows, cols + 1] = sin_theta[..., 1:]
    # 加权数据矩阵 A_w：将权重 w 在 xy 维重复一次（每个时刻两行），再扩展列维
    Aw_data = A_data * torch.repeat_interleave(w, 2, dim=-1).unsqueeze(-1)
    # 在禁用 cuda 自动混合精度的上下文中计算
    with torch.amp.autocast(device_type="cuda", enabled=False):
        # 计算 A^T A，形状 (*lead, N+1, N+1)
        ATA = einops.einsum(Aw_data, A_data, "... i j, ... i k -> ... j k")
        # 计算右端项 rhs = A^T b，形状 (*lead, N+1)
        rhs = einops.einsum(Aw_data, b_data, "... i j, ... i -> ... j")

    # The dim is N + 1 because we have x_init as the first element
    # NOTE: for Tikhonov regularization
    # 1st order means we want small acceleration
    # 2nd order means we want small jerk
    # 3rd order means we want small difference between jerk
    # We use 3rd order here as we do not want to penalize the jerk itself directly but only
    # smoothness of the jerk.
    # 中文注释：Tikhonov 正则化阶数含义：
    #   1 阶：惩罚加速度（速度差分）本身，使其小。
    #   2 阶：惩罚 jerk（速度二阶差分）本身，使其小。
    #   3 阶：惩罚 jerk 的差分（速度三阶差分），只要求 jerk 平滑。
    # 此处用 3 阶，因为我们不希望直接压制 jerk 大小，只希望 jerk 平滑。
    # 构造平滑矩阵 DTD，维度 N+1（速度序列长度）
    DTD = construct_DTD(
        N + 1,
        lead,
        device=device,
        dtype=dtype,
        w_smooth1=None,
        w_smooth2=None,
        w_smooth3=1.0,
        lam=v_lambda,
        dt=dt,
    )

    # 岭回归正则项 ridge*I，形状 (*lead, N+1, N+1)
    ridge_term = v_ridge * torch.eye(N + 1, dtype=dtype, device=device).expand(*lead, N + 1, N + 1)
    # strip off the x_init term
    # 中文注释：左端矩阵 lhs = A^T A + D^T D + ridge*I（此处不剥离 v0，整体求解所有速度）
    lhs = ATA + DTD + ridge_term

    # Cholesky 分解
    L = torch.linalg.cholesky(lhs)
    # 求解线性方程组并压缩最后一维，得到速度序列 y，形状 (..., N+1)
    y = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)  # (..., N+1)

    # 返回速度序列
    return y  # (..., N+1)


@torch.no_grad()
@torch.amp.autocast(device_type="cuda", enabled=False)
@torch._dynamo.disable()
def dxy_theta_to_v(
    dxy: torch.Tensor,
    theta: torch.Tensor,
    v0: torch.Tensor,
    dt: float = 1.0,
    v_lambda: float = 1e-4,
    v_ridge: float = 1e-4,
) -> torch.Tensor:
    """Given the dxy and theta, compute the velocity.
    The velocity is defined by the trapezoidal integration:

    define:
        u_t = [cos theta_t, sin theta_t]
        Δp_t = p_t+1 - p_t
    We have:
        Δp_t = dt / 2 * (v_t u_t + v_t+1 u_t+1)
        v_t u_t + v_t+1 u_t+1 = 2 * Δp_t / dt
    => Solve v_t, t=1, ..., N by least squares
    Args:
        dxy: (..., N, 2) p_t+1 - p_t for t=0, ..., N
        theta: (..., N+1)
        v0: (...,)

    Returns:
        v: (..., N+1) the estimated velocity from 0 to N
    """
    # 中文函数注释：
    # 由位移增量 dxy、朝向角 theta 和初始速度 v0 反解速度序列 v。
    # 与 dxy_theta_to_v_without_v0 类似，但将 v0 视为已知常数，
    # 仅对 v_1..v_N 求解（v_0 = v0 固定）。
    # 基于梯形积分关系：Δp_t = (dt/2)*(v_t*u_t + v_{t+1}*u_{t+1})，u=[cos,sin]。
    # 参数说明：
    #   dxy (torch.Tensor): 相邻位置差，形状 (..., N, 2)。
    #   theta (torch.Tensor): 朝向角序列，形状 (..., N+1)。
    #   v0 (torch.Tensor): 初始速度，形状 (...,)（每个 batch 一个标量）。
    #   dt (float): 时间步长。
    #   v_lambda (float): 速度平滑项权重。
    #   v_ridge (float): 速度岭回归正则系数。
    # 返回值：
    #   v (torch.Tensor): 估计的速度序列，形状 (..., N+1)（首项为 v0）。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 解析前导 batch 形状 lead、序列长度 N 和 xy 维度
    *lead, N, _ = dxy.shape
    # 取出设备和数据类型
    device, dtype = dxy.device, dxy.dtype
    # 计算右端项 g = 2/dt * dxy，形状 (..., N, 2)
    g = 2 / dt * dxy  # (..., N, 2)

    # 数据项权重 w，全 1，形状 (..., N)
    w = torch.ones_like(dxy[..., 0])

    # solve the normal equation
    # (A^TA + D^TD + ridge * I) x = A^T b
    # 中文注释：求解法方程
    # 构造数据项矩阵 A_data，形状 (*lead, 2N, N+1)
    A_data = torch.zeros(*lead, 2 * N, N + 1, dtype=dtype, device=device)
    # 右端项 b_data：将 g 展平最后一维，形状 (..., 2N)
    b_data = g.flatten(start_dim=-2)
    # 预计算 cos(theta) 和 sin(theta)
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    # cos 行索引：0, 2, 4, ..., 2N-2
    cos_rows = 2 * torch.arange(N, device=device)
    # sin 行索引：1, 3, 5, ..., 2N-1
    sin_rows = 2 * torch.arange(N, device=device) + 1
    # 列索引：0, 1, ..., N-1
    cols = torch.arange(N, device=device)
    # 填充 cos 行的第 t 列
    A_data[..., cos_rows, cols] = cos_theta[..., :-1]
    # 填充 cos 行的第 t+1 列
    A_data[..., cos_rows, cols + 1] = cos_theta[..., 1:]
    # 填充 sin 行的第 t 列
    A_data[..., sin_rows, cols] = sin_theta[..., :-1]
    # 填充 sin 行的第 t+1 列
    A_data[..., sin_rows, cols + 1] = sin_theta[..., 1:]
    # 加权数据矩阵 A_w
    Aw_data = A_data * torch.repeat_interleave(w, 2, dim=-1).unsqueeze(-1)
    # 在禁用 cuda 自动混合精度的上下文中计算
    with torch.amp.autocast(device_type="cuda", enabled=False):
        # 计算 A^T A，形状 (*lead, N+1, N+1)
        ATA = einops.einsum(Aw_data, A_data, "... i j, ... i k -> ... j k")
        # rhs is A^T w_data b, but we need to include the x_init terms into the rhs as it is a
        # constant.
        # 中文注释：右端项 rhs = A^T b，但需将 v0（常数）的影响并入右端
        # 因此只用 A_w 的第 1..N 列（去掉第 0 列对应 v0）参与计算
        rhs = einops.einsum(Aw_data[..., :, 1:], b_data, "... i j, ... i -> ... j")
    # 从 rhs 中减去 v0 对应列的耦合项：ATA[1:, 0] * v0
    rhs -= ATA[..., 1:, 0] * v0.unsqueeze(-1)

    # The dim is N + 1 because we have x_init as the first element
    # NOTE: for Tikhonov regularization
    # 1st order means we want small acceleration
    # 2nd order means we want small jerk
    # 3rd order means we want small difference between jerk
    # We use 3rd order here as we do not want to penalize the jerk itself directly but only
    # smoothness of the jerk.
    # 中文注释：Tikhonov 正则化阶数含义：
    #   1 阶：惩罚加速度本身。2 阶：惩罚 jerk 本身。3 阶：惩罚 jerk 的差分。
    # 此处用 3 阶，仅要求 jerk 平滑。
    # 构造平滑矩阵 DTD，维度 N+1（速度序列长度，含 v0 行列）
    DTD = construct_DTD(
        N + 1,
        lead,
        device=device,
        dtype=dtype,
        w_smooth1=None,
        w_smooth2=None,
        w_smooth3=1.0,
        lam=v_lambda,
        dt=dt,
    )
    # 从 rhs 中减去 v0 对应的平滑耦合项：DTD[1:, 0] * v0
    rhs -= DTD[..., 1:, 0] * v0.unsqueeze(-1)

    # 岭回归正则项 ridge*I，形状 (*lead, N, N)（注意此处为 N，因剥离了 v0）
    ridge_term = v_ridge * torch.eye(N, dtype=dtype, device=device).expand(*lead, N, N)
    # strip off the x_init term
    # 中文注释：从 ATA 和 DTD 中剥离 v0 对应的行列，得到左端矩阵 lhs，形状 (*lead, N, N)
    lhs = ATA[..., 1:, 1:] + DTD[..., 1:, 1:] + ridge_term

    # Cholesky 分解
    L = torch.linalg.cholesky(lhs)
    # 求解线性方程组并压缩最后一维，得到 v_1..v_N，形状 (..., N)
    y = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)  # (..., N)

    # 拼接固定的 v0 与求解得到的 v_1..v_N，得到完整速度序列，形状 (..., N+1)
    return torch.cat([v0.unsqueeze(-1), y], dim=-1)  # (..., N+1)


@torch.no_grad()
@torch.amp.autocast(device_type="cuda", enabled=False)
@torch._dynamo.disable()
def theta_smooth(
    traj_future_rot: torch.Tensor,
    dt: float = 1.0,
    theta_lambda: float = 1e-4,
    theta_ridge: float = 1e-4,
) -> torch.Tensor:
    """Smooth the heading of the trajectory.

    Args:
        traj_future_rot: (..., T, 3, 3)
    """
    # 中文函数注释：
    # 对轨迹的朝向角（heading/yaw）序列进行平滑。
    # 流程：从旋转矩阵提取 yaw -> 解卷绕 -> 以 0 为初始值进行带 3 阶 Tikhonov 平滑的最小二乘拟合。
    # 参数说明：
    #   traj_future_rot (torch.Tensor): 未来轨迹旋转矩阵，形状 (..., T, 3, 3)。
    #   dt (float): 时间步长。
    #   theta_lambda (float): 朝向角平滑项权重。
    #   theta_ridge (float): 朝向角岭回归正则系数。
    # 返回值：
    #   torch.Tensor: 平滑后的朝向角序列，形状 (..., T+1)（含初始 theta_0=0）。
    # 装饰器说明：禁用梯度、cuda 自动混合精度、torch.compile 编译。

    # 从旋转矩阵提取偏航角 theta，形状 (..., T)
    theta = so3_to_yaw_torch(traj_future_rot)
    # 对偏航角进行解卷绕，确保相邻差在 (-pi, pi]
    theta = unwrap_angle(theta)
    # 初始朝向角 theta_0 设为 0（参考系中 t0 朝向为 0），形状 (...,)
    theta_init = torch.zeros_like(theta[..., 0])
    # 调用 solve_single_constraint 求解带初始约束 + 3 阶平滑的最小二乘问题
    #   - x_init=0（初始朝向为 0）
    #   - x_target=theta（参考朝向）
    #   - w_smooth3=1.0（启用 3 阶平滑，使 jerk 平滑）
    return solve_single_constraint(
        x_init=theta_init,
        x_target=theta,
        w_smooth1=None,
        w_smooth2=None,
        w_smooth3=1.0,
        dt=dt,
        lam=theta_lambda,
        ridge=theta_ridge,
    )
