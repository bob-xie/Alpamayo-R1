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

# 文件级注释：
# 本文件实现了基于增量(delta)的轨迹 tokenizer。
# 主要包含以下组件：
#   1. DeltaTrajectoryTokenizer: 增量轨迹 tokenizer 类。
#      将连续轨迹(xyz 位置和可选的 yaw 旋转)编码为离散 token，以及将 token 解码回轨迹。
#      编码方式: 计算相邻路点之间的增量(差分)，归一化后量化到 [0, num_bins-1] 的整数 token。
#      解码方式: 将 token 反归一化为增量，再通过累加(cumsum)还原为绝对位置。
#   2. get_yaw_rotation_matrices: 通过多项式拟合计算轨迹各点的 yaw 旋转矩阵。
#      对 x(t) 和 y(t) 分别拟合多项式，求导得到切向方向，从而得到 yaw 角。

import einops
import numpy as np
import torch


class DeltaTrajectoryTokenizer:
    """Delta trajectory tokenizers.

    增量轨迹 tokenizer。

    将轨迹编码为离散 token:
        - 计算相邻路点之间的位置增量(差分)。
        - 将增量归一化到 [0, 1]，再量化到 [0, num_bins-1]。
        - 可选地编码 yaw 角增量(若 predict_yaw=True)。

    解码时执行逆操作:
        - 将 token 反归一化为增量。
        - 通过 cumsum 累加还原绝对位置。
        - 可选地还原 yaw 旋转矩阵。

    属性:
        ego_xyz_min (tuple[float, float, float]): xyz 增量的最小值。
        ego_xyz_max (tuple[float, float, float]): xyz 增量的最大值。
        num_bins (int): 量化桶数(词表大小)。
        _predict_yaw (bool): 是否编码 yaw 角增量。
        ego_yaw_min (float): yaw 增量的最小值。
        ego_yaw_max (float): yaw 增量的最大值。
    """

    def __init__(
        self,
        ego_xyz_min: tuple[float, float, float] = (-4, -4, -10),
        ego_xyz_max: tuple[float, float, float] = (4, 4, 10),
        ego_yaw_min: float = -np.pi,
        ego_yaw_max: float = np.pi,
        num_bins: int = 1000,
        predict_yaw: bool = False,
        load_weights: bool = False,
    ):
        """Initializes the tokenizer.

        初始化增量轨迹 tokenizer。

        Args:
            ego_xyz_min (tuple[float, float, float]): xyz 增量的最小值，用于归一化。默认 (-4, -4, -10)。
            ego_xyz_max (tuple[float, float, float]): xyz 增量的最大值，用于归一化。默认 (4, 4, 10)。
            ego_yaw_min (float): yaw 增量的最小值。默认 -pi。
            ego_yaw_max (float): yaw 增量的最大值。默认 pi。
            num_bins (int): 量化桶数(即词表大小)。默认 1000。
            predict_yaw (bool): 是否编码 yaw 角增量。默认 False。
            load_weights (bool): 是否加载权重(本 tokenizer 无可训练权重，参数仅用于接口兼容)。默认 False。
        """
        self.ego_xyz_min = ego_xyz_min  # xyz 增量下界
        self.ego_xyz_max = ego_xyz_max  # xyz 增量上界
        self.num_bins = num_bins  # 量化桶数
        self._predict_yaw = predict_yaw  # 是否编码 yaw
        self.ego_yaw_min = ego_yaw_min  # yaw 增量下界
        self.ego_yaw_max = ego_yaw_max  # yaw 增量上界

    @property
    def vocab_size(self) -> int:
        """Tokens are integers from the set {0, 1, ..., vocab_size - 1}"""
        # 词表大小等于量化桶数，token 取值为 {0, 1, ..., num_bins-1}
        return self.num_bins

    def encode(
        self,
        hist_xyz: torch.Tensor,
        hist_rot: torch.Tensor,
        fut_xyz: torch.Tensor,
        fut_rot: torch.Tensor,
        hist_tstamp: torch.Tensor | None = None,
        fut_tstamp: torch.Tensor | None = None,
    ) -> torch.LongTensor:
        """Encodes the trajectories as discrete tokens. The model conditions on the historical
        waypoints to tokenize the future waypoints. Trajectories can be provided in any coordinate
        frame. Timestamps can be provided with any time-origin.

        将轨迹编码为离散 token。
        模型以历史路点为条件对未来路点进行 token 化。
        轨迹可以是任意坐标系，时间戳可以是任意时间原点。

        编码流程:
            1. 计算未来轨迹相邻路点的位置增量(差分)。
            2. 将增量归一化到 [0, 1]，再量化到 [0, num_bins-1]。
            3. 若 predict_yaw=True，同样处理 yaw 角增量并拼接。

        Args:
            hist_xyz (torch.Tensor): 历史位置 XYZ，形状 (B, Th, 3)。
            hist_rot (torch.Tensor): 历史旋转矩阵，形状 (B, Th, 3, 3)。
            fut_xyz (torch.Tensor): 未来位置 XYZ，形状 (B, Tf, 3)。
            fut_rot (torch.Tensor): 未来旋转矩阵，形状 (B, Tf, 3, 3)。
            hist_tstamp (torch.Tensor): 历史时间戳，形状 (B, Th)。
            fut_tstamp (torch.Tensor): 未来时间戳，形状 (B, Tf)。

        Returns:
            torch.LongTensor: token 索引，形状 (B, num_tokens_per_trajectory)。
        """
        # 删除未使用的参数(接口兼容)
        del hist_xyz, hist_rot, hist_tstamp, fut_tstamp
        # 在时间维前补零，再差分，得到相邻路点的增量
        # pad: (B, Tf, 3) -> (B, Tf+1, 3)，第 0 行为 0
        xyz = torch.nn.functional.pad(fut_xyz, [0, 0, 1, 0, 0, 0])
        # 差分: xyz[:, 1:] - xyz[:, :-1]，形状 (B, Tf, 3)，即每个路点相对前一个的增量
        xyz = xyz[:, 1:] - xyz[:, :-1]
        # 将 ego_xyz_max/min 转为张量
        ego_xyz_max = torch.tensor(self.ego_xyz_max, dtype=xyz.dtype, device=xyz.device)
        ego_xyz_min = torch.tensor(self.ego_xyz_min, dtype=xyz.dtype, device=xyz.device)
        # 归一化到 [0, 1]: (x - min) / (max - min)
        xyz = (xyz - ego_xyz_min) / (ego_xyz_max - ego_xyz_min)
        # 量化到 [0, num_bins-1]: 缩放后四舍五入再转 long
        xyz = (xyz * (self.num_bins - 1)).round().long()
        # 裁剪到合法范围，防止数值溢出
        xyz = xyz.clamp(0, self.num_bins - 1)
        # 若不预测 yaw，直接将 (B, Tf, 3) 展平为 (B, Tf*3)
        if not self._predict_yaw:
            return einops.rearrange(xyz, "b n m -> b (n m)")
        # Extract yaw angles from rotation matrices
        # 从旋转矩阵提取 yaw 角: atan2(R[0,1], R[0,0])
        yaw = torch.atan2(fut_rot[..., 0, 1], fut_rot[..., 0, 0])

        # Calculate delta yaw
        # 计算 yaw 增量: 同样在时间维前补零再差分
        yaw_padded = torch.nn.functional.pad(yaw, [1, 0, 0, 0])
        delta_yaw = yaw_padded[:, 1:] - yaw_padded[:, :-1]

        # Normalize delta yaw to [-pi, pi]
        # 将 yaw 增量归一化到 [-pi, pi]，处理跨越 ±pi 的不连续
        delta_yaw = torch.atan2(torch.sin(delta_yaw), torch.cos(delta_yaw))

        # Scale and quantize delta yaw
        # 归一化 yaw 增量到 [0, 1] 再量化到 [0, num_bins-1]
        delta_yaw = (delta_yaw - self.ego_yaw_min) / (self.ego_yaw_max - self.ego_yaw_min)
        delta_yaw = (delta_yaw * (self.num_bins - 1)).round().long()
        delta_yaw = delta_yaw.clamp(0, self.num_bins - 1)

        # 将 xyz 增量与 yaw 增量在最后一维拼接，形状 (B, Tf, 4)
        xyzw = torch.cat([xyz, delta_yaw.unsqueeze(-1)], dim=-1)  # Shape: (B, Tf, 4)
        # 展平为 (B, Tf*4)
        return einops.rearrange(xyzw, "b n m -> b (n m)")

    def decode(
        self,
        hist_xyz: torch.Tensor,
        hist_rot: torch.Tensor,
        tokens: torch.LongTensor,
        hist_tstamp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Decodes the given tokens into future trajectories. The future trajectory is returned in
        the same coordinate frame as the historical trajectory. Timestamps can be provided with any
        time-origin.

        将给定的 token 解码为未来轨迹。
        未来轨迹返回到与历史轨迹相同的坐标系，时间戳可以是任意时间原点。

        解码流程(encode 的逆操作):
            1. 将 token reshape 回 (B, Tf, m)，m=3 或 4。
            2. 反归一化 xyz 增量: token/(num_bins-1) * (max-min) + min。
            3. cumsum 累加还原绝对位置。
            4. 若 predict_yaw=True，反归一化 yaw 增量并 cumsum，再转为旋转矩阵。
            5. 若 predict_yaw=False，通过多项式拟合从轨迹计算 yaw 旋转矩阵。

        Args:
            hist_xyz (torch.Tensor): 历史位置 XYZ，形状 (B, Th, 3)。
            hist_rot (torch.Tensor): 历史旋转矩阵，形状 (B, Th, 3, 3)。
            tokens (torch.LongTensor): token 索引，形状 (B, num_tokens_per_trajectory)。
            hist_tstamp (torch.Tensor): 历史时间戳，形状 (B, Th)。

        Returns:
            fut_xyz (torch.Tensor): 未来位置 XYZ，形状 (B, Tf, 3)。
            fut_rot (torch.Tensor): 未来旋转矩阵，形状 (B, Tf, 3, 3)。
            fut_tstamp (torch.Tensor | None): 未来时间戳，本实现返回 None。
        """
        # 删除未使用参数
        del hist_tstamp
        # m=4(含 yaw) 或 3(不含 yaw)
        m = 4 if self._predict_yaw else 3
        # 将 token reshape 回 (B, Tf, m)
        xyzw = einops.rearrange(tokens, "b (n m) -> b n m", m=m).to(hist_xyz.dtype)
        # 取前 3 维作为 xyz 增量
        xyz = xyzw[..., :3]
        # 反归一化: token / (num_bins-1) 得到 [0,1]，再 * (max-min) + min
        xyz = xyz / (self.num_bins - 1)
        ego_xyz_max = torch.tensor(self.ego_xyz_max, dtype=xyz.dtype, device=xyz.device)
        ego_xyz_min = torch.tensor(self.ego_xyz_min, dtype=xyz.dtype, device=xyz.device)
        xyz = xyz * (ego_xyz_max - ego_xyz_min) + ego_xyz_min
        # cumsum 累加还原绝对位置(因为编码时是增量)
        fut_xyz = torch.cumsum(xyz, dim=1)
        # 若不预测 yaw，通过多项式拟合从轨迹计算旋转矩阵
        if not self._predict_yaw:
            # 转为 numpy 在 CPU 上计算
            xyz_cpu = fut_xyz.cpu().numpy().astype(float)
            # 调用 get_yaw_rotation_matrices 拟合 yaw
            fut_rot = get_yaw_rotation_matrices(xyz_cpu)
            # 转回 tensor
            fut_rot = torch.tensor(fut_rot, device=fut_xyz.device, dtype=fut_xyz.dtype)
            return fut_xyz, fut_rot, None
        # 若预测了 yaw，从 token 还原 yaw
        yaw_tokens = xyzw[..., 3]
        # 反归一化 yaw 增量到 [yaw_min, yaw_max]
        yaw = yaw_tokens.float() / (self.num_bins - 1)
        yaw = yaw * (self.ego_yaw_max - self.ego_yaw_min) + self.ego_yaw_min
        # cumsum 累加还原绝对 yaw
        yaw = torch.cumsum(yaw, dim=1)

        # Convert yaw angles to rotation matrices
        # 将 yaw 角转为 3x3 旋转矩阵(绕 z 轴旋转)
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        zeros = torch.zeros_like(cos_yaw)
        ones = torch.ones_like(cos_yaw)

        # 构建 (B, Tf, 3, 3) 的旋转矩阵
        fut_rot = torch.stack(
            [
                torch.stack([cos_yaw, -sin_yaw, zeros], dim=-1),  # 第一行
                torch.stack([sin_yaw, cos_yaw, zeros], dim=-1),  # 第二行
                torch.stack([zeros, zeros, ones], dim=-1),  # 第三行
            ],
            dim=-2,
        ).to(device=hist_rot.device, dtype=hist_rot.dtype)
        return fut_xyz, fut_rot, None


def get_yaw_rotation_matrices(trajectory, window_size=10, poly_order=3):
    """Calculate yaw rotation matrices using polynomial fitting for both x(t) and y(t)

    通过多项式拟合计算轨迹各点的 yaw 旋转矩阵。
    对 x(t) 和 y(t) 分别拟合多项式，求导得到切向方向(dx, dy)，
    再由 atan2(dy, dx) 得到 yaw 角，最后构建绕 z 轴的旋转矩阵。

    Args:
        trajectory (np.array): 轨迹坐标，形状 (B, N, 3)，包含 x, y, z。
        window_size (int): 多项式拟合的窗口大小。默认 10。
        poly_order (int): 多项式阶数。默认 3。

    Returns:
        rotation_matrices (np.array): 各点的旋转矩阵，形状 (B, N, 3, 3)。
    """
    B, N = trajectory.shape[:2]  # batch 和 路点数
    rotation_matrices = []  # 存放所有 batch 的旋转矩阵

    for b in range(B):
        traj_batch = trajectory[b]  # (N, 3) 当前 batch 的轨迹
        batch_matrices = []  # 当前 batch 各点的旋转矩阵
        batch_yaws = []  # 当前 batch 各点的 yaw 角

        for i in range(N):
            # Get window indices with padding for edges
            # 获取窗口索引，边缘处做 padding
            start_idx = max(0, i - window_size // 2)
            end_idx = min(N, start_idx + window_size)

            # Adjust window if at edges
            # 边缘处调整窗口，确保窗口大小为 window_size
            if end_idx - start_idx < window_size:
                start_idx = max(0, end_idx - window_size)

            # Get points in window
            # 取窗口内的点
            window_points = traj_batch[start_idx:end_idx]

            # Use time parameter t
            # 时间参数 t: 0, 1, 2, ...
            t = np.arange(len(window_points))

            # Fit polynomials to both x(t) and y(t)
            # 对 x(t) 和 y(t) 分别拟合多项式
            x_coeffs = np.polyfit(t, window_points[:, 0], poly_order)
            y_coeffs = np.polyfit(t, window_points[:, 1], poly_order)

            # Calculate derivatives at center point
            # 计算中心点处的导数(切向方向)
            center_t = min(i - start_idx, window_size - 1)
            x_deriv = np.polyder(x_coeffs)  # x 的导数系数
            y_deriv = np.polyder(y_coeffs)  # y 的导数系数

            # 在 center_t 处求导数值
            dx = np.polyval(x_deriv, center_t)
            dy = np.polyval(y_deriv, center_t)

            # Calculate yaw angle from dx, dy
            # 由切向方向 (dx, dy) 计算 yaw 角
            yaw = np.arctan2(dy, dx)
            batch_yaws.append(yaw)

            # Create 3x3 rotation matrix for yaw
            # 构建 yaw 绕 z 轴的 3x3 旋转矩阵
            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
            rotation_matrix = np.array([[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]])

            batch_matrices.append(rotation_matrix)

        rotation_matrices.append(batch_matrices)

    # 转为 numpy 数组，形状 (B, N, 3, 3)
    return np.array(rotation_matrices)
