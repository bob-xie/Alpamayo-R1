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
# 本文件实现了 DiscreteTrajectoryTokenizer（离散轨迹分词器）。
# 主要作用：将连续的轨迹数据通过「动作空间」映射后，再离散化为整数 token 序列，
# 从而支持离散动作空间场景下的训练（例如基于 Transformer 的自回归轨迹生成）。
# 核心流程：
#   - encode（编码）：轨迹 -> 动作空间动作 -> 归一化 -> 分箱量化 -> token 序列。
#   - decode（解码）：token 序列 -> 反归一化 -> 动作 -> 轨迹。
# 通过均匀分箱（uniform binning）将每个连续动作维度离散化为 [0, num_bins-1] 的整数。

# 导入类型工具：Any 用于表示任意类型
from typing import Any

# 导入 Hydra 工具：hyu.instantiate 可根据配置字典动态实例化对象
import hydra.utils as hyu
# 导入 PyTorch 核心库
import torch

# 从 action_space 模块导入抽象基类 ActionSpace，用于类型注解
from alpamayo_r1.action_space.action_space import ActionSpace


class DiscreteTrajectoryTokenizer:
    """Discrete trajectory tokenizer."""

    # 中文类级注释：
    # 离散轨迹分词器。
    # 该类不继承自 ActionSpace，而是持有一个 ActionSpace 实例（通过 Hydra 配置实例化），
    # 在其之上封装「连续动作 -> 离散 token」的量化与反量化逻辑。
    # 主要成员：
    #   - action_space (ActionSpace): 内部持有的连续动作空间实例。
    #   - dims_min / dims_max (list[float]): 各动作维度的取值上下限，用于归一化。
    #   - num_bins (int): 每个动作维度的离散分箱数（即词表大小）。
    # 主要方法：
    #   - vocab_size: 属性，返回词表大小（= num_bins）。
    #   - encode: 将轨迹编码为离散 token 序列。
    #   - decode: 将离散 token 序列解码为轨迹。

    def __init__(
        self,
        action_space_cfg: dict[str, Any],
        dims_min: list[float],
        dims_max: list[float],
        num_bins: int,
        **kwargs: Any,
    ) -> None:
        """Initializes the tokenizer."""
        # 中文方法注释：
        # 构造函数：初始化离散轨迹分词器。
        # 参数说明：
        #   action_space_cfg (dict[str, Any]): Hydra 风格的动作空间配置字典，
        #       用于动态实例化底层连续动作空间（如 UnicycleAccelCurvatureActionSpace）。
        #   dims_min (list[float]): 每个动作维度的最小值列表，长度需等于动作空间最后一维大小。
        #   dims_max (list[float]): 每个动作维度的最大值列表，长度需等于动作空间最后一维大小。
        #   num_bins (int): 每个动作维度的离散分箱数，也即词表大小。
        #   **kwargs (Any): 额外关键字参数（当前实现未使用，保留以兼容配置）。
        # 返回值：无（None）。

        # 通过 Hydra 的 instantiate 根据 action_space_cfg 动态构建动作空间实例
        # 该实例负责连续轨迹 <-> 连续动作 的转换
        self.action_space: ActionSpace = hyu.instantiate(action_space_cfg)
        # 断言校验：dims_min 和 dims_max 的长度必须与动作空间最后一维的维度数一致
        # get_action_space_dims()[-1] 取动作空间最后一个维度的大小（例如独轮车模型中为 2）
        assert len(dims_min) == len(dims_max) == self.action_space.get_action_space_dims()[-1]
        # 保存各动作维度的最小值列表，用于后续归一化
        self.dims_min = dims_min
        # 保存各动作维度的最大值列表，用于后续归一化
        self.dims_max = dims_max
        # 保存离散分箱数（词表大小）
        self.num_bins = num_bins

    @property
    def vocab_size(self) -> int:
        """Tokens are integers from the set {0, 1, ..., vocab_size - 1}"""
        # 中文方法注释：
        # 只读属性：返回词表大小。
        # token 取值范围为整数集合 {0, 1, ..., vocab_size - 1}，即共 num_bins 个离散值。
        # 返回值：
        #   int: 词表大小，等于 num_bins。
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
        """Encodes the trajectories as discrete tokens.

        We assume the the future tstamp is consistent with the future trajectory.

        Args:
            hist_xyz: The history xyz coordinates.
            hist_rot: The history rotation matrices.
            fut_xyz: The future xyz coordinates.
            fut_rot: The future rotation matrices.
            hist_tstamp: The history timestamps.
            fut_tstamp: The future timestamps.

        Returns:
            tokens: The encoded tokens. Shape: (B, num_tokens_per_trajectory).
        """
        # 中文方法注释：
        # 将轨迹编码为离散 token 序列。
        # 编码流程：轨迹 -> 连续动作 -> 归一化到 [0,1] -> 量化到 [0, num_bins-1] -> 展平为 token 序列。
        # 假设：fut_tstamp 与 fut_xyz 在时间维度上一致（当前实现未直接使用时间戳）。
        # 参数说明：
        #   hist_xyz (torch.Tensor): 历史轨迹位置坐标，形状 (B, T_hist, 3)。
        #   hist_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (B, T_hist, 3, 3)。
        #   fut_xyz (torch.Tensor): 未来轨迹位置坐标，形状 (B, T_fut, 3)。
        #   fut_rot (torch.Tensor): 未来轨迹旋转矩阵，形状 (B, T_fut, 3, 3)。
        #   hist_tstamp (torch.Tensor | None): 历史时间戳（当前实现未使用）。
        #   fut_tstamp (torch.Tensor | None): 未来时间戳（当前实现未使用）。
        # 返回值：
        #   torch.LongTensor: 编码得到的 token 序列，形状 (B, num_tokens_per_trajectory)，
        #       其中 num_tokens_per_trajectory = T_fut * action_dim（每个未来时刻对应若干动作维度）。

        # 获取 batch 大小，取自未来轨迹位置张量的第 0 维
        batch_size = fut_xyz.shape[0]
        # 调用动作空间的 traj_to_action，将轨迹转换为连续动作张量
        # action 形状为 (B, T_fut, action_dim)，例如独轮车模型为 (B, T_fut, 2)
        action = self.action_space.traj_to_action(hist_xyz, hist_rot, fut_xyz, fut_rot)
        # 将 dims_min 列表转换为张量，放置在与 action 相同的设备和数据类型上
        dims_min = torch.tensor(self.dims_min, device=action.device, dtype=action.dtype)
        # 将 dims_max 列表转换为张量，放置在与 action 相同的设备和数据类型上
        dims_max = torch.tensor(self.dims_max, device=action.device, dtype=action.dtype)
        # 归一化：将 action 从 [dims_min, dims_max] 线性映射到 [0, 1]
        # 表达式拆解：(action - dims_min) 平移使下界归零，再除以 (dims_max - dims_min) 缩放到 [0,1]
        action = (action - dims_min) / (dims_max - dims_min)
        # 量化：将 [0,1] 的浮点值乘以 (num_bins - 1) 后四舍五入，再转为长整型
        # 乘以 (num_bins - 1) 是因为 token 取值范围为 [0, num_bins - 1] 共 num_bins 个整数
        action = (action * (self.num_bins - 1)).round().long()
        # 截断钳制：防止数值溢出（归一化后超出 [0,1] 的情况），将 token 限制在 [0, num_bins - 1]
        action = action.clamp(0, self.num_bins - 1)
        # 将动作张量展平为 token 序列：(B, T_fut, action_dim) -> (B, T_fut * action_dim)
        return action.reshape(batch_size, -1)

    def decode(
        self,
        hist_xyz: torch.Tensor,
        hist_rot: torch.Tensor,
        tokens: torch.LongTensor,
        hist_tstamp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Decodes the given tokens into future trajectories.

        We assume the the future tstamp is consistent with the future trajectory.

        Args:
            hist_xyz: The history xyz coordinates.
            hist_rot: The history rotation matrices.
            tokens: The tokens to decode.
            hist_tstamp: The history timestamps.

        Returns:
            fut_xyz: The decoded future xyz coordinates.
            fut_rot: The decoded future rotation matrices.
            None: The future timestamps are not decoded.
        """
        # 中文方法注释：
        # 将离散 token 序列解码为未来轨迹。
        # 解码流程：token 序列 -> 重塑为动作形状 -> 反量化为 [0,1] -> 反归一化为连续动作 -> 轨迹。
        # 这是 encode 的逆过程。注意：本方法不还原未来时间戳（返回 None）。
        # 参数说明：
        #   hist_xyz (torch.Tensor): 历史轨迹位置坐标，形状 (B, T_hist, 3)。
        #   hist_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (B, T_hist, 3, 3)。
        #   tokens (torch.LongTensor): 待解码的 token 序列，形状 (B, num_tokens_per_trajectory)。
        #   hist_tstamp (torch.Tensor | None): 历史时间戳（当前实现未使用）。
        # 返回值：
        #   tuple[torch.Tensor, torch.Tensor, None]：包含三个元素
        #     - fut_xyz (torch.Tensor): 解码得到的未来轨迹位置，形状 (B, T_fut, 3)。
        #     - fut_rot (torch.Tensor): 解码得到的未来轨迹旋转矩阵，形状 (B, T_fut, 3, 3)。
        #     - None: 未来时间戳未解码，固定返回 None。

        # 将展平的 token 序列重塑为动作张量形状 (B, T_fut, action_dim)
        # get_action_space_dims() 返回例如 (T_fut, action_dim)，* 解包后作为 reshape 的形状参数
        # 同时将数据类型转换为与 hist_xyz 一致（token 是 long，需转回 float）
        action = tokens.reshape(-1, *self.action_space.get_action_space_dims()).to(hist_xyz.dtype)
        # 将 dims_min 列表转换为张量，与 action 同设备同数据类型
        dims_min = torch.tensor(self.dims_min, device=action.device, dtype=action.dtype)
        # 将 dims_max 列表转换为张量，与 action 同设备同数据类型
        dims_max = torch.tensor(self.dims_max, device=action.device, dtype=action.dtype)
        # 反量化：将整数 token [0, num_bins-1] 还原为 [0, 1] 的浮点值
        action = action / (self.num_bins - 1)
        # 反归一化：将 [0,1] 的值线性映射回 [dims_min, dims_max] 的原始动作范围
        # 表达式拆解：先乘以 (dims_max - dims_min) 恢复量程，再加 dims_min 恢复偏移
        action = action * (dims_max - dims_min) + dims_min
        # 调用动作空间的 action_to_traj，将连续动作还原为未来轨迹（位置 + 旋转矩阵）
        fut_xyz, fut_rot = self.action_space.action_to_traj(action, hist_xyz, hist_rot)
        # 返回三元组：未来位置、未来旋转矩阵、以及 None（未来时间戳未解码）
        return fut_xyz, fut_rot, None
