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
# 本文件定义了动作空间（ActionSpace）的抽象基类。
# 动作空间是轨迹生成任务的对外接口，负责在「轨迹（trajectory）」与
# 「动作（action）」之间进行双向转换：
#   - traj_to_action：将未来轨迹转换为动作空间中的动作（用于训练时的标签生成）。
#   - action_to_traj：将动作空间中的动作还原为未来轨迹（用于推理/解码）。
# 同时提供动作维度查询、动作边界检查等辅助接口。
# 该基类继承自 ABC（抽象基类）与 nn.Module，要求子类实现关键的抽象方法。

# 导入抽象基类工具：ABC 用于定义抽象类，abstractmethod 用于声明抽象方法
from abc import ABC, abstractmethod
# 导入类型工具：Any 用于表示任意类型
from typing import Any

# 导入 PyTorch 核心库
import torch
# 导入 nn 模块，ActionSpace 继承自 nn.Module 以获得模型注册/参数管理等能力
from torch import nn


class ActionSpace(ABC, nn.Module):
    """Action space base class for the trajectory generation."""

    # 中文类级注释：
    # 动作空间抽象基类，用于轨迹生成任务。
    # 继承自 ABC（保证子类必须实现抽象方法）与 nn.Module（使其可作为 PyTorch 模块使用）。
    # 子类需要实现以下抽象方法：
    #   - traj_to_action：轨迹 -> 动作 的转换。
    #   - action_to_traj：动作 -> 轨迹 的转换。
    #   - get_action_space_dims：返回动作空间的维度形状。
    # 可选覆盖 is_within_bounds 方法以实现具体的边界检查逻辑。

    @abstractmethod
    def traj_to_action(
        self,
        traj_history_xyz: torch.Tensor,
        traj_history_rot: torch.Tensor,
        traj_future_xyz: torch.Tensor,
        traj_future_rot: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Transform the future trajectory to the action space.

        Args:
            traj_history_xyz: (..., T, 3)
            traj_history_rot: (..., T, 3, 3)
            traj_future_xyz: (..., T, 3)
            traj_future_rot: (..., T, 3, 3)
            *args: other data for the action space
            **kwargs: other data for the action space

        Returns:
            action: (..., *action_space_dims)
        """
        # 中文方法注释：
        # 抽象方法：将未来轨迹转换为动作空间中的动作。
        # 参数说明：
        #   traj_history_xyz (torch.Tensor): 历史轨迹的位置坐标，形状 (..., T, 3)，
        #       最后一维为 (x, y, z)。
        #   traj_history_rot (torch.Tensor): 历史轨迹的旋转矩阵，形状 (..., T, 3, 3)，
        #       SO(3) 旋转矩阵表示姿态。
        #   traj_future_xyz (torch.Tensor): 未来轨迹的位置坐标，形状 (..., T, 3)。
        #   traj_future_rot (torch.Tensor): 未来轨迹的旋转矩阵，形状 (..., T, 3, 3)。
        #   *args (Any): 额外位置参数，供具体子类扩展使用。
        #   **kwargs (Any): 额外关键字参数，供具体子类扩展使用。
        # 返回值：
        #   action (torch.Tensor): 转换得到的动作张量，形状为 (..., *action_space_dims)，
        #       其中 action_space_dims 由子类的 get_action_space_dims 返回。

    @abstractmethod
    def action_to_traj(
        self,
        action: torch.Tensor,
        traj_history_xyz: torch.Tensor,
        traj_history_rot: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform the action space to the trajectory.

        Args:
            action: (..., *action_space_dims)
            traj_history_xyz: (..., T, 3)
            traj_history_rot: (..., T, 3, 3)
            *args: other data for the action space
            **kwargs: other data for the action space

        Returns:
            traj_future_xyz: (..., T, 3)
            traj_future_rot: (..., T, 3, 3)
        """
        # 中文方法注释：
        # 抽象方法：将动作空间中的动作转换回未来轨迹。
        # 这是 traj_to_action 的逆过程，用于根据预测/采样的动作恢复出可执行的轨迹。
        # 参数说明：
        #   action (torch.Tensor): 输入动作张量，形状 (..., *action_space_dims)。
        #   traj_history_xyz (torch.Tensor): 历史轨迹位置，形状 (..., T, 3)，作为初始状态参考。
        #   traj_history_rot (torch.Tensor): 历史轨迹旋转矩阵，形状 (..., T, 3, 3)。
        #   *args (Any): 额外位置参数，供子类扩展使用。
        #   **kwargs (Any): 额外关键字参数，供子类扩展使用。
        # 返回值：
        #   tuple[torch.Tensor, torch.Tensor]：包含两个张量的元组
        #     - traj_future_xyz (torch.Tensor): 还原得到的未来轨迹位置，形状 (..., T, 3)。
        #     - traj_future_rot (torch.Tensor): 还原得到的未来轨迹旋转矩阵，形状 (..., T, 3, 3)。

    @abstractmethod
    def get_action_space_dims(self) -> tuple[int, ...]:
        """Get the dimensions of the action space.

        Returns:
            action_space_dims: the action space dimensions
        """
        # 中文方法注释：
        # 抽象方法：返回动作空间的维度形状（不含 batch 维）。
        # 例如独轮车模型中，n_waypoints 个时刻的 (accel, kappa) 二元组，
        # 其维度形状为 (n_waypoints, 2)。
        # 返回值：
        #   tuple[int, ...]: 动作空间各维度大小组成的元组。

    def is_within_bounds(self, action: torch.Tensor) -> torch.Tensor:
        """Check if the action is within the bounds.

        By default, we assume the action is within bounds (dummy implementation).

        Args:
            action: (..., *action_space_dims)

        Returns:
            is_within_bounds: (...,)
        """
        # 中文方法注释：
        # 检查动作是否在合法边界范围内。
        # 这是一个默认的「占位」实现：始终返回全 True，即默认认为所有动作都合法。
        # 子类可覆盖此方法以实现具体的边界检查（例如加速度、曲率的物理上下限）。
        # 参数说明：
        #   action (torch.Tensor): 待检查的动作张量，形状 (..., *action_space_dims)。
        # 返回值：
        #   is_within_bounds (torch.Tensor): 布尔张量，形状 (...,)，
        #       每个元素表示对应 batch 的动作是否在边界内。

        # 获取动作空间的维度数（即 action 末尾维度的个数）
        num_action_dims = len(self.get_action_space_dims())
        # 计算批处理形状：从 action 的形状中剔除末尾的动作维度，剩下的即为 batch 形状
        # 若 num_action_dims 为 0，则直接使用整个 action.shape 作为 batch 形状
        batch_shape = action.shape[:-num_action_dims] if num_action_dims > 0 else action.shape
        # 返回与 batch 形状同形、dtype 为 bool 的全 1（即全 True）张量，位于 action 所在设备上
        return torch.ones(batch_shape, dtype=torch.bool, device=action.device)
