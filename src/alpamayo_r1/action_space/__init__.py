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
# 本文件是 action_space（动作空间）模块的初始化文件。
# 主要作用：统一对外暴露动作空间相关的核心类，方便上层模块通过
# `from alpamayo_r1.action_space import ...` 的方式导入使用。
# 暴露的类包括：
#   1. ActionSpace：动作空间抽象基类（定义 traj <-> action 的转换接口）。
#   2. UnicycleAccelCurvatureActionSpace：基于独轮车模型，以加速度和曲率作为控制输入的具体动作空间。
#   3. DiscreteTrajectoryTokenizer：将连续轨迹离散化为 token 的分词器（用于离散动作空间场景）。

# 从 action_space 子模块导入抽象基类 ActionSpace
from .action_space import ActionSpace
# 从 unicycle_accel_curvature 子模块导入独轮车（加速度+曲率）动作空间实现
from .unicycle_accel_curvature import UnicycleAccelCurvatureActionSpace
# 从 discrete_action_space 子模块导入离散轨迹分词器
from .discrete_action_space import DiscreteTrajectoryTokenizer

# 模块的公开接口列表，定义了 `from ... import *` 时被导出的符号
# 同时也作为对外正式 API 的声明
__all__ = [
    "ActionSpace",                          # 动作空间抽象基类
    "UnicycleAccelCurvatureActionSpace",   # 独轮车加速度+曲率动作空间
    "DiscreteTrajectoryTokenizer",         # 离散轨迹分词器
]
