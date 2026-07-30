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

# =============================================================================
# 文件名: base.py
# 所属模块: alpamayo_r1.diffusion
# 文件作用: 本文件定义了扩散模型 (Diffusion Model) 的基础抽象类 BaseDiffusion
#           以及去噪步函数协议 StepFn。它是 alpamayo_r1.diffusion 包的核心
#           抽象层，为所有具体的扩散模型实现 (例如 flow_matching.py 中的
#           FlowMatching) 提供统一接口规范。
#
# 主要内容:
#   - StepFn: 一个 Protocol (协议) 类型，定义了去噪步函数的调用签名，
#             用于在采样过程中给定当前状态 x 和时间步 t，返回去噪结果。
#   - BaseDiffusion: 所有扩散模型的抽象基类，继承自 ABC 与 nn.Module，
#             强制要求子类实现 sample 方法。
# =============================================================================

import logging  # 标准库 logging，用于记录日志信息
from abc import ABC, abstractmethod  # ABC: 抽象基类支持; abstractmethod: 声明抽象方法的装饰器
from typing import Protocol  # Protocol: 用于定义结构性子类型 (鸭子类型) 的协议

import torch  # PyTorch 主库
from torch import nn  # nn: PyTorch 的神经网络模块，提供 nn.Module 等基类

# 创建当前模块的 logger 实例，变量类型: logging.Logger，用于在该模块中输出日志
logger = logging.getLogger(__name__)


class StepFn(Protocol):
    """Denoising step function.

    中文说明: 去噪步函数协议。

    这是一种结构性协议 (Protocol)，用于定义扩散模型采样过程中
    被调用的"去噪步函数"应有的接口形态。任何对象只要具有与
    本协议一致的 __call__ 签名，即可被视为 StepFn，无需显式继承。

    协议要求调用时使用关键字参数 x 与 t，并返回一个 torch.Tensor。
    """

    def __call__(
        self,
        *,
        x: torch.Tensor,  # x: 当前状态张量 (例如带噪样本)，类型 torch.Tensor
        t: torch.Tensor,  # t: 当前时间步张量，标量或与 x 广播兼容，类型 torch.Tensor
    ) -> torch.Tensor:
        """Denoising step function.

        中文说明: 去噪步函数的调用接口。

        给定当前输入张量 x 和时间步 t，返回去噪后的张量。
        具体返回内容 (去噪样本 / 向量场 / 噪声) 取决于扩散模型的预测类型。

        Args:
            x: The input tensor.
                x: 输入张量，通常为当前带噪样本，类型 torch.Tensor。
            t: The timestep.
                t: 时间步，类型 torch.Tensor。

        Returns:
            torch.Tensor: The denoised tensor.
                torch.Tensor: 去噪后得到的张量，类型 torch.Tensor。
        """
        ...  # Protocol 占位符，仅用于类型检查，不提供实际实现


class BaseDiffusion(ABC, nn.Module):
    """Base class for diffusion models.

    中文说明: 扩散模型的抽象基类。

    本类继承自 ABC (抽象基类) 与 nn.Module (PyTorch 神经网络模块)，
    为所有具体扩散模型 (如 FlowMatching) 提供统一的接口与共享属性。

    主要职责:
        - 保存输入张量的维度信息 x_dims，供子类在采样、训练时使用。
        - 声明抽象方法 sample，强制子类实现具体的采样逻辑。

    继承关系:
        - ABC: 提供抽象类能力，使本类无法被直接实例化。
        - nn.Module: 使本类具备 PyTorch 模块功能 (参数管理、设备迁移等)。
    """

    def __init__(
        self,
        x_dims: list[int] | tuple[int] | int,
        *args,
        **kwargs,
    ):
        """Initialize the BaseDiffusion model.

        中文说明: BaseDiffusion 模型的初始化方法。

        根据传入的 x_dims 设置扩散模型所处理张量的形状维度，并将其
        统一转换为列表形式存储，便于后续在采样时构造张量形状。

        Args:
            x_dims: The dimension of the input tensor.
                x_dims: 输入张量的维度规格，可为以下任一类型:
                    - int: 单个整数，表示单维度形状 (例如特征维度大小)。
                    - tuple[int]: 整数元组，表示多维度形状。
                    - list[int]: 整数列表，表示多维度形状。
            *args: 位置可变参数，传递给父类 nn.Module 的初始化 (通常不使用)。
            **kwargs: 关键字可变参数，传递给父类 nn.Module 的初始化 (通常不使用)。
        """
        super().__init__()  # 调用父类 nn.Module 的初始化方法，完成模块注册
        # self.x_dims: list[int]，存储输入张量的形状维度列表
        # 若 x_dims 是 int，则包装为单元素列表；否则将 tuple/list 转换为 list
        self.x_dims = [x_dims] if isinstance(x_dims, int) else list(x_dims)

    @abstractmethod
    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        step_fn: StepFn,
        device: torch.device = torch.device("cpu"),
        return_all_steps: bool = False,
        *args,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample from the diffusion model.

        中文说明: 从扩散模型中采样数据 (抽象方法，需由子类实现)。

        本方法定义了扩散模型采样的统一接口。子类 (例如 FlowMatching)
        需要根据具体算法 (如 Euler 积分) 实现从噪声逐步去噪生成样本的过程。

        装饰器说明:
            - @abstractmethod: 标记为抽象方法，子类必须实现才能被实例化。
            - @torch.no_grad(): 在调用时不计算梯度，节省显存与计算开销。

        Args:
            batch_size: The batch size.
                batch_size: 采样批次大小 (int)，即一次采样的样本数量。
            step_fn: The denoising step function that takes a noisy x and a
                timestep t and returns either a denoised x, a vector field or noise depending on
                the prediction type of the diffusion model.
                step_fn: 去噪步函数 (StepFn)，输入带噪样本 x 与时间步 t，
                    返回去噪结果 / 向量场 / 噪声 (取决于模型的预测类型)。
            device: The device to use.
                device: 计算设备 (torch.device)，默认为 CPU。
            return_all_steps: Whether to return the outputs from all steps.
                return_all_steps: 是否返回所有中间步骤的结果 (bool)，
                    为 True 时返回采样轨迹与时间步序列。
            *args: 位置可变参数，预留给子类扩展使用。
            **kwargs: 关键字可变参数，预留给子类扩展使用。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                The final sampled tensor [B, *x_dims] if return_all_steps is False,
                otherwise a tuple of all sampled tensors [B, T, *x_dims] and the time steps [T].
                当 return_all_steps 为 False 时:
                    返回最终采样张量，形状 [B, *x_dims]，类型 torch.Tensor。
                当 return_all_steps 为 True 时:
                    返回元组 (all_samples, time_steps):
                      - all_samples: 所有步骤的采样张量堆叠，形状 [B, T, *x_dims]。
                      - time_steps: 对应的时间步序列，形状 [T]。
        """
        raise NotImplementedError  # 抽象方法，子类必须实现，否则实例化时报错
