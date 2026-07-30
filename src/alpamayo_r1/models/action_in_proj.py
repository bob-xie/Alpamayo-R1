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
# 本文件实现了 Alpamayo R1 模型中动作(action)输入投影模块的相关组件。
# 主要包含以下组件：
#   1. RMSNorm: 基于均方根的归一化层，比 LayerNorm 更高效。
#   2. MLPEncoder: 基础的多层感知机(MLP)编码器，将输入特征映射到指定维度。
#   3. FourierEncoderV2: 改进版的傅里叶特征编码器，使用对数间隔的频率。
#   4. PerWaypointActionInProjV2: 改进版的逐路点动作输入投影模块，
#      将动作序列与时间步信息投影到高维表示空间，供后续扩散模型使用。

import math

import torch
from torch import nn


class RMSNorm(torch.nn.Module):
    """基于均方根(Root Mean Square)的归一化层。

    与 LayerNorm 不同，RMSNorm 不减去均值，只除以均方根，计算更高效。
    常用于大语言模型中替代 LayerNorm。

    属性:
        eps (float): 数值稳定性的小常数，防止除零。
        weight (nn.Parameter): 可学习的缩放参数，形状为 (dim,)。
    """

    def __init__(self, dim: int, eps: float):
        """初始化 RMSNorm 层。

        Args:
            dim (int): 输入特征的维度大小。
            eps (float): 数值稳定性的小常数，防止除零。
        """
        super().__init__()
        self.eps = eps  # 保存 epsilon 常数，用于数值稳定
        # 可学习的缩放参数，初始化为全 1，形状为 (dim,)
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        """对输入张量进行 RMS 归一化。

        Args:
            x (torch.Tensor): 输入张量，形状为 (..., dim)。

        Returns:
            torch.Tensor: 归一化后的张量，形状与输入相同。
        """
        # x.pow(2): 计算平方
        # .mean(-1, keepdim=True): 在最后一维(特征维)求均值，保持维度
        # + self.eps: 加上 epsilon 防止除零
        # torch.rsqrt: 计算 1/sqrt(x)
        # x * ...: 输入除以均方根
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """前向传播：对输入张量进行 RMS 归一化。

        Args:
            x (torch.Tensor): 输入张量，形状为 (..., dim)。

        Returns:
            torch.Tensor: 归一化并缩放后的张量，形状与输入相同。
        """
        # 先转 float32 计算归一化以保证数值精度，再转回原始类型
        output = self._norm(x.float()).type_as(x)
        # 乘以可学习的缩放参数 weight
        return output * self.weight


class MLPEncoder(nn.Module):
    """Basic MLP encoder.

    基础的多层感知机(MLP)编码器。
    由若干层 Linear+SiLU+RMSNorm 堆叠而成，最后一层输出维度为 outdim。
    用于将拼接后的特征(动作特征+时间步特征)映射到指定输出维度。
    """

    def __init__(self, num_input_feats: int, num_enc_layers: int, hidden_size: int, outdim: int):
        """初始化 MLP 编码器。

        Args:
            num_input_feats (int): 输入特征维度。
            num_enc_layers (int): 编码器层数，必须 >= 1。
            hidden_size (int): 隐藏层维度大小。
            outdim (int): 输出维度大小。
        """
        super().__init__()
        # 断言层数必须 >= 1
        assert 1 <= num_enc_layers, f"{num_enc_layers=} must be >= 1"

        # 构建编码器层列表，第一层将输入映射到 hidden_size
        enc_layers = [
            nn.Linear(num_input_feats, hidden_size),  # 输入投影层
            nn.SiLU(),  # SiLU 激活函数
        ]
        # 根据层数循环添加隐藏层
        for layeri in range(num_enc_layers):
            if layeri < num_enc_layers - 1:
                # 非最后一层: RMSNorm + Linear(hidden->hidden) + SiLU
                enc_layers.extend(
                    [
                        RMSNorm(hidden_size, eps=1e-5),
                        nn.Linear(hidden_size, hidden_size),
                        nn.SiLU(),
                    ]
                )
            else:
                # 最后一层: RMSNorm + Linear(hidden->outdim)，不加激活函数
                enc_layers.extend(
                    [
                        RMSNorm(hidden_size, eps=1e-5),
                        nn.Linear(hidden_size, outdim),
                    ]
                )

        # 将所有层包装为 nn.Sequential
        self.trunk = nn.Sequential(*enc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C) -> (B, outdim)

        前向传播。

        Args:
            x (torch.Tensor): 输入张量，形状为 (B, C)，B 为批大小，C 为输入特征维度。

        Returns:
            torch.Tensor: 输出张量，形状为 (B, outdim)。
        """
        return self.trunk(x)


class FourierEncoderV2(nn.Module):
    """Improved Fourier feature encoder with logarithmically-spaced frequencies.

    改进版的傅里叶特征编码器，使用对数间隔的频率。
    将标量输入映射到高维正弦/余弦特征空间，有助于网络学习高频细节。
    相比 V1 版本，频率采用对数间隔分布，能更好地覆盖不同尺度。
    """

    def __init__(self, dim: int, max_freq: float = 100.0):
        """Initialize the Fourier encoder V2.

        初始化傅里叶编码器 V2。

        Args:
            dim (int): 输出维度，必须为偶数，因为会分成 sin 和 cos 两部分。
            max_freq (float): 对数频率间隔的最大频率值。默认为 100.0。
        """
        super().__init__()
        half = dim // 2  # 一半维度用于 sin，一半用于 cos
        # 生成对数间隔的频率，从 10^0=1 到 10^log10(max_freq)=max_freq，共 half 个
        freqs = torch.logspace(0, math.log10(max_freq), steps=half)
        self.out_dim = dim  # 输出维度
        # 注册为 buffer(不参与训练)，形状扩展为 (1, half) 以便广播
        self.register_buffer("freqs", freqs[None, :])  # (1, half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Fourier encoder V2.

        前向传播。

        Args:
            x (torch.Tensor): 输入张量，形状任意 (..., )。

        Returns:
            torch.Tensor: 傅里叶编码后的特征，形状为 (..., dim)。
        """
        # x[..., None]: 在最后增加一维，形状变为 (..., 1)
        # * self.freqs: 与频率相乘，广播为 (..., half)
        # * 2 * torch.pi: 转换为弧度
        arg = x[..., None] * self.freqs * 2 * torch.pi  # (*, half_dim)
        # 在最后一维拼接 sin 和 cos，再乘以 sqrt(2) 进行缩放
        return torch.cat([torch.sin(arg), torch.cos(arg)], -1) * math.sqrt(2)


class PerWaypointActionInProjV2(torch.nn.Module):
    """Improved per-waypoint action input projection module.

    It uses FourierEncoderV2 with logarithmically-spaced frequencies and includes layer normalization. Projects
    action sequences with timestep information into a higher-dimensional representation.

    改进版的逐路点(waypoint)动作输入投影模块 V2。

    该模块使用带有对数间隔频率的 FourierEncoderV2，并包含 LayerNorm 归一化。
    将带有时间步信息的动作序列投影到更高维的表示空间。

    工作流程:
        1. 对每个动作维度使用独立的傅里叶编码器编码动作特征。
        2. 使用单独的傅里叶编码器编码时间步信息。
        3. 将动作特征与时间步特征拼接。
        4. 通过 MLP 编码器映射到输出维度。
        5. 最后通过 LayerNorm 归一化。

    属性:
        in_dims (list[int]): 输入维度列表，最后一个元素为动作维度数。
        out_dim (int): 输出维度。
        sinus (nn.ModuleList): 各动作维度的傅里叶编码器列表。
        timestep_fourier_encoder (FourierEncoderV2): 时间步傅里叶编码器。
        encoder (MLPEncoder): MLP 编码器。
        norm (nn.LayerNorm): 输出层归一化。
    """

    def __init__(
        self,
        in_dims: list[int],
        out_dim: int,
        num_enc_layers: int = 4,
        hidden_size: int = 1024,
        max_freq: float = 100.0,
        num_fourier_feats: int = 20,
    ):
        """Initialize the per-waypoint action projection module V2.

        初始化逐路点动作投影模块 V2。

        Args:
            in_dims (list[int]): 输入维度列表。最后一个元素指定需要单独编码的动作维度数。
            out_dim (int): 投影的输出维度。
            num_enc_layers (int): MLP 编码器的层数。默认为 4。
            hidden_size (int): MLP 编码器的隐藏层维度。默认为 1024。
            max_freq (float): 傅里叶编码的最大频率。默认为 100.0。
            num_fourier_feats (int): 傅里叶编码的特征数。默认为 20。
        """
        super().__init__()
        self.in_dims = in_dims  # 保存输入维度列表
        self.out_dim = out_dim  # 保存输出维度
        sinus = []  # 用于存放各动作维度的傅里叶编码器
        # 为每个动作维度创建一个独立的傅里叶编码器
        for _ in range(in_dims[-1]):
            sinus.append(FourierEncoderV2(dim=num_fourier_feats, max_freq=max_freq))
        self.sinus = nn.ModuleList(sinus)  # 注册为 ModuleList
        # 时间步傅里叶编码器(与动作编码器结构相同)
        self.timestep_fourier_encoder = FourierEncoderV2(dim=num_fourier_feats, max_freq=max_freq)
        # 计算输入到 MLP 的总特征数 = 所有动作编码器输出维度之和 + 时间步编码器输出维度
        num_input_feats = sum(s.out_dim for s in self.sinus) + self.timestep_fourier_encoder.out_dim
        # 创建 MLP 编码器
        self.encoder = MLPEncoder(
            num_input_feats=num_input_feats,
            num_enc_layers=num_enc_layers,
            hidden_size=hidden_size,
            outdim=out_dim,
        )
        # 输出 LayerNorm 归一化层
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Forward pass of the per-waypoint action projection V2.

        前向传播。

        Args:
            x (torch.Tensor): 动作张量，形状为 (batch_size, num_waypoints, action_dim)。
            timesteps (torch.Tensor): 时间步张量，形状为 (batch_size, ...)。最后一维用于编码。

        Returns:
            torch.Tensor: 归一化后的投影动作特征，形状为
                (batch_size, num_waypoints, out_dim)。
        """
        # 解包 batch_size, num_waypoints, action_dim
        B, T, _ = x.shape

        # 转换为 float32 以保证数值精度
        x = x.float()
        timesteps = timesteps.float()

        # 对每个动作维度分别使用对应的傅里叶编码器编码，然后在最后一维拼接
        # x[:, :, i]: 取第 i 个动作维度，形状 (B, T)
        # s(x[:, :, i]): 编码后形状 (B, T, num_fourier_feats)
        # 拼接后 action_feats 形状: (B, T, sum(num_fourier_feats))
        action_feats = torch.cat([s(x[:, :, i]) for i, s in enumerate(self.sinus)], dim=-1)
        # 对时间步进行傅里叶编码，取最后一维
        # timesteps[..., -1] 形状 (B, ...)，编码后形状 (..., num_fourier_feats)
        timestep_feats = self.timestep_fourier_encoder(timesteps[..., -1])
        # 将时间步特征在 waypoint 维度上重复 T 次，形状变为 (B, T, num_fourier_feats)
        timestep_feats = timestep_feats.repeat(1, T, 1)
        # 在特征维拼接动作特征与时间步特征
        x = torch.cat((action_feats, timestep_feats), dim=-1)
        # 将 (B, T, F) 展平为 (B*T, F) 送入 MLP，再 reshape 回 (B, T, out_dim)
        # 最后经过 LayerNorm 归一化
        return self.norm(self.encoder(x.flatten(0, 1)).reshape(B, T, -1))
