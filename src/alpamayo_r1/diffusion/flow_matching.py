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
# 文件名: flow_matching.py
# 所属模块: alpamayo_r1.diffusion
# 文件作用: 本文件实现了 FlowMatching (流匹配) 扩散模型。
#           FlowMatching 是 BaseDiffusion 的具体子类，使用基于常微分方程 (ODE)
#           的流匹配 (Flow Matching) 框架进行生成式建模。
#
# 核心思想:
#           流匹配方法通过学习一个向量场 v(x, t)，将简单分布 (如高斯噪声) 传输到
#           目标数据分布。在采样时通过数值积分 (如 Euler 法) 沿该向量场演化样本，
#           从 t=0 (纯噪声) 逐步演化到 t=1 (生成样本)。
#
# 主要内容:
#   - FlowMatching 类:
#       * __init__: 初始化积分方法、时间步采样器、推理步数等超参数。
#       * sample: 采样入口，根据积分方法分发到对应的积分器。
#       * _euler: Euler 法数值积分实现，沿向量场逐步推进样本。
#       * construct_training_data: 构造训练所需数据 (带噪样本、时间步、噪声等)。
#       * compute_loss_from_pred: 根据模型预测与训练数据计算损失。
#
# 参考文献:
#   Flow Matching for Generative Modeling
#       https://arxiv.org/pdf/2210.02747
#   Guided Flows for Generative Modeling and Decision Making
#       https://arxiv.org/pdf/2311.13443
# =============================================================================

from typing import Literal  # Literal: 用于限定参数取值为指定的字符串字面量

import torch  # PyTorch 主库
# 从 base 模块导入 BaseDiffusion 抽象基类与 StepFn 协议类型
from alpamayo_r1.diffusion.base import BaseDiffusion, StepFn


class FlowMatching(BaseDiffusion):
    """Flow Matching model.

    中文说明: 流匹配 (Flow Matching) 模型。

    本类是 BaseDiffusion 的具体子类，实现了基于流匹配框架的扩散模型。
    通过学习从噪声分布到数据分布的向量场，并使用数值积分 (如 Euler 法)
    完成样本生成。

    References:
    Flow Matching for Generative Modeling
        https://arxiv.org/pdf/2210.02747
    Guided Flows for Generative Modeling and Decision Making
        https://arxiv.org/pdf/2311.13443
    """

    def __init__(
        self,
        int_method: Literal["euler"] = "euler",
        train_timestep_sampler: Literal["uniform", "beta"] = "beta",
        num_inference_steps: int = 10,
        train_ignore_guidance_rate: float = 0.1,
        inference_guidance_weight: float = 1.0,
        *args,
        **kwargs,
    ):
        """Initialize the FlowMatching model.

        中文说明: FlowMatching 模型的初始化方法。

        设置积分方法、训练时间步采样器、推理步数以及引导相关超参数，
        并调用父类 BaseDiffusion 的初始化方法以设置输入张量维度 x_dims。

        Args:
            int_method: The integration method used in inference.
                int_method: 推理时使用的数值积分方法 (Literal["euler"])，默认 "euler"。
            train_timestep_sampler: 训练阶段时间步采样器类型 (Literal["uniform", "beta"])，
                决定训练时 t 的分布，默认 "beta"。
            num_inference_steps: The number of inference steps.
                num_inference_steps: 推理 (采样) 时的步数 (int)，步数越多生成质量
                    通常越高但速度越慢，默认 10。
            train_ignore_guidance_rate: 训练时丢弃引导的概率 (float)，默认 0.1，
                用于无分类器引导 (Classifier-Free Guidance) 的训练策略。
            inference_guidance_weight: 推理时引导的权重 (float)，默认 1.0，
                控制推理时引导的强度。
            *args: 位置可变参数，传递给父类 BaseDiffusion 的初始化 (例如 x_dims)。
            **kwargs: 关键字可变参数，传递给父类 BaseDiffusion 的初始化。
        """
        super().__init__(*args, **kwargs)  # 调用父类 BaseDiffusion 初始化，设置 x_dims 等属性
        # 以下保存各类超参数为实例属性，供 sample / construct_training_data 等方法使用
        self.int_method = int_method  # str: 推理时使用的积分方法
        self.train_timestep_sampler = train_timestep_sampler  # str: 训练时间步采样器类型
        self.num_inference_steps = num_inference_steps  # int: 推理步数
        self.train_ignore_guidance_rate = train_ignore_guidance_rate  # float: 训练时丢弃引导的概率
        self.inference_guidance_weight = inference_guidance_weight  # float: 推理时引导权重
        # 若采样器为 beta，则构造 Beta 分布对象及缩放常数，用于训练时采样时间步
        if self.train_timestep_sampler == "beta":
            # self.beta_dist: torch.distributions.beta.Beta，Beta(α=1.5, β=1.0) 分布对象
            # 使用浓度参数 1.5 与 1.0 构造，使 t 倾向于取较大值
            self.beta_dist = torch.distributions.beta.Beta(
                torch.tensor(1.5, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
            )
            # self.beta_scale_constant: float，Beta 采样结果的缩放常数 (0.999)，
            # 用于将采样结果映射到 [0, 0.999] 区间，避免 t 严格等于 1 导致数值问题
            self.beta_scale_constant = 0.999

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        step_fn: StepFn,
        device: torch.device = torch.device("cpu"),
        return_all_steps: bool = False,
        inference_step: int | None = None,
        int_method: Literal["euler"] | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample data from the model.

        中文说明: 从 FlowMatching 模型中采样数据。

        该方法是采样的统一入口。根据传入或默认的积分方法，将实际采样任务
        分发到对应的积分器 (目前仅支持 Euler 法)。

        装饰器说明:
            - @torch.no_grad(): 在采样过程中不计算梯度，节省显存与计算开销。

        Args:
            batch_size: The batch size.
                batch_size: 采样批次大小 (int)，即一次采样的样本数量。
            step_fn: The denoising step function.
                step_fn: 去噪步函数 (StepFn)，输入带噪样本 x 与时间步 t，
                    返回向量场 v (在 FlowMatching 中 step_fn 通常返回向量场)。
            device: The device to use.
                device: 计算设备 (torch.device)，默认为 CPU。
            return_all_steps: Whether to return all steps.
                return_all_steps: 是否返回所有中间步骤的结果 (bool)。
            inference_step: The number of inference steps. (override self.num_inference_steps)
                inference_step: 推理步数 (int | None)，若提供则覆盖 self.num_inference_steps。
            int_method: The integration method used in inference. (override self.int_method)
                int_method: 积分方法 (Literal["euler"] | None)，若提供则覆盖 self.int_method。
            *args: 位置可变参数，预留给扩展使用。
            **kwargs: 关键字可变参数，预留给扩展使用。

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
        # 若传入 int_method 则使用之，否则使用初始化时设置的 self.int_method
        int_method = int_method or self.int_method
        # 若传入 inference_step 则使用之，否则使用初始化时设置的 self.num_inference_steps
        inference_step = inference_step or self.num_inference_steps
        if int_method == "euler":
            # 当积分方法为 euler 时，调用 _euler 方法执行 Euler 数值积分
            return self._euler(
                batch_size=batch_size,
                step_fn=step_fn,
                device=device,
                return_all_steps=return_all_steps,
                inference_step=inference_step,
            )
        else:
            # 不支持的积分方法，抛出 ValueError
            raise ValueError(f"Invalid integration method: {int_method}")

    def _euler(
        self,
        batch_size: int,
        step_fn: StepFn,
        device: torch.device = torch.device("cpu"),
        return_all_steps: bool = False,
        inference_step: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Euler integration for flow matching.

        中文说明: 用于流匹配的 Euler 数值积分方法。

        通过 Euler 法沿向量场逐步推进样本: 从 t=0 (纯高斯噪声) 开始，
        在每个时间步 [t_i, t_{i+1}] 内，使用 step_fn 计算当前向量场 v，
        并执行 x = x + dt * v 更新样本，直到 t=1 得到最终生成样本。

        Args:
            batch_size: The batch size.
                batch_size: 采样批次大小 (int)。
            step_fn: The denoising step function.
                step_fn: 去噪步函数 (StepFn)，在 FlowMatching 中返回向量场 v。
            device: The device to use.
                device: 计算设备 (torch.device)，默认 CPU。
            return_all_steps: Whether to return all steps.
                return_all_steps: 是否返回所有中间步骤结果 (bool)。
            inference_step: The inference step.
                inference_step: 推理步数 (int | None)，决定积分的离散步数。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                The final sampled tensor [B, *x_dims] if return_all_steps is False,
                otherwise a tuple of all sampled tensors [B, T, *x_dims] and the time steps [T].
                当 return_all_steps 为 False 时:
                    返回最终采样张量，形状 [B, *x_dims]。
                当 return_all_steps 为 True 时:
                    返回元组 (all_samples, time_steps):
                      - all_samples: 所有步骤的采样张量堆叠，形状 [B, T, *x_dims]。
                      - time_steps: 对应的时间步序列，形状 [T]。
        """
        # x: torch.Tensor，初始噪声样本，形状 [batch_size, *x_dims]，服从标准正态分布
        x = torch.randn(batch_size, *self.x_dims, device=device)
        # time_steps: torch.Tensor，时间步序列，从 0.0 到 1.0 等距取 inference_step + 1 个点
        # 注意: 长度为 inference_step + 1，因此有 inference_step 个区间
        time_steps = torch.linspace(0.0, 1.0, inference_step + 1, device=device)
        # n_dim: int，输入张量的维度数 (不含 batch 维度)，用于构造广播形状
        n_dim = len(self.x_dims)
        if return_all_steps:
            # all_steps: list[torch.Tensor]，用于保存每个时间步后的样本，便于返回完整轨迹
            all_steps = [x]

        for i in range(inference_step):
            # dt: torch.Tensor，当前时间步的步长 (标量)，即 time_steps[i+1] - time_steps[i]
            dt = time_steps[i + 1] - time_steps[i]
            # 将 dt 重塑为可广播到 x 的形状: [1, 1, ..., 1] (共 n_dim+1 个 1)，
            # 再 expand 到 [batch_size, 1, ..., 1]，使其能与 x 逐元素相乘
            dt = dt.view(1, *[1] * n_dim).expand(batch_size, *[1] * n_dim)
            # t_start: torch.Tensor，当前时间步起点 time_steps[i]，
            # 同样重塑并扩展为 [batch_size, 1, ..., 1] 的广播形状
            t_start = time_steps[i].view(1, *[1] * n_dim).expand(batch_size, *[1] * n_dim)
            # v: torch.Tensor，调用 step_fn 计算当前状态 x 与时间 t 处的向量场，
            # 形状与 x 相同 [batch_size, *x_dims]
            v = step_fn(x=x, t=t_start)
            # Euler 更新公式: x_{i+1} = x_i + dt * v，沿向量场推进样本
            x = x + dt * v
            if return_all_steps:
                # 若需返回所有步骤，则将更新后的 x 追加到列表
                all_steps.append(x)
        if return_all_steps:
            # 将所有步骤样本沿第 1 维堆叠为 [B, T, *x_dims]，并连同时间步序列返回
            return torch.stack(all_steps, dim=1), time_steps
        # 否则只返回最终样本
        return x

    def construct_training_data(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Construct the training data for the flow matching model.

        中文说明: 为流匹配模型构造训练所需的数据。

        给定真实样本 x，根据训练时间步采样器采样时间步 t，并构造对应的带噪样本
        noisy_x = t * x + (1 - t) * noise。返回包含原始样本、带噪样本、时间步、
        噪声等信息的字典，供训练时计算损失使用。

        在流匹配框架下，目标是向量场 v = x - noise，因此损失计算时使用此关系。

        Args:
            x: torch.Tensor，真实样本张量，形状为 [B, *x_dims]。

        Returns:
            dict[str, torch.Tensor]: 包含训练数据的字典，键值说明:
                - "x": 真实样本 [B, *x_dims]。
                - "noisy_x": 带噪样本 [B, *x_dims]，由 t * x + (1 - t) * noise 构成。
                - "timesteps": 时间步张量，已广播至可与 x 逐元素运算的形状。
                - "noise": 与 x 同形状的标准高斯噪声。
                - "is_drop_guidance": None，标记是否丢弃引导 (此处未实现具体逻辑)。
        """
        # batch_size: int，从输入张量第 0 维获取批次大小
        batch_size = x.shape[0]

        if self.train_timestep_sampler == "uniform":
            # 均匀采样器: t 服从 [0, 1) 上的均匀分布，形状 [batch_size]
            t = torch.rand((batch_size,), device=x.device)
        elif self.train_timestep_sampler == "beta":
            # Beta 采样器: 从 Beta(1.5, 1.0) 分布采样，再通过缩放与反转映射到 [0, 0.999]
            # t = beta_scale_constant - raw_t * beta_scale_constant
            # 这使得 t 取值偏向接近 0 (噪声较多)，有助于模型学习从噪声生成数据
            t = self.beta_dist.sample((batch_size,)).to(x.device)
            t = self.beta_scale_constant - t * self.beta_scale_constant
        else:
            # 不支持的采样器，抛出 ValueError
            raise ValueError(f"Invalid time sampler: {self.train_timestep_sampler}")

        # 将 t 的形状扩展至与 x 相同的维度数，通过 unsqueeze 添加尾部维度，
        # 以便 t 能与 x 逐元素广播运算
        while len(t.shape) < len(x.shape):
            t = t.unsqueeze(-1)

        # noise: torch.Tensor，与 x 同形状的标准高斯噪声
        noise = torch.randn_like(x)
        # noisy_x: torch.Tensor，线性插值带噪样本: t * x + (1 - t) * noise
        # 当 t=0 时为纯噪声，当 t=1 时为真实样本 x
        noisy_x = t * x + (1 - t) * noise
        # training_data: dict[str, torch.Tensor]，训练数据字典
        training_data = {
            "x": x,  # 真实样本
            "noisy_x": noisy_x,  # 带噪样本
            "timesteps": t,  # 时间步
            "noise": noise,  # 噪声
            "is_drop_guidance": None,  # 是否丢弃引导标记 (此处为 None)
        }
        return training_data

    def compute_loss_from_pred(
        self, training_data: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> torch.Tensor:
        """Training step for the flow matching model.

        中文说明: 根据模型预测与训练数据计算流匹配模型的损失。

        在流匹配中，目标向量为 v = x - noise (即真实样本与噪声之差)，
        模型预测该向量场，损失使用均方误差 (MSE)。

        Args:
            training_data: dict[str, torch.Tensor]，由 construct_training_data 构造的训练数据，
                至少包含键 "x" 与 "noise"。
            pred: torch.Tensor，模型对向量场的预测，形状与 x 相同 [B, *x_dims]。

        Returns:
            torch.Tensor: 标量损失张量，即目标向量场与预测之间的 MSE。
        """
        # x: torch.Tensor，从训练数据中取出真实样本
        x = training_data["x"]
        # noise: torch.Tensor，从训练数据中取出噪声
        noise = training_data["noise"]
        # target: torch.Tensor，目标向量场 = x - noise，并转换为与 pred 相同的数据类型
        # 注意: 目标向量场表示从噪声到样本的"流方向"
        target = (x - noise).to(dtype=pred.dtype)
        # 返回 target 与 pred 之间的均方误差损失 (标量张量)
        return torch.nn.functional.mse_loss(target, pred)
