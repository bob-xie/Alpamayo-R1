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
# 本文件实现了 Alpamayo R1 发布版本中基础的推理 VLA(Vision-Language-Action)模型。
# 主要包含以下组件：
#   1. 常量定义: IGNORE_INDEX(忽略索引)、TRAJ_TOKEN(轨迹特殊 token)、
#      SPECIAL_TOKENS_KEYS/SPECIAL_TOKENS(特殊 token 列表与映射)。
#   2. 工具函数: _recursive_setattr(递归设置属性)、replace_pad_token(替换 pad token)、
#      tokenize_history_trajectory(将历史轨迹 token 化)。
#   3. TrajectoryFusionMixin: 轨迹融合混入类，提供将轨迹 token 融合到 input_ids 的功能。
#   4. ReasoningVLAConfig: 推理 VLA 模型的配置类，定义 VLM、轨迹 tokenizer 等配置。
#   5. ReasoningVLA: 推理 VLA 模型基类，组合 VLM 骨干、轨迹 tokenizer 等，
#      提供 from_pretrained_submodules 等加载方法。

"""Base Reasoning VLA model implementation for Alpamayo R1 release."""

import logging
from typing import Any

import einops
import hydra.utils as hyu
import torch
from transformers import (
    AutoProcessor,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

# 模块级 logger
logger = logging.getLogger(__name__)

# Constants
# 常量定义

# 计算损失时忽略的索引(用于 mask 掉不参与 loss 计算的位置)
IGNORE_INDEX = -100

# 轨迹相关特殊 token 的映射字典
# history/future: 轨迹 token 本体
# history_start/future_start 等: 轨迹段的起始/结束标记
TRAJ_TOKEN = {
    "history": "<|traj_history|>",
    "future": "<|traj_future|>",
    "history_start": "<|traj_history_start|>",
    "future_start": "<|traj_future_start|>",
    "history_end": "<|traj_history_end|>",
    "future_end": "<|traj_future_end|>",
}

# 所有特殊 token 的键名列表，用于后续构建 SPECIAL_TOKENS 字典
SPECIAL_TOKENS_KEYS = [
    "prompt_start",  # prompt 起始
    "prompt_end",  # prompt 结束
    "image_start",  # 图像起始
    "image_pre_tkn",  # 图像前置 token
    "image_end",  # 图像结束
    "traj_history_start",  # 历史轨迹起始
    "traj_history_pre_tkn",  # 历史轨迹前置 token
    "traj_history_end",  # 历史轨迹结束
    "cot_start",  # CoT(思维链)起始
    "cot_end",  # CoT 结束
    "meta_action_start",  # 元动作起始
    "meta_action_end",  # 元动作结束
    "traj_future_start",  # 未来轨迹起始
    "traj_future_pre_tkn",  # 未来轨迹前置 token
    "traj_future_end",  # 未来轨迹结束
    "traj_history",  # 历史轨迹 token
    "traj_future",  # 未来轨迹 token
    "image_pad",  # 图像 padding
    "vectorized_wm",  # 向量化世界模型 token
    "vectorized_wm_start",  # 向量化世界模型起始
    "vectorized_wm_end",  # 向量化世界模型结束
    "vectorized_wm_pre_tkn",  # 向量化世界模型前置 token
    "route_start",  # 路由起始
    "route_pad",  # 路由 padding
    "route_end",  # 路由结束
    "question_start",  # 问题起始
    "question_end",  # 问题结束
    "answer_start",  # 答案起始
    "answer_end",  # 答案结束
]
# 构建特殊 token 字典: {key: "<|key|>"}
SPECIAL_TOKENS = {k: "<|" + k + "|>" for k in SPECIAL_TOKENS_KEYS}


def _recursive_setattr(obj: Any, attr: str, value: Any) -> None:
    """Recursively set attribute on object and all its children.

    递归地为对象及其所有子模块设置属性。

    主要用于将预训练模块标记为"已初始化"(_is_hf_initialized=True)，
    以避免在模型初始化时被随机权重覆盖。

    Args:
        obj (Any): 待设置属性的对象(通常是 nn.Module)。
        attr (str): 属性名。
        value (Any): 属性值。
    """
    setattr(obj, attr, value)  # 设置当前对象的属性
    # 递归对所有子模块设置该属性
    for child in getattr(obj, "children", lambda: [])():
        _recursive_setattr(child, attr, value)


def replace_pad_token(input_ids: torch.Tensor, new_ids: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Replace pad tokens in input_ids with new token values.

    用新的 token 值替换 input_ids 中的 pad token。

    用于将历史轨迹 token 替换到 input_ids 的占位(pad)位置。

    Args:
        input_ids (torch.Tensor): 输入 token ids，形状 [B, L]。
        new_ids (torch.Tensor): 用于替换的新 token ids，形状与 pad 位置数量一致。
        pad_idx (int): pad token 的索引值。

    Returns:
        torch.Tensor: 替换后的 token ids，形状与 input_ids 相同。
    """
    # 构建 pad 位置的掩码
    mask = input_ids == pad_idx
    # 在掩码位置用 new_ids 替换
    return input_ids.masked_scatter(mask, new_ids)


def tokenize_history_trajectory(
    tokenizer: Any, traj_data: dict[str, Any], start_idx: int = 0
) -> torch.Tensor:
    """Tokenize the history trajectory with prefix shape of (B, n_traj, ...).

    将历史轨迹 token 化，输入具有 (B, n_traj, ...) 的前缀形状。

    将历史轨迹(xyz 和旋转)编码为离散 token，并加上起始索引偏移。

    Args:
        tokenizer (Any): 轨迹 tokenizer，需提供 encode 方法。
        traj_data (dict[str, Any]): 包含 "ego_history_xyz" 和 "ego_history_rot" 的字典。
        start_idx (int): 历史轨迹 token 的起始索引偏移。默认为 0。

    Returns:
        torch.Tensor: 编码后的历史轨迹 token，形状 [B, n_traj * tokens_per_history_traj]。
    """
    # 断言数据中存在 ego_history_xyz
    assert "ego_history_xyz" in traj_data
    # 断言 ego_history_xyz 是 4 维: [B, n_traj, T, 3]
    assert traj_data["ego_history_xyz"].ndim == 4, "ego_history_xyz must be 4D of [B, n_traj, T, 3]"

    B = traj_data["ego_history_xyz"].shape[0]  # batch size
    # 将前两维(B, n_traj)展平为 B*n_traj
    hist_xyz = traj_data["ego_history_xyz"].flatten(start_dim=0, end_dim=1)
    hist_rot = traj_data["ego_history_rot"].flatten(start_dim=0, end_dim=1)

    # 使用 tokenizer 编码历史轨迹
    # 注意: hist_xyz 传给 fut_xyz 参数，因为这里是在编码历史(复用 encode 接口)
    # 编码后形状: [B*n_traj, tokens_per_history_traj]
    # 再加上 start_idx 偏移，得到最终的 token 索引
    hist_idx = (
        tokenizer.encode(
            hist_xyz=hist_xyz[:, :1],
            hist_rot=hist_rot[:, :1],
            fut_xyz=hist_xyz,  # note hist_xyz is passed to fut_xyz as it's encoding history.
            fut_rot=hist_rot,
        )
        + start_idx
    )  # [B*n_traj, tokens_per_history_traj]
    # 重新排列为 [B, n_traj * tokens_per_history_traj]
    hist_idx = einops.rearrange(hist_idx, "(b n_traj) n -> b (n_traj n)", b=B)

    return hist_idx


class TrajectoryFusionMixin:
    """Mixin class providing trajectory fusion functionality.

    轨迹融合混入类，提供将轨迹 token 融合到 input_ids 的功能。

    该类作为 Mixin 使用，依赖宿主类提供以下属性:
        - hist_traj_tokenizer: 历史轨迹 tokenizer。
        - hist_token_start_idx: 历史 token 起始索引。
        - config: 配置对象，需包含 traj_token_ids。
        - (可选) traj_tokenizer: 未来轨迹 tokenizer。
        - (可选) future_token_start_idx: 未来 token 起始索引。
    """

    def _validate_mixin_requirements(self, require_future: bool = False) -> dict[str, Any]:
        """Validate that all required mixin attributes are present.

        校验混入类所需的所有属性是否都存在。

        Args:
            require_future (bool): 是否需要未来轨迹相关属性。默认为 False。

        Returns:
            dict[str, Any]: 包含所有必需属性的字典。

        Raises:
            AttributeError: 当缺少必需属性时抛出。
        """
        # 检查 hist_traj_tokenizer
        hist_traj_tokenizer = getattr(self, "hist_traj_tokenizer", None)
        if hist_traj_tokenizer is None:
            raise AttributeError("TrajectoryFusionMixin requires 'hist_traj_tokenizer' attribute")

        # 检查 hist_token_start_idx
        hist_token_start_idx = getattr(self, "hist_token_start_idx", None)
        if hist_token_start_idx is None:
            raise AttributeError("TrajectoryFusionMixin requires 'hist_token_start_idx' attribute")

        # 检查 config 且需包含 traj_token_ids
        config = getattr(self, "config", None)
        if config is None or not hasattr(config, "traj_token_ids"):
            raise AttributeError("TrajectoryFusionMixin requires 'config' with 'traj_token_ids'")

        # 收集基础属性
        result = {
            "hist_traj_tokenizer": hist_traj_tokenizer,
            "hist_token_start_idx": hist_token_start_idx,
            "config": config,
        }

        # 如果需要未来轨迹相关属性，进一步校验
        if require_future:
            traj_tokenizer = getattr(self, "traj_tokenizer", None)
            if traj_tokenizer is None:
                raise AttributeError("Requires 'traj_tokenizer' attribute for future trajectories")

            future_token_start_idx = getattr(self, "future_token_start_idx", None)
            if future_token_start_idx is None:
                raise AttributeError(
                    "Requires 'future_token_start_idx' attribute for future trajectories"
                )

            # 补充未来轨迹相关属性
            result.update(
                {
                    "traj_tokenizer": traj_tokenizer,
                    "future_token_start_idx": future_token_start_idx,
                }
            )

        return result

    def fuse_traj_tokens(
        self, input_ids: torch.Tensor, traj_data: dict[str, Any] | None = None
    ) -> torch.Tensor:
        """Fuse the trajectory tokens into the input ids.

        将轨迹 token 融合到 input_ids 中。

        将历史轨迹(xyz 和旋转)编码为 token，并替换 input_ids 中对应的 pad 占位符。
        如果 traj_data 中包含未来轨迹，则同时处理未来轨迹。

        Args:
            input_ids (torch.Tensor): 输入 token ids，形状 [B, n_token]。
            traj_data (dict[str, Any] | None): 包含 ego_history_xyz、ego_history_rot 等的字典。
                若为 None 或缺少历史轨迹数据，则直接返回原 input_ids。默认为 None。

        Returns:
            torch.Tensor: 融合轨迹 token 后的 input_ids，形状 [B, n_token]。
        """
        # 若无轨迹数据或缺少历史轨迹，直接返回
        if (
            traj_data is None
            or traj_data.get("ego_history_xyz") is None
            or traj_data.get("ego_history_rot") is None
        ):
            return input_ids

        # 判断是否包含未来轨迹
        has_future = "ego_future_xyz" in traj_data and traj_data["ego_future_xyz"] is not None
        # 校验所需属性并获取
        attrs = self._validate_mixin_requirements(require_future=has_future)

        # 将历史轨迹 token 化
        hist_idx = tokenize_history_trajectory(
            attrs["hist_traj_tokenizer"], traj_data, attrs["hist_token_start_idx"]
        )
        # 用历史轨迹 token 替换 input_ids 中的 history pad token
        input_ids = replace_pad_token(
            input_ids, hist_idx, attrs["config"].traj_token_ids["history"]
        )

        return input_ids


class ReasoningVLAConfig(PretrainedConfig):
    """Configuration for the ReasoningVLA model.

    推理 VLA 模型的配置类。

    继承自 transformers.PretrainedConfig，定义了 VLM 骨干、轨迹 tokenizer、
    词表扩展、数据类型、注意力实现等配置项。
    """

    model_type = "alpamayo_reasoning_vla"  # 模型类型标识

    def __init__(
        self,
        vlm_name_or_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        vlm_backend: str = "qwenvl3",
        traj_tokenizer_cfg: dict[str, Any] | None = None,
        hist_traj_tokenizer_cfg: dict[str, Any] | None = None,
        traj_vocab_size: int = 768,
        tokens_per_history_traj: int = 16,
        tokens_per_future_traj: int = 64,
        model_dtype: str = "bfloat16",
        attn_implementation: str = "flash_attention_2",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        add_special_tokens: bool = False,
        **kwargs: Any,
    ) -> None:
        """初始化 ReasoningVLAConfig。

        Args:
            vlm_name_or_path (str): VLM 预训练模型名或路径。默认为 "Qwen/Qwen3-VL-8B-Instruct"。
            vlm_backend (str): VLM 后端类型。默认为 "qwenvl3"。
            traj_tokenizer_cfg (dict[str, Any] | None): 未来轨迹 tokenizer 配置。默认为 None。
            hist_traj_tokenizer_cfg (dict[str, Any] | None): 历史轨迹 tokenizer 配置。默认为 None。
            traj_vocab_size (int): 轨迹 token 词表大小。默认为 768。
            tokens_per_history_traj (int): 每条历史轨迹的 token 数。默认为 16。
            tokens_per_future_traj (int): 每条未来轨迹的 token 数。默认为 64。
            model_dtype (str): 模型数据类型。默认为 "bfloat16"。
            attn_implementation (str): 注意力实现方式。默认为 "flash_attention_2"。
            min_pixels (int | None): 图像最小像素数。默认为 None。
            max_pixels (int | None): 图像最大像素数。默认为 None。
            add_special_tokens (bool): 是否添加全部特殊 token。默认为 False。
            **kwargs (Any): 其他传给父类的关键字参数。
        """
        super().__init__(**kwargs)

        self.vlm_name_or_path = vlm_name_or_path  # VLM 名称或路径
        self.vlm_backend = vlm_backend.lower()  # VLM 后端(小写)
        self.model_dtype = model_dtype  # 模型数据类型
        self.attn_implementation = attn_implementation  # 注意力实现方式

        self.traj_tokenizer_cfg = traj_tokenizer_cfg  # 未来轨迹 tokenizer 配置
        self.hist_traj_tokenizer_cfg = hist_traj_tokenizer_cfg  # 历史轨迹 tokenizer 配置

        self.traj_vocab_size = traj_vocab_size  # 轨迹 token 词表大小
        self.tokens_per_history_traj = tokens_per_history_traj  # 每条历史轨迹的 token 数
        self.tokens_per_future_traj = tokens_per_future_traj  # 每条未来轨迹的 token 数
        self.min_pixels = min_pixels  # 图像最小像素
        self.max_pixels = max_pixels  # 图像最大像素
        self.add_special_tokens = add_special_tokens  # 是否添加全部特殊 token

        # 初始化 VLM 相关配置(构建 processor 并设置词表、轨迹 token 索引等)
        self._initialize_vlm_config()

    def _initialize_vlm_config(self) -> None:
        """Initialize VLM-specific configuration based on backend type.

        根据 VLM 后端类型初始化 VLM 相关配置。

        主要工作:
            1. 构建 processor(含 tokenizer)。
            2. 添加轨迹离散 token(<i0>...<i{n-1}>)。
            3. 添加特殊 token。
            4. 设置 vocab_size、traj_token_start_idx、traj_token_ids。
        """
        # 若无 VLM 路径，直接返回
        if self.vlm_name_or_path is None:
            return

        # 构建 processor
        processor = self._build_processor()
        # 设置词表大小为 tokenizer 当前大小(包含新增 token)
        self.vocab_size = len(processor.tokenizer)
        # 轨迹 token 起始索引
        self.traj_token_start_idx = processor.tokenizer.traj_token_start_idx
        # 轨迹相关特殊 token 的 id 映射
        self.traj_token_ids = processor.tokenizer.traj_token_ids

    def _build_processor(self) -> AutoProcessor:
        """Build the processor with trajectory tokens.

        构建带有轨迹 token 的 processor。

        Args:
            无。

        Returns:
            AutoProcessor: 配置好的 processor，其 tokenizer 已添加轨迹 token 和特殊 token。
        """
        processor_kwargs = {}  # processor 构建参数
        # 若指定了 min_pixels，加入参数
        if self.min_pixels is not None:
            processor_kwargs["min_pixels"] = self.min_pixels
        # 若指定了 max_pixels，加入参数
        if self.max_pixels is not None:
            processor_kwargs["max_pixels"] = self.max_pixels

        # 从预训练路径加载 processor
        processor = AutoProcessor.from_pretrained(self.vlm_name_or_path, **processor_kwargs)
        tokenizer = processor.tokenizer

        # 添加离散轨迹 token: <i0>, <i1>, ..., <i{traj_vocab_size-1}>
        if self.traj_vocab_size is not None:
            discrete_tokens = [f"<i{v}>" for v in range(self.traj_vocab_size)]
            num_new_tokens = tokenizer.add_tokens(discrete_tokens)
            # 断言所有 token 都是新增的
            assert len(discrete_tokens) == num_new_tokens
            # 记录轨迹 token 的起始和结束索引
            tokenizer.traj_token_start_idx = tokenizer.convert_tokens_to_ids("<i0>")
            tokenizer.traj_token_end_idx = tokenizer.convert_tokens_to_ids(
                f"<i{self.traj_vocab_size - 1}>"
            )

        # 添加特殊 token
        if self.add_special_tokens:
            # 添加全部 SPECIAL_TOKENS
            special_tokens = list(SPECIAL_TOKENS.values())
            tokenizer.add_tokens(special_tokens, special_tokens=True)
        else:
            # 只添加 TRAJ_TOKEN 中的轨迹相关 token
            tokenizer.add_tokens(list(TRAJ_TOKEN.values()), special_tokens=True)

        # 构建 TRAJ_TOKEN 的 id 映射并保存到 tokenizer
        tokenizer.traj_token_ids = {
            k: tokenizer.convert_tokens_to_ids(v) for k, v in TRAJ_TOKEN.items()
        }

        return processor


class ReasoningVLA(PreTrainedModel, TrajectoryFusionMixin):
    """Reasoning Vision-Language-Action model.

    推理视觉-语言-动作(VLA)模型基类。

    继承自 transformers.PreTrainedModel 和 TrajectoryFusionMixin。
    组合了 VLM 骨干(默认 Qwen3-VL)、轨迹 tokenizer 等，提供:
        - VLM 骨干初始化。
        - 轨迹 tokenizer 初始化。
        - tokenizer 构建(含轨迹 token)。
        - from_pretrained_submodules 加载方法。
        - 输入/输出嵌入获取、权重绑定等。
    """

    config_class: type[ReasoningVLAConfig] = ReasoningVLAConfig  # 配置类
    base_model_prefix: str = "vlm"  # 基础模型前缀

    def __init__(
        self,
        config: ReasoningVLAConfig,
        pretrained_modules: dict[str, torch.nn.Module] | None = None,
        original_vocab_size: int | None = None,
        print_param_count: bool = True,
    ) -> None:
        """初始化 ReasoningVLA 模型。

        Args:
            config (ReasoningVLAConfig): 模型配置对象。
            pretrained_modules (dict[str, torch.nn.Module] | None): 预训练模块字典。
                若提供，会将其中的模块标记为已初始化，避免被随机权重覆盖。默认为 None。
            original_vocab_size (int | None): 原始词表大小(扩展前)。默认为 None。
            print_param_count (bool): 是否打印参数量。默认为 True。
        """
        super().__init__(config)

        # 如果提供了预训练模块，将其标记为已初始化(_is_hf_initialized=True)
        if pretrained_modules is not None:
            for module in pretrained_modules.values():
                if not isinstance(module, torch.nn.Module):
                    continue
                _recursive_setattr(module, "_is_hf_initialized", True)
        else:
            pretrained_modules = {}

        # 初始化 VLM 骨干网络
        self._initialize_vlm_backbone(config, pretrained_modules, original_vocab_size)

        # 初始化轨迹 tokenizer
        self._initialize_trajectory_tokenizers(config, pretrained_modules)

        # 构建 tokenizer(含轨迹 token 和特殊 token)
        self.tokenizer = self._build_tokenizer(config)
        # 构建特殊 token 的 id 映射
        self.special_token_ids = {
            k: self.tokenizer.convert_tokens_to_ids(v) for k, v in SPECIAL_TOKENS.items()
        }

        # 打印参数量
        if print_param_count:
            total_params = sum(p.numel() for p in self.parameters())
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            logger.info(f"Total parameters: {total_params:,}")
            logger.info(f"Trainable parameters: {trainable_params:,}")

    def _build_tokenizer(self, config: ReasoningVLAConfig) -> Any:
        """Build tokenizer with trajectory tokens.

        构建带有轨迹 token 的 tokenizer。

        Args:
            config (ReasoningVLAConfig): 模型配置。

        Returns:
            Any: 配置好的 tokenizer。
        """
        processor_kwargs = {}  # processor 构建参数
        if config.min_pixels is not None:
            processor_kwargs["min_pixels"] = config.min_pixels
        if config.max_pixels is not None:
            processor_kwargs["max_pixels"] = config.max_pixels

        # 加载 processor 并取 tokenizer
        self.processor = AutoProcessor.from_pretrained(config.vlm_name_or_path, **processor_kwargs)
        tokenizer = self.processor.tokenizer

        # 添加离散轨迹 token
        if config.traj_vocab_size is not None:
            discrete_tokens = [f"<i{v}>" for v in range(config.traj_vocab_size)]
            tokenizer.add_tokens(discrete_tokens)
            tokenizer.traj_token_start_idx = tokenizer.convert_tokens_to_ids("<i0>")

        # 添加特殊 token
        if config.add_special_tokens:
            tokenizer.add_tokens(list(SPECIAL_TOKENS.values()), special_tokens=True)
        else:
            tokenizer.add_tokens(list(TRAJ_TOKEN.values()), special_tokens=True)

        # 构建 TRAJ_TOKEN 的 id 映射
        tokenizer.traj_token_ids = {
            k: tokenizer.convert_tokens_to_ids(v) for k, v in TRAJ_TOKEN.items()
        }

        return tokenizer

    def _initialize_vlm_backbone(
        self,
        config: ReasoningVLAConfig,
        pretrained_modules: dict[str, Any],
        original_vocab_size: int | None = None,
    ) -> None:
        """Initialize the VLM backbone based on configuration.

        根据配置初始化 VLM 骨干网络。

        如果 pretrained_modules 中包含 "vlm"，则直接复用；否则根据后端初始化(目前支持 qwenvl3)。

        Args:
            config (ReasoningVLAConfig): 模型配置。
            pretrained_modules (dict[str, Any]): 预训练模块字典。
            original_vocab_size (int | None): 原始词表大小。默认为 None。
        """
        if "vlm" in pretrained_modules:
            # 复用预训练的 vlm
            self.vlm = pretrained_modules["vlm"]
            self.original_vocab_size = original_vocab_size
        else:
            # 根据后端初始化(目前仅支持 qwenvl3)
            self._initialize_qwenvl3_vlm(config)

    def _initialize_qwenvl3_vlm(self, config: ReasoningVLAConfig) -> None:
        """Initialize Qwen3-VL VLM backbone.

        Qwen3-VL uses Qwen3VLForConditionalGeneration from transformers.
        See: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct

        初始化 Qwen3-VL VLM 骨干网络。

        Qwen3-VL 使用 transformers 的 Qwen3VLForConditionalGeneration。
        参考: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct

        Args:
            config (ReasoningVLAConfig): 模型配置。
        """
        # 从预训练路径加载 VLM 配置
        vlm_config = Qwen3VLConfig.from_pretrained(
            config.vlm_name_or_path,
            dtype=config.model_dtype,
            attn_implementation=config.attn_implementation,
        )
        # 保存原始词表大小(扩展前)
        self.original_vocab_size = vlm_config.text_config.vocab_size
        # 更新词表大小为扩展后的大小(含轨迹 token)
        vlm_config.text_config.vocab_size = config.vocab_size
        vlm_config.vocab_size = config.vocab_size
        # 根据 config 实例化 VLM(随机初始化，需后续加载权重)
        self.vlm = Qwen3VLForConditionalGeneration(vlm_config)

    def _initialize_trajectory_tokenizers(
        self, config: ReasoningVLAConfig, pretrained_modules: dict[str, Any]
    ) -> None:
        """Initialize trajectory tokenizers.

        初始化轨迹 tokenizer(包括未来轨迹 tokenizer 和历史轨迹 tokenizer)。

        Args:
            config (ReasoningVLAConfig): 模型配置。
            pretrained_modules (dict[str, Any]): 预训练模块字典。
        """
        # 初始化未来轨迹 tokenizer
        if "traj_tokenizer" in pretrained_modules:
            # 复用预训练的
            self.traj_tokenizer = pretrained_modules["traj_tokenizer"]
        elif config.traj_tokenizer_cfg is not None:
            # 通过 hydra 实例化(load_weights=False 表示不加载权重)
            self.traj_tokenizer = hyu.instantiate(config.traj_tokenizer_cfg, load_weights=False)
        else:
            # 不使用未来轨迹 tokenizer
            self.traj_tokenizer = None

        # 初始时，未来与历史 token 起始索引都为配置中的 traj_token_start_idx
        self.future_token_start_idx = self.hist_token_start_idx = config.traj_token_start_idx

        # 初始化历史轨迹 tokenizer
        if config.hist_traj_tokenizer_cfg is not None:
            # 通过 hydra 实例化独立的历史 tokenizer
            self.hist_traj_tokenizer = hyu.instantiate(config.hist_traj_tokenizer_cfg)
            # 若同时存在未来 tokenizer，则历史 token 起始索引要加上未来 tokenizer 的词表大小
            if self.traj_tokenizer is not None:
                self.hist_token_start_idx += self.traj_tokenizer.vocab_size
        else:
            # 否则历史 tokenizer 复用未来 tokenizer
            self.hist_traj_tokenizer = self.traj_tokenizer

    @classmethod
    def from_pretrained_submodules(
        cls,
        config: ReasoningVLAConfig,
    ) -> "ReasoningVLA":
        """Load submodules with pretrained submodules and initialize the model.

        通过预训练子模块加载并初始化模型。

        流程:
            1. 加载预训练 VLM 并调整词表大小。
            2. (可选)加载预训练轨迹 tokenizer。
            3. 调用 cls 构造函数初始化完整模型。

        Args:
            config (ReasoningVLAConfig): 模型配置。

        Returns:
            ReasoningVLA: 初始化后的模型实例。
        """
        pretrained_modules = {}  # 预训练模块字典

        # 1. 加载预训练 VLM
        vlm = Qwen3VLForConditionalGeneration.from_pretrained(
            config.vlm_name_or_path,
            dtype=config.model_dtype,
            attn_implementation=config.attn_implementation,
        )

        # 保存原始词表大小
        original_vocab_size = vlm.config.text_config.vocab_size
        # 调整词表嵌入大小以适配扩展后的词表
        vlm.resize_token_embeddings(config.vocab_size)
        # 更新配置中的词表大小
        vlm.config.text_config.vocab_size = config.vocab_size
        vlm.config.vocab_size = config.vocab_size
        pretrained_modules["vlm"] = vlm

        # 2. (可选)加载预训练轨迹 tokenizer
        if config.traj_tokenizer_cfg is not None:
            traj_tokenizer = hyu.instantiate(config.traj_tokenizer_cfg)
            pretrained_modules["traj_tokenizer"] = traj_tokenizer

        # 3. 调用构造函数初始化模型
        return cls(
            config,
            pretrained_modules=pretrained_modules,
            original_vocab_size=original_vocab_size,
        )

    def get_output_embeddings(self) -> torch.nn.Module:
        """Get the output embeddings of the model.

        获取模型的输出嵌入层(lm_head)。

        Returns:
            torch.nn.Module: VLM 的输出嵌入层。
        """
        return self.vlm.get_output_embeddings()

    def get_input_embeddings(self) -> torch.nn.Module:
        """Get the input embeddings of the model.

        获取模型的输入嵌入层(embed_tokens)。

        Returns:
            torch.nn.Module: VLM 语言模型的 embed_tokens 层。
        """
        return self.vlm.language_model.embed_tokens

    def tie_weights(self) -> None:
        """Delegate weight tying to the nested VLM model.

        将权重绑定委托给内嵌的 VLM 模型。

        Returns:
            None
        """
        if hasattr(self.vlm, "tie_weights"):
            self.vlm.tie_weights()
