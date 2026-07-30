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
# 本文件实现了 Alpamayo R1 推理 VLA(Vision-Language-Action)模型的核心推理类。
# 主要包含以下组件：
#   1. ExpertLogitsProcessor: logits 处理器，用于屏蔽离散轨迹 token 的 logits，
#      使专家模型只关注文本/CoT(Chain-of-Thought)生成。
#   2. AlpamayoR1: 推理 VLA 模型的主类，继承自 ReasoningVLA。
#      它组合了 VLM(视觉语言模型)骨干、专家模型、扩散模型、动作空间等组件，
#      实现了从输入数据到预测轨迹的完整推理流程。
#
# 整体推理流程:
#   1. 将历史轨迹 token 融合到输入 ids 中。
#   2. 运行 VLM 自回归生成，得到 prompt 的 KV 缓存(prefill)。
#   3. 在生成的位置上，使用扩散模型采样动作(action)。
#   4. 通过 action_in_proj 投影噪声动作到专家 token 嵌入。
#   5. 调用专家模型(复用 prompt 缓存)预测噪声/向量场。
#   6. 通过 action_out_proj 将隐藏状态映射回动作空间。
#   7. 将动作转换为轨迹(xyz 和旋转)输出。

import copy
import logging
from typing import Any

import einops
import hydra.utils as hyu
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, StoppingCriteriaList
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from alpamayo_r1.action_space import ActionSpace
from alpamayo_r1.models.base_model import ReasoningVLA
from alpamayo_r1.config import AlpamayoR1Config
from alpamayo_r1.diffusion.base import BaseDiffusion
from alpamayo_r1.models.token_utils import (
    StopAfterEOS,
    extract_text_tokens,
    replace_padding_after_eos,
    to_special_token,
)

# 模块级 logger，用于记录日志
logger = logging.getLogger(__name__)


class ExpertLogitsProcessor(LogitsProcessor):
    """Masks out the logits for discrete trajectory tokens.

    屏蔽离散轨迹 token 的 logits 处理器。

    在 VLM 自回归生成时，将轨迹 token 对应的 logits 设为 -inf，
    使得采样时不会生成离散轨迹 token，从而专注于生成文本/CoT 内容。

    属性:
        traj_token_offset (int): 轨迹 token 在词表中的起始偏移量。
        traj_vocab_size (int): 轨迹 token 的词表大小。
    """

    def __init__(self, traj_token_offset: int, traj_vocab_size: int):
        """Initialize the ExpertLogitsProcessor.

        初始化 ExpertLogitsProcessor。

        Args:
            traj_token_offset (int): 轨迹 token 的偏移量(在词表中的起始索引)。
            traj_vocab_size (int): 轨迹 token 的词表大小。
        """
        super().__init__()
        self.traj_token_offset = traj_token_offset  # 轨迹 token 起始索引
        self.traj_vocab_size = traj_vocab_size  # 轨迹 token 数量

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Call the ExpertLogitsProcessor to mask out the logits for discrete trajectory tokens.

        The discrete trajectory tokens are not used for the expert model thus masking them out for
        better CoC generation.

        调用 logits 处理器，屏蔽离散轨迹 token 的 logits。

        离散轨迹 token 不用于专家模型，因此屏蔽它们以获得更好的 CoT 生成。

        Args:
            input_ids (torch.LongTensor): 输入 token ids，形状 (B, L)。
            scores (torch.FloatTensor): logits 张量，形状 (B, vocab_size)。

        Returns:
            torch.FloatTensor: 修改后的 scores 张量，轨迹 token 位置被设为 -inf。
        """
        # 将 scores 中 [offset, offset+vocab_size) 范围内的 logits 设为 -inf
        # 这样 softmax 后这些 token 的概率为 0，不会被采样到
        scores[:, self.traj_token_offset : self.traj_token_offset + self.traj_vocab_size] = float(
            "-inf"
        )
        return scores


class AlpamayoR1(ReasoningVLA):
    """Expert model for reasoning VLA.

    Alpamayo R1 推理 VLA 的专家模型。

    该模型在 ReasoningVLA 基础上增加了专家(expert)模型和扩散(diffusion)模型，
    用于在 VLM 生成 prompt 后，通过扩散过程在动作空间中采样轨迹。

    主要组件:
        - vlm: 视觉语言模型骨干(继承自父类)。
        - expert: 专家模型，复用 VLM 的 KV 缓存对动作 token 做去噪。
        - action_space: 动作空间定义，负责动作与轨迹的相互转换。
        - diffusion: 扩散模型，用于在动作空间中采样。
        - action_in_proj: 动作输入投影，将噪声动作投影到专家 token 嵌入。
        - action_out_proj: 动作输出投影，将专家隐藏状态映射回动作空间。
    """

    config_class: type[AlpamayoR1Config] = AlpamayoR1Config  # 配置类
    base_model_prefix = "vlm"  # 基础模型前缀，用于权重加载

    def __init__(
        self,
        config: AlpamayoR1Config,
        pretrained_modules: dict[str, torch.nn.Module] | None = None,
        original_vocab_size: int | None = None,
    ):
        """初始化 AlpamayoR1 模型。

        Args:
            config (AlpamayoR1Config): 模型配置对象。
            pretrained_modules (dict[str, torch.nn.Module] | None): 预训练模块字典。
                若提供，则复用其中的模块(如 vlm)。默认为 None。
            original_vocab_size (int | None): 原始词表大小(扩展轨迹 token 前)。默认为 None。
        """
        # 调用父类初始化，print_param_count=False 不打印参数量
        super().__init__(config, pretrained_modules, original_vocab_size, print_param_count=False)

        # 专家模型只需要 text config，深拷贝 VLM 的 text_config
        expert_config = copy.deepcopy(self.vlm.config.text_config)
        # 如果配置中提供了专家模型的覆盖项，逐项设置到 expert_config
        if config.expert_cfg is not None:
            for key, value in config.expert_cfg.items():
                setattr(expert_config, key, value)
        # 根据 expert_config 创建专家模型
        self.expert = AutoModel.from_config(expert_config)
        # 专家模型不需要 embed_tokens(因为输入直接用 inputs_embeds)，删除以节省显存
        del self.expert.embed_tokens

        # 实例化动作空间(通过 hydra instantiate)
        self.action_space: ActionSpace = hyu.instantiate(config.action_space_cfg)
        # 实例化扩散模型，传入动作空间的维度作为 x_dims
        self.diffusion: BaseDiffusion = hyu.instantiate(
            config.diffusion_cfg,
            x_dims=self.action_space.get_action_space_dims(),
        )

        # 实例化动作输入投影模块，输出维度为专家模型的 hidden_size
        self.action_in_proj = hyu.instantiate(
            config.action_in_proj_cfg,
            in_dims=self.action_space.get_action_space_dims(),
            out_dim=expert_config.hidden_size,
        )
        # 实例化动作输出投影模块，将专家 hidden_size 映射回动作维度(最后一维)
        self.action_out_proj = hyu.instantiate(
            config.action_out_proj_cfg,
            in_features=expert_config.hidden_size,
            out_features=self.action_space.get_action_space_dims()[-1],
        )

        # 将动作相关模块转换为与专家模型相同的数据类型
        expert_dtype = self.expert.dtype
        if self.config.keep_same_dtype:
            self.diffusion = self.diffusion.to(dtype=expert_dtype)
            self.action_in_proj = self.action_in_proj.to(dtype=expert_dtype)
            self.action_out_proj = self.action_out_proj.to(dtype=expert_dtype)

        # 调用 post_init 完成初始化(如权重初始化等)
        self.post_init()

    def sample_trajectories_from_data_with_vlm_rollout(
        self,
        data: dict[str, Any],
        top_p: float = 0.98,
        top_k: int | None = None,
        temperature: float = 0.6,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample trajectories from the data with VLM rollout.

        通过 VLM rollout 从数据中采样轨迹。

        完整流程:
            1. 将历史轨迹 token 融合到 input_ids。
            2. 运行 VLM 自回归生成，得到 KV 缓存(prefill)。
            3. 在生成位置上，使用扩散模型采样动作。
            4. 将动作转换为轨迹(xyz 和旋转)。

        Args:
            data (dict[str, Any]): 输入数据字典，包含 ego_history_xyz、ego_history_rot、
                tokenized_data 等。
            top_p (float): top-p 采样阈值。默认为 0.98。
            top_k (int | None): top-k 采样阈值，None 表示不使用。默认为 None。
            temperature (float): 采样温度。默认为 0.6。
            num_traj_samples (int): 每个输入的轨迹采样数。默认为 6。
            num_traj_sets (int): 轨迹集数。默认为 1。
            diffusion_kwargs (dict[str, Any] | None): 扩散采样额外参数。默认为 None。
            *args (Any): 可变位置参数。
            **kwargs (Any): 可变关键字参数，可包含 max_generation_length、return_extra 等。

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - pred_xyz: 预测的 xyz 位置。
                - pred_rot: 预测的旋转。
                - logprob: 对数概率(此处实际可能返回 extra 字典，取决于 return_extra)。
        """
        # 总采样数 = 每个输入的采样数 * 集数
        n_samples_total = num_traj_samples * num_traj_sets
        # 从数据中取出历史轨迹
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]
        # 解包形状: B=batch, n_traj_group=轨迹组数, _, _=其余维度
        B, n_traj_group, _, _ = ego_history_xyz.shape
        # 推理时只支持一个轨迹组
        assert n_traj_group == 1, "Only one trajectory group is supported for inference."
        # 取出 tokenized_data 并弹出 input_ids
        tokenized_data = data["tokenized_data"]
        input_ids = tokenized_data.pop("input_ids")
        # 构建用于轨迹 token 融合的数据字典
        traj_data_vlm = {
            "ego_history_xyz": ego_history_xyz,
            "ego_history_rot": ego_history_rot,
        }
        # 将历史轨迹 token 融合(替换)到 input_ids 中的占位符位置
        input_ids = self.fuse_traj_tokens(input_ids, traj_data_vlm)
        # 获取设备
        device = input_ids.device

        # 1) 运行 VLM 的自回归生成
        # 最大生成长度，优先从 kwargs 取，否则用配置中的 tokens_per_future_traj
        max_generation_length = kwargs.get(
            "max_generation_length", self.config.tokens_per_future_traj
        )
        # 配置生成参数
        generation_config = self.vlm.generation_config
        generation_config.top_p = top_p  # top-p 采样
        generation_config.temperature = temperature  # 温度
        generation_config.do_sample = True  # 启用采样
        generation_config.num_return_sequences = num_traj_samples  # 每个输入返回的序列数
        generation_config.max_new_tokens = max_generation_length  # 最大新 token 数
        generation_config.output_logits = True  # 输出 logits
        generation_config.return_dict_in_generate = True  # 返回字典形式
        generation_config.top_k = top_k  # top-k 采样
        generation_config.pad_token_id = self.tokenizer.pad_token_id  # pad token id

        # 使用自定义停止准则: 在 EOS 后再生成一个 token 就停止
        # 因为 KV 缓存在生成下一个 token 时才会更新
        eos_token_id = self.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))
        stopping_criteria = StoppingCriteriaList([StopAfterEOS(eos_token_id=eos_token_id)])
        # logits 处理器: 屏蔽离散轨迹 token，避免生成它们
        logits_processor = LogitsProcessorList(
            [
                ExpertLogitsProcessor(
                    traj_token_offset=self.config.traj_token_start_idx,
                    traj_vocab_size=self.config.traj_vocab_size,
                )
            ]
        )
        # 执行 VLM 生成
        vlm_outputs = self.vlm.generate(
            input_ids=input_ids,
            generation_config=generation_config,
            stopping_criteria=stopping_criteria,
            logits_processor=logits_processor,
            **tokenized_data,
        )
        # 保存 rope_deltas(用于位置 id 修正)，VLM 在生成时会更新它
        vlm_outputs.rope_deltas = self.vlm.model.rope_deltas

        # 手动将 EOS 之后的 token 替换为 padding(因为 num_return_sequences>1 时会有 padding)
        vlm_outputs.sequences = replace_padding_after_eos(
            token_ids=vlm_outputs.sequences,
            eos_token_id=eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        # 获取 prompt 的 KV 缓存(prefill 后的 past_key_values)
        prompt_cache = vlm_outputs.past_key_values
        # prefill 序列长度(缓存中的 token 数)
        prefill_seq_len = prompt_cache.get_seq_length()

        # 为每个序列寻找 <traj_future_start> token 的位置，找不到则用最后一个 token
        b_star = vlm_outputs.sequences.shape[0]  # 实际 batch = B * num_traj_samples
        # 构建 traj_future_start 的掩码
        traj_future_start_mask = vlm_outputs.sequences == eos_token_id
        # [b_star], True 表示该序列包含 <traj_future_start>
        has_traj_future_start = traj_future_start_mask.any(dim=1)
        # 对未找到 <traj_future_start> 的序列记录警告
        for i in range(b_star):
            if not has_traj_future_start[i]:
                logger.warning(
                    f"No <traj_future_start> token found in the generated sequences for sequence {i}"
                )
        # [b_star], <traj_future_start> 首次出现的位置(若无则为 0，后续会被覆盖)
        traj_future_start_positions = traj_future_start_mask.int().argmax(dim=1)
        # 默认位置: 序列最后一个 token
        last_token_positions = torch.full(
            (b_star,), vlm_outputs.sequences.shape[1] - 1, device=device
        )
        # 根据是否找到 <traj_future_start> 选择有效位置
        valid_token_pos_id = torch.where(
            has_traj_future_start, traj_future_start_positions, last_token_positions
        )
        # 注意 vlm_outputs.sequences 已包含 input_ids，所以不需要再加 input_ids 长度
        # offset 表示未来 token 在序列中的起始位置
        offset = valid_token_pos_id + 1

        # 修改 position_ids 以去除 padding token 的影响
        # n_diffusion_tokens = 每条轨迹的 token 数(动作空间第一维)
        n_diffusion_tokens = self.action_space.get_action_space_dims()[0]
        # 生成基础位置 id: [0, 1, ..., n_diffusion_tokens-1]
        position_ids = torch.arange(n_diffusion_tokens, device=device)
        # 扩展为 (3, b_star, n_diffusion_tokens)，3 维可能是为了对齐某种注意力格式
        position_ids = einops.repeat(position_ids, "l -> 3 b l", b=b_star).clone()
        # delta = rope_deltas + offset，用于修正位置 id
        delta = vlm_outputs.rope_deltas + offset[:, None]
        # 将 delta 加到 position_ids 上
        position_ids += delta.to(position_ids.device)

        # 修改 attention_mask 以去除 padding token 的影响
        # 形状: (b_star, 1, n_diffusion_tokens, prefill_seq_len + n_diffusion_tokens)
        attention_mask = torch.zeros(
            (b_star, 1, n_diffusion_tokens, prompt_cache.get_seq_length() + n_diffusion_tokens),
            dtype=torch.float32,
            device=device,
        )
        # 对每个序列，将 padding 位置(在 offset 之前、prefill 之后)的注意力设为最小值
        for i in range(b_star):
            attention_mask[i, :, :, offset[i] : -n_diffusion_tokens] = torch.finfo(
                attention_mask.dtype
            ).min

        # 专家模型前向的额外参数
        forward_kwargs = {}
        # 如果配置启用了非因果注意力，则传入 is_causal=False
        if self.config.expert_non_causal_attention:
            forward_kwargs["is_causal"] = False

        # 2) 定义去噪步函数 step_fn，输入为噪声动作 x 和时间步 t，输出预测的噪声/向量场
        def step_fn(
            x: torch.Tensor,
            t: torch.Tensor,
        ) -> torch.Tensor:
            # x: (B*, *action_dim) 噪声动作
            # t: 与 x 前导维度可广播的时间步
            b_star = x.shape[0]
            # 将噪声动作投影为专家模型的 token 嵌入(对应 n 个未来 token)
            # 期望形状: (b*, n_token_per_traj, hidden_size)
            future_token_embeds = self.action_in_proj(x, t)
            # 若输出是 2 维，则 reshape 为 (b*, n_diffusion_tokens, hidden_size)
            if future_token_embeds.dim() == 2:
                future_token_embeds = future_token_embeds.view(b_star, n_diffusion_tokens, -1)

            # 运行专家模型，复用 prompt 缓存，只对未来 token 做前向
            expert_out_base = self.expert(
                inputs_embeds=future_token_embeds,
                position_ids=position_ids,
                past_key_values=prompt_cache,
                attention_mask=attention_mask,
                use_cache=True,
                **forward_kwargs,
            )
            # 裁剪 prompt 缓存，移除新加入的 token(保持 prefill 长度，便于下一轮去噪复用)
            prompt_cache.crop(prefill_seq_len)
            # 取最后一层隐藏状态: (b*, Tf, hidden_size)
            last_hidden = expert_out_base.last_hidden_state
            # 只取最后 n_diffusion_tokens 个 token 的隐藏状态
            last_hidden = last_hidden[:, -n_diffusion_tokens:]
            # 通过 action_out_proj 映射回动作空间，并 reshape 为 (b*, Tf, C_action)
            # 输出为预测的噪声/向量场
            pred = self.action_out_proj(last_hidden).view(
                -1, *self.action_space.get_action_space_dims()
            )  # (b*, Tf, C_action) -> noise/vector field
            return pred

        # 3) 在动作空间中执行扩散采样，支持每个输入多个采样
        total_batch = B * n_samples_total  # 总 batch
        if diffusion_kwargs is None:
            diffusion_kwargs = {}

        # 调用扩散模型的 sample 方法，step_fn 作为去噪网络
        sampled_action = self.diffusion.sample(
            batch_size=total_batch,
            step_fn=step_fn,
            device=device,
            return_all_steps=False,
            **diffusion_kwargs,
        )

        # 将历史轨迹在 batch 维重复，以对齐 num_traj_samples
        # 取每个 batch 的最后一条历史轨迹
        hist_xyz_rep = einops.repeat(
            ego_history_xyz[:, -1], "b ... -> (b n) ...", n=n_samples_total
        )
        hist_rot_rep = einops.repeat(
            ego_history_rot[:, -1], "b ... -> (b n) ...", n=n_samples_total
        )

        # 将采样的动作转换为轨迹(xyz 和旋转)
        pred_xyz, pred_rot = self.action_space.action_to_traj(
            sampled_action, hist_xyz_rep, hist_rot_rep
        )

        # 4) reshape 为 (B, num_traj_samples, n_traj, ...)
        # ns=num_traj_sets, nj=num_traj_samples
        pred_xyz = einops.rearrange(
            pred_xyz, "(b ns nj) ... -> b ns nj ...", ns=num_traj_sets, nj=num_traj_samples
        )
        pred_rot = einops.rearrange(
            pred_rot, "(b ns nj) ... -> b ns nj ...", ns=num_traj_sets, nj=num_traj_samples
        )

        # 返回 VLM 生成的文本 token(如果 return_extra=True)
        if kwargs.get("return_extra", False):
            # 从 VLM 输出序列中提取文本 token(cot, meta_action, answer 等)
            extra = extract_text_tokens(self.tokenizer, vlm_outputs.sequences)
            # 将文本 token reshape 为 [B, ns, nj] 以匹配轨迹形状
            for text_tokens in extra.keys():
                extra[text_tokens] = np.array(extra[text_tokens]).reshape(
                    [input_ids.shape[0], num_traj_sets, num_traj_samples]
                )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot


# 注册 AlpamayoR1Config 和 AlpamayoR1 到 transformers 的 AutoConfig/AutoModel
AutoConfig.register("alpamayo_r1", AlpamayoR1Config)
AutoModel.register(AlpamayoR1Config, AlpamayoR1)
