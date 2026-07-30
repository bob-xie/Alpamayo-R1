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
# 本文件提供了 Alpamayo R1 模型中与 token 处理相关的工具函数和类。
# 主要包含以下组件：
#   1. to_special_token: 将 token 名转换为 <|token|> 形式的特殊 token 字符串。
#   2. extract_traj_tokens: 从输出 token 中向量化地提取未来轨迹 token。
#   3. extract_between_special_tokens: 从解码字符串中提取两个特殊 token 之间的内容。
#   4. extract_text_tokens: 从输出 token 中提取文本内容(cot、meta_action、answer 等)。
#   5. StopAfterEOS: 自定义停止准则，在生成 EOS 后再生成一个 token 即停止。
#   6. replace_padding_after_eos: 将 EOS 之后的 token 替换为 padding token。

import logging

import torch
from transformers import AutoTokenizer, StoppingCriteria

# 模块级 logger
logger = logging.getLogger(__name__)


def to_special_token(token: str) -> str:
    """Convert a token to a special token.

    将 token 名转换为特殊 token 字符串。

    例如: "cot_start" -> "<|cot_start|>"

    Args:
        token (str): token 名称(不含 <| |> 包裹)。

    Returns:
        str: 包裹后的特殊 token 字符串 "<|token|>"。
    """
    return "<|" + token + "|>"


def extract_traj_tokens(
    output_tokens: torch.Tensor,
    special_token_ids: dict[str, int],
    tokens_per_future_traj: int,
    future_token_start_idx: int,
    traj_tokenizer_vocab_size: int,
) -> torch.Tensor:
    """Extract the trajectory tokens from the output tokens (parallel/vectorized version).

    This is a fully vectorized implementation that processes all batches in parallel
    without looping over the batch dimension.

    The output tokens to be [...<|cot_end|><|meta_action_start|>...<meta_action_end>
        <|future_traj_start|>]<|future_traj|>...<|future_traj_end|>.

    从输出 token 中提取未来轨迹 token(并行/向量化版本)。

    这是一个完全向量化的实现，所有 batch 并行处理，不循环 batch 维度。
    提取 <traj_future_start> 与 <traj_future_end> 之间的轨迹 token，
    并减去 future_token_start_idx 使其归零到 [0, traj_tokenizer_vocab_size) 范围。

    输出 token 的形式为:
        [...<|cot_end|><|meta_action_start|>...<meta_action_end>
        <|future_traj_start|>]<|future_traj|>...<|future_traj_end|>

    Args:
        output_tokens (torch.Tensor): 输出 token，形状 [B, L]。
        special_token_ids (dict[str, int]): 特殊 token 名到 id 的映射字典，
            需包含 "traj_future_start" 和 "traj_future_end"。
        tokens_per_future_traj (int): 期望的轨迹 token 数量。
        future_token_start_idx (int): 轨迹 token 在词表中的起始索引。
        traj_tokenizer_vocab_size (int): 轨迹 tokenizer 的词表大小。

    Returns:
        torch.Tensor: 提取的轨迹 token，形状 [B, tokens_per_future_traj]。
    """
    batch_size, seq_len = output_tokens.shape  # batch size 和序列长度
    device = output_tokens.device  # 设备

    # Initialize output tensor
    # 初始化输出张量，全 0，形状 [B, tokens_per_future_traj]
    traj_tokens = torch.zeros(
        (batch_size, tokens_per_future_traj), dtype=output_tokens.dtype, device=device
    )

    # For each batch, find the first occurrence of end token
    # If no end token, use seq_len as the end position
    # 构建结束 token (traj_future_end) 的掩码
    end_mask = output_tokens == special_token_ids["traj_future_end"]
    # 找到每个序列中结束 token 的首次出现位置；若无则用 seq_len
    end_positions = torch.where(
        end_mask.any(dim=1),
        end_mask.int().argmax(dim=1),
        torch.full((batch_size,), seq_len, dtype=torch.long, device=device),
    )

    # For each batch, find the last occurrence of start token
    # We reverse the sequence to find the last occurrence
    # 构建起始 token (traj_future_start) 的掩码
    start_mask = output_tokens == special_token_ids["traj_future_start"]
    # 翻转序列以找到最后一次出现的位置
    start_mask_reversed = torch.flip(start_mask, dims=[1])
    # 翻转后首次出现的位置
    last_start_positions_reversed = start_mask_reversed.int().argmax(dim=1)
    # 还原为原始序列中的位置
    start_positions = seq_len - 1 - last_start_positions_reversed
    # 若无起始 token，则置为 -1
    start_positions = torch.where(
        start_mask.any(dim=1),
        start_positions,
        torch.full((batch_size,), -1, dtype=torch.long, device=device),
    )

    # Create a range tensor for indexing [B, seq_len]
    # 创建位置索引张量 [B, seq_len]，用于构建有效区间掩码
    range_tensor = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    # 有效位置: 在 start_positions 之后且在 end_positions 之前
    valid_mask = (range_tensor > start_positions.unsqueeze(1)) & (
        range_tensor < end_positions.unsqueeze(1)
    )
    # 在无效位置填 0
    extracted_tokens = torch.where(valid_mask, output_tokens, torch.zeros_like(output_tokens))

    # Check for mismatches in token count
    # 检查 token 数量是否与期望一致，不一致则记录警告
    n_valid_tokens = valid_mask.sum(dim=1)
    mismatch_mask = n_valid_tokens != tokens_per_future_traj
    if mismatch_mask.any():
        for idx in mismatch_mask.nonzero(as_tuple=True)[0]:
            logger.warning(
                f"Batch {idx}: Number of tokens is not equal to the expected number. "
                f"Expected: {tokens_per_future_traj}, Got: {n_valid_tokens[idx].item()}."
            )

    # Only gather from positions where we have valid tokens and within our output size
    # 通过 cumsum 计算每个有效 token 在输出中的位置索引(从 0 开始)
    cumsum_indices = torch.cumsum(valid_mask.int(), dim=1) - 1
    # 只取前 tokens_per_future_traj 个有效 token
    output_mask = valid_mask & (cumsum_indices < tokens_per_future_traj)

    if output_mask.any():
        # 构建 batch 索引，形状 [B, seq_len]
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, seq_len)
        # 取出有效位置的输出索引、batch id 和 token 值
        output_positions = cumsum_indices[output_mask]
        batch_ids = batch_indices[output_mask]
        token_values = extracted_tokens[output_mask]
        # 减去起始索引，归零到 [0, traj_tokenizer_vocab_size)
        token_values = token_values - future_token_start_idx

        # Check for invalid tokens
        # 检查是否有越界的 token
        invalid_tokens = (token_values < 0) | (token_values > traj_tokenizer_vocab_size)
        if invalid_tokens.any():
            logger.warning(f"Invalid token ids found in {invalid_tokens.sum().item()} positions.")

        # Clamp to valid range
        # 裁剪到合法范围 [0, traj_tokenizer_vocab_size-1]
        token_values = torch.clamp(token_values, min=0, max=traj_tokenizer_vocab_size - 1)
        # 将 token 值写入输出张量的对应位置
        traj_tokens[batch_ids, output_positions] = token_values

    return traj_tokens


def extract_between_special_tokens(decoded_batch: list[str], token: str) -> list[str]:
    """Extract text between special tokens.

    从解码字符串中提取两个特殊 token 之间的内容。

    提取 <|token_start|> 与 <|token_end|> 之间的文本。
    若不存在结束 token，返回空字符串；若不存在起始 token，则取结束 token 之前的全部内容。

    Args:
        decoded_batch (list[str]): 已解码的字符串列表。
        token (str): 特殊 token 的名称(不含 _start/_end 后缀)。

    Returns:
        list[str]: 提取的字符串列表，长度与 decoded_batch 相同。
    """
    # 构建起始和结束的特殊 token 字符串
    start_token = to_special_token(f"{token}_start")
    end_token = to_special_token(f"{token}_end")

    out: list[str] = []  # 结果列表
    apnd = out.append  # 缓存 append 方法以提升性能
    for s in decoded_batch:
        # 以结束 token 分割，取其前的部分
        before_end, sep, _ = s.partition(end_token)
        if not sep:
            # 若无结束 token，追加空字符串
            apnd("")
            continue
        # 在结束 token 之前的内容中，找最后一个起始 token
        i = before_end.rfind(start_token)
        if i != -1:
            # 找到起始 token，取其之后的内容并去除首尾空白
            apnd(before_end[i + len(start_token) :].strip())
        else:
            # 未找到起始 token，取结束 token 之前的全部内容
            apnd(before_end.strip())
    return out


def extract_text_tokens(
    tokenizer: AutoTokenizer, output_tokens: torch.Tensor
) -> dict[str, list[str]]:
    """Extract text tokens (e.g., cot, meta_action, question, answers) from the output tokens.

    从输出 token 中提取文本内容(cot、meta_action、answer 等)。

    先将 token 解码为字符串，再分别提取 cot、meta_action、answer 等特殊 token 之间的内容。

    Args:
        output_tokens (torch.Tensor): 输出 token，形状 [B*ns*nj, L]。
            (注: 此处 tokenizer 参数虽未在原 docstring 中列出，但为必填参数)

    Returns:
        dict[str, list[str]]: 包含所有文本数据的字典，键为 token 名(cot/meta_action/answer)，
            值为对应文本列表。
    """
    # decode the batch of tokens into strings
    # 将 token 批量解码为字符串(保留特殊 token)
    decoded_batch = tokenizer.batch_decode(output_tokens, skip_special_tokens=False)

    # 需要提取的文本 token 类型
    extract_tokens = ["cot", "meta_action", "answer"]
    extracted_text = {}  # 存放提取结果
    # 对每种 token 类型，提取其 start/end 之间的内容
    for token in extract_tokens:
        extracted_text[token] = extract_between_special_tokens(decoded_batch, token)
    return extracted_text


class StopAfterEOS(StoppingCriteria):
    """Stopping criteria that stops the generation after one more token is generated
    after the first EOS token is generated.

    自定义停止准则: 在生成第一个 EOS token 后，再生成一个 token 即停止生成。

    这样设计是因为 KV 缓存在生成下一个 token 时才会更新，
    所以需要多生成一个 token 以确保 EOS 的 KV 被正确缓存。

    属性:
        eos_token_id (int): EOS token 的 id。
        eos_found (torch.Tensor | None): 形状 [B] 的布尔张量，标记每个序列是否已找到 EOS。
    """

    def __init__(self, eos_token_id: int):
        """Args:
        eos_token_id (int): The EOS token ID.

        初始化停止准则。

        Args:
            eos_token_id (int): EOS token 的 id。
        """
        self.eos_token_id = eos_token_id  # EOS token id
        self.eos_found = None  # 延迟初始化，首次调用时根据 batch 大小创建

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        """Call the stopping criteria.

        调用停止准则。

        逻辑:
            1. 首次调用时初始化 eos_found 张量。
            2. 若所有序列都已找到 EOS，则停止。
            3. 检查最新生成的 token 是否为 EOS，更新 eos_found。
            4. 返回 False(继续生成)，由外部根据 eos_found 决定是否在下一轮停止。

        Args:
            input_ids (torch.LongTensor): 输入 token ids，形状 [B, L]。
            scores (torch.FloatTensor): scores，形状 [B, L, vocab_size]。
            **kwargs: 其他关键字参数。

        Returns:
            bool: 是否停止生成。True 表示停止。
        """
        batch_size = input_ids.shape[0]  # batch size

        # Initialize tracking on first call
        # 首次调用时初始化 eos_found 跟踪张量
        if self.eos_found is None:
            self.eos_found = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

        # 若所有序列都已找到 EOS，则停止生成
        if self.eos_found.all():
            return True

        # Check which sequences have EOS in the last generated token
        # 检查最新生成的 token(最后一列)是否为 EOS
        last_tokens = input_ids[:, -1]
        current_has_eos = last_tokens == self.eos_token_id

        # Update which sequences just found EOS
        # 更新 eos_found: 任一序列找到 EOS 后标记为 True
        self.eos_found = self.eos_found | current_has_eos
        # 返回 False 表示本轮不停止(允许再生成一个 token)
        return False


def replace_padding_after_eos(
    token_ids: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
) -> torch.Tensor:
    """Overwrite token IDs after the first EOS token with padding token ID.

    将每个序列中第一个 EOS token 之后的所有 token 替换为 padding token id。

    在 num_return_sequences > 1 的批量生成中，序列会被 padding 到相同长度，
    本函数用于去除 EOS 之后的 padding(替换为指定的 pad_token_id)。

    Args:
        token_ids (torch.Tensor): token ids，形状 [B, L]。
        eos_token_id (int): 结束 token 的 id，用于定位首个 EOS 位置。
        pad_token_id (int): padding token 的 id，用于填充 EOS 之后的位置。

    Returns:
        torch.Tensor: 处理后的 token ids，形状 [B, L]，EOS 之后均为 pad_token_id。

    Examples:
        >>> token_ids = torch.tensor([[1, 2, 3, 0, 5, 6], [7, 8, 0, 9, 0, 10]])
        >>> mask_after_eos(token_ids, eos_token_id=0, pad_token_id=-100)
        tensor([[   1,    2,    3,    0, -100, -100],
                [   7,    8,    0, -100, -100, -100]])
    """
    batch_size, seq_len = token_ids.shape  # batch size 和序列长度

    # Find positions of EOS tokens
    # 构建 EOS 位置的掩码 [B, L]
    eos_mask = token_ids == eos_token_id  # [B, L]

    # Get the position of the first EOS token in each sequence
    # Add seq_len where there's no EOS to handle sequences without EOS
    # 获取每个序列中首个 EOS 的位置；若无 EOS，则位置设为 seq_len(即不影响后续判断)
    eos_positions = torch.where(
        eos_mask,
        torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1),
        torch.tensor(seq_len, device=token_ids.device),
    )
    # 取每个序列中最小的 EOS 位置，形状 [B, 1]
    first_eos_pos = eos_positions.min(dim=1, keepdim=True)[0]  # [B, 1]

    # Create a mask for positions after the first EOS
    # 构建首个 EOS 之后位置的掩码 [B, L]
    position_indices = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)  # [1, L]
    mask_after = position_indices > first_eos_pos  # [B, L]

    # Apply padding inplace
    # 原地将首个 EOS 之后的位置替换为 pad_token_id
    token_ids[mask_after] = pad_token_id
    return token_ids
