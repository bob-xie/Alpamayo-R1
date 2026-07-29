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
# Alpamayo-R1 推理测试脚本 (test_inference.py)
# =============================================================================
# 功能说明: 端到端推理测试脚本，用于加载数据集、运行模型推理并计算 minADE 指标
# 主要流程: 数据加载 -> 模型加载 -> 数据预处理 -> 推理 -> 结果评估
# =============================================================================

# -----------------------------------------------------------------------------
# 第一部分: 导入依赖库
# -----------------------------------------------------------------------------

import torch  # PyTorch 核心库 (类型: Module)
# 用于张量计算、GPU 加速、自动求导等，是整个深度学习框架的基础

import numpy as np  # NumPy 数值计算库 (类型: Module)
# 用于数组运算、矩阵操作、数值计算，这里用于计算轨迹误差指标

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1  # Alpamayo-R1 模型类 (类型: Class)
# 项目的核心模型类，继承自 ReasoningVLA，实现了 VLM 推理 + Flow Matching 轨迹生成
# 包含方法: from_pretrained(), sample_trajectories_from_data_with_vlm_rollout()

from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset  # 数据加载函数 (类型: Function)
# 用于从 NVIDIA PhysicalAI-AV 数据集加载多摄像头图像和自运动轨迹数据
# 返回包含 image_frames、ego_history_xyz、ego_future_xyz 等字段的字典

from alpamayo_r1 import helper  # 辅助工具模块 (类型: Module)
# 提供 create_message()、get_processor()、to_device() 等实用函数
# 用于构建对话消息、获取预处理器、数据设备迁移等

# -----------------------------------------------------------------------------
# 第二部分: 配置参数与数据加载
# -----------------------------------------------------------------------------

# 示例数据集的 clip_id (类型: str)
# 这是 NVIDIA PhysicalAI-AV 数据集中的一个特定片段标识符
# 格式为 UUID，用于定位数据集中的特定驾驶场景
clip_id = "030c760c-ae38-49aa-9ad8-f5650a545d26"

# 打印加载提示信息 (类型: None)
# 输出格式: "Loading dataset for clip_id: {clip_id}..."
print(f"Loading dataset for clip_id: {clip_id}...")

# 加载数据集 (类型: Dict[str, Any])
# 参数说明:
#   - clip_id: 数据片段标识符 (str)
#   - t0_us: 采样时间点（微秒），默认 5_100_000 (即 5.1 秒)
#     表示从 clip 开始后 5.1 秒处采样
# 返回值 data 包含:
#   - image_frames: 多摄像头图像张量 (Tensor, shape: [N_cameras, num_frames, 3, H, W])
#   - ego_history_xyz: 历史轨迹位置 (Tensor, shape: [1, 1, 16, 3]) - 16个历史点，10Hz即1.6秒
#   - ego_history_rot: 历史轨迹旋转矩阵 (Tensor, shape: [1, 1, 16, 3, 3])
#   - ego_future_xyz: 未来轨迹真值 (Tensor, shape: [1, 1, 64, 3]) - 64个未来点，10Hz即6.4秒
#   - ego_future_rot: 未来轨迹旋转真值 (Tensor, shape: [1, 1, 64, 3, 3])
data = load_physical_aiavdataset(clip_id, t0_us=5_100_000)

# 打印数据集加载完成提示 (类型: None)
print("Dataset loaded.")

# 构建对话消息 (类型: List[Dict])
# 调用 helper.create_message() 将图像数据转换为模型期望的对话格式
# data["image_frames"].flatten(0, 1): 将多摄像头多帧图像展平为 [N, C, H, W] 格式
#   - 原 shape: [4 cameras, 4 frames, 3, H, W]
#   - 展平后: [16 images, 3, H, W]
# 返回的 messages 是 ChatML 格式的消息列表，包含 system、user、assistant 三条消息
messages = helper.create_message(data["image_frames"].flatten(0, 1))

# -----------------------------------------------------------------------------
# 第三部分: 模型加载与预处理
# -----------------------------------------------------------------------------

# 加载 Alpamayo-R1 预训练模型 (类型: AlpamayoR1, 继承自 nn.Module)
# 参数说明:
#   - "nvidia/Alpamayo-R1-10B": HuggingFace 模型路径 (str)
#   - dtype=torch.bfloat16: 使用 bfloat16 精度加载，节省显存并保持数值稳定性
#     bfloat16 是 Brain Float16，范围与 float32 相同但精度较低
#   - .to("cuda"): 将模型移动到 GPU 上
# 模型结构: Qwen3-VL-8B VLM 骨干 + Action Expert (8B 参数)
# 总参数量约 10B，需要至少 24GB VRAM (bfloat16)
model = AlpamayoR1.from_pretrained("nvidia/Alpamayo-R1-10B", dtype=torch.bfloat16).to("cuda")

# 获取预处理器 (类型: AutoProcessor)
# 基于 Qwen3-VL 的处理器，负责图像/文本预处理和 tokenization
# model.tokenizer: 从预训练模型中获取的 tokenizer
# 处理器配置: min_pixels=163840, max_pixels=196608 (图像分辨率范围)
processor = helper.get_processor(model.tokenizer)

# 将对话消息转换为模型输入 (类型: BatchEncoding)
# 参数说明:
#   - messages: ChatML 格式的消息列表 (List[Dict])
#   - tokenize=True: 对文本进行 tokenization
#   - add_generation_prompt=False: 不添加生成提示（因为已有 assistant 消息起始）
#   - continue_final_message=True: 继续最后一条 assistant 消息（从 <|cot_start|> 开始生成）
#   - return_dict=True: 返回字典格式
#   - return_tensors="pt": 返回 PyTorch 张量
# 返回的 inputs 包含:
#   - input_ids: Token ID 序列 (Tensor, shape: [1, seq_len])
#   - attention_mask: 注意力掩码 (Tensor)
#   - pixel_values: 图像特征 (Tensor)
#   - image_grid_thw: 图像网格信息 (Tensor)
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False,
    continue_final_message=True,
    return_dict=True,
    return_tensors="pt",
)

# 构建模型输入字典 (类型: Dict[str, Any])
# 将 tokenized 数据和自运动轨迹数据打包为模型推理所需的格式
model_inputs = {
    "tokenized_data": inputs,  # 文本 token 化后的数据 (BatchEncoding)
    "ego_history_xyz": data["ego_history_xyz"],  # 历史轨迹位置 (Tensor, shape: [1, 1, 16, 3])
    "ego_history_rot": data["ego_history_rot"],  # 历史轨迹旋转 (Tensor, shape: [1, 1, 16, 3, 3])
}

# 将所有输入数据迁移到 GPU (类型: Dict[str, Any])
# helper.to_device() 递归处理嵌套结构 (Dict/List/Tensor)
# Tensor 类型会被移动到 "cuda" 设备
# 注意: tokenized_data 中的 input_ids 等长整型张量会保持原类型，仅浮点张量会转换
model_inputs = helper.to_device(model_inputs, "cuda")

# -----------------------------------------------------------------------------
# 第四部分: 模型推理
# -----------------------------------------------------------------------------

# 设置 CUDA 随机种子 (类型: None)
# 确保推理结果的可复现性
# 影响: VLM 生成时的采样随机性，扩散模型的噪声采样
torch.cuda.manual_seed_all(42)

# 使用自动混合精度推理 (类型: context manager)
# torch.autocast 在 GPU 上自动选择最优数据类型
# bfloat16 对推理进行加速并减少显存占用
# 注意: autocast 仅包裹推理部分，输入数据需提前在正确设备上
with torch.autocast("cuda", dtype=torch.bfloat16):
    # 执行轨迹采样推理 (类型: Tuple[Tensor, Tensor, Dict])
    # 调用模型的核心推理方法，生成 Chain-of-Causation 推理和轨迹预测
    #
    # 参数说明:
    #   - data: 输入数据字典，包含 tokenized_data、ego_history_xyz、ego_history_rot
    #   - top_p=0.98: nucleus 采样阈值，保留累积概率前 98% 的 token
    #   - temperature=0.6: 采样温度，越低越确定性，越高越发散
    #   - num_traj_samples=1: 生成的轨迹样本数量，可增大以获得多样性
    #   - max_generation_length=256: VLM 生成的最大 token 长度
    #   - return_extra=True: 返回额外信息（推理文本等）
    #
    # 返回值:
    #   - pred_xyz: 预测轨迹位置 (Tensor, shape: [1, 1, num_traj_samples, 64, 3])
    #     维度含义: [batch_size, num_traj_sets, num_traj_samples, num_future_steps, xyz]
    #   - pred_rot: 预测轨迹旋转 (Tensor, shape: [1, 1, num_traj_samples, 64, 3, 3])
    #   - extra: 额外信息字典，包含:
    #     - "cot": Chain-of-Causation 推理文本 (List[str], shape: [1, 1, num_traj_samples])
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=model_inputs,
        top_p=0.98,
        temperature=0.6,
        num_traj_samples=1,  # 可增大此值以获取更多轨迹输出和 CoC 推理文本
        max_generation_length=256,
        return_extra=True,
    )

# -----------------------------------------------------------------------------
# 第五部分: 结果输出与评估
# -----------------------------------------------------------------------------

# 打印 Chain-of-Causation 推理文本 (类型: None)
# extra["cot"][0]: 取第一个 batch、第一组轨迹的 CoC 文本
# 这是模型生成的自然语言推理链，描述驾驶决策的因果过程
print("Chain-of-Causation (per trajectory):\n", extra["cot"][0])

# 提取真值轨迹 XY 坐标 (类型: np.ndarray, shape: [2, 64])
# 步骤说明:
#   1. data["ego_future_xyz"].cpu(): 将张量从 GPU 移到 CPU
#   2. [0, 0, :, :2]: 取第一个 batch、第一组轨迹、所有时间步、xy 坐标
#   3. .T: 转置为 [2, 64] 格式，即 [x, y] × 64个时间步
#   4. .numpy(): 转换为 NumPy 数组
gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()

# 提取预测轨迹 XY 坐标 (类型: np.ndarray, shape: [num_traj_samples, 2, 64])
# 步骤说明:
#   1. pred_xyz.cpu().numpy(): 转换为 NumPy 数组
#   2. [0, 0, :, :, :2]: 取第一个 batch、第一组轨迹、所有样本、所有时间步、xy 坐标
#   3. .transpose(0, 2, 1): 调整维度顺序为 [num_samples, 2, 64]
pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)

# 计算预测轨迹与真值轨迹之间的欧氏距离 (类型: np.ndarray, shape: [num_traj_samples, 64])
# 步骤说明:
#   1. gt_xy[None, ...]: 添加批次维度，形状变为 [1, 2, 64]
#   2. pred_xy - gt_xy[None, ...]: 广播相减，形状为 [num_samples, 2, 64]
#   3. np.linalg.norm(..., axis=1): 计算每个时间步的欧氏距离，形状为 [num_samples, 64]
#   4. .mean(-1): 对时间步维度求平均，得到每个样本的平均距离 (ADE)
diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)

# 计算最小 Average Displacement Error (minADE) (类型: float)
# minADE: 多轨迹采样中最小的 ADE 值
# 由于 num_traj_samples=1，minADE 即为该单个样本的 ADE
# 如果 num_traj_samples>1，minADE 衡量模型生成最佳轨迹的能力
min_ade = diff.min()

# 打印 minADE 结果 (类型: None)
# 单位: 米 (meters)
# minADE 越小表示预测轨迹越准确
print("minADE:", min_ade, "meters")

# 打印说明信息 (类型: None)
# 解释结果的不确定性来源:
#   - 轨迹采样导致的非确定性输出
#   - 硬件差异（不同 GPU 可能产生微小差异）
#   - num_traj_samples=1 是为了兼容 GPU 显存限制
#   - 建议查看 notebooks/inference.ipynb 进行可视化检查
print(
    "Note: VLA-reasoning models produce nondeterministic outputs due to trajectory sampling, "
    "hardware differences, etc. With num_traj_samples=1 (set for GPU memory compatibility), "
    "variance in minADE is expected. For visual sanity checks, see notebooks/inference.ipynb"
)
