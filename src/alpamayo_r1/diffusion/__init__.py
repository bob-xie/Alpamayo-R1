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
# 文件名: __init__.py
# 所属模块: alpamayo_r1.diffusion
# 文件作用: 本文件是 alpamayo_r1.diffusion 包的初始化文件 (__init__.py)。
#           它的主要作用是将当前目录标记为一个 Python 包 (package)，
#           使外部代码可以通过 `from alpamayo_r1.diffusion import ...`
#           等形式导入包内的子模块与类。
#
# 包功能说明:
#           alpamayo_r1.diffusion 包实现了扩散模型 (Diffusion Model) 相关的
#           基础抽象类与具体实现。扩散模型是一类生成式模型，通过逐步去噪
#           (denoising) 的方式从随机噪声生成目标数据。当前包内包含:
#             - base.py: 定义 BaseDiffusion 抽象基类与 StepFn 协议，
#                        为所有扩散模型提供统一接口。
#             - flow_matching.py: 实现 FlowMatching (流匹配) 模型，
#                                  是 BaseDiffusion 的具体子类。
#
# 注意: 本文件目前不显式导出任何符号 (无 __all__ 或显式 import)，
#       因此用户需使用完整的模块路径来访问内部类，例如:
#         from alpamayo_r1.diffusion.base import BaseDiffusion
#         from alpamayo_r1.diffusion.flow_matching import FlowMatching
# =============================================================================
