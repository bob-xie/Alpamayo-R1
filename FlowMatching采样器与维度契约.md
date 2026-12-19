# Alpamayo-R1：FlowMatching 采样器、维度契约与 num_traj_samples 开销分析

> 范围：仅基于仓库 v1.0 推理代码（`src/alpamayo_r1/`）做**代码级**分析。沙箱无 GPU、无权重、无 `config.json`，也不含训练代码。
> 凡涉及实测数字的结论，均标注来源等级：**[代码]** = 直接读代码得到；**[论文]** = 引自 `2511.00088v2`；**[假设]** = 为量化数量级而设的显式假设，需 GPU 环境验证。

---

## 0. 结论速览

| # | 结论 | 依据 |
|---|---|---|
| 1 | 采样器只有一种实现：**一阶 Euler，均匀时间网格 `linspace(0,1,K+1)`**，`int_method` 传其它值直接抛 `ValueError`。 | [代码] |
| 2 | 时间约定是 **t=0 纯噪声 / t=1 数据**，与常见 diffusers 相反；`a_t = t·a + (1-t)·ε`。最后一次评估发生在 `t=(K-1)/K`，**t=1 端从不评估**。 | [代码] |
| 3 | 初始噪声固定为 **`torch.randn` 标准正态，在“归一化动作空间”中采样**，没有任何 noise scale / sigma / temperature / SDE churn 旋钮。噪声的物理尺度由 action_space 的 `accel_std` / `curvature_std` buffer 决定。 | [代码] |
| 4 | `inference_guidance_weight` 与 `train_ignore_guidance_rate` 在本 release 中**只被赋值、从未被使用**，即**没有 CFG**：`step_fn` 里没有无条件分支。 | [代码] |
| 5 | `num_traj_samples` **不改变扩散采样过程本身**，它改变的是：VLM `num_return_sequences`（条件数量 b\*）→ 扩散 batch = B·n → KV-cache 序列数 = B·n。即“多样性”来自**离散条件（CoC 文本）** + **每样本独立初始噪声**两条通道。 | [代码] |
| 6 | `num_traj_sets > 1` 在当前代码里**会崩**（扩散 batch 与 expert 条件 batch 不一致），必须保持 1。 | [代码] |
| 7 | 显存随 `num_traj_samples` **近似线性**增长，主导项是 prompt KV-cache（不是扩散噪声张量，也不是采样步数 K）。K 只影响算力/时延，**不增加稳态显存**（expert 每步写完 64 token 的 cache 后立即 `crop` 回 prefill 长度）。 | [代码]+[假设] |
| 8 | `minADE` 是**样本数自变量的指标**：仓库 `test_inference.py` 用 `n=1` 算出的数**与论文 `minADE6=0.955m` 不可比**。 | [代码]+[论文] |

---

## 1. 采样链路与形状流（端到端）

调用点：[alpamayo_r1.py](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L399-L410) → 采样器 [flow_matching.py](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L116-L254) → 动作转轨迹 [unicycle_accel_curvature.py](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L509-L637)。

| 阶段 | 张量 | 形状 | 关键参数 |
|---|---|---|---|
| 输入噪声 | `x` | `(N, 64, 2)`，`N = B·num_traj_sets·num_traj_samples` | `x_dims = get_action_space_dims()` |
| 动作入投影 | `action_in_proj(x, t)` | `(N,64,2) → (N,64,H_e)` | `in_dims=(64,2)`, `out_dim=H_e` |
| Expert 前向 | `expert(inputs_embeds, position_ids, past_key_values=prompt_cache, attention_mask)` | `(N,64,H_e) → last_hidden (N,64,H_e)` | 复用 VLM KV-cache，`is_causal=False` |
| 动作出投影 | `action_out_proj(last_hidden)` | `(N,64,H_e) → (N,64,2)` | `in=H_e`, `out=2` |
| Euler 更新 | `x ← x + dt·v` | `(N,64,2)` | `K` 步，`dt=1/K` |
| 动作转轨迹 | `action_to_traj(x, hist_xyz, hist_rot)` | `(N,64,2) → xyz (N,64,3)`、`rot (N,64,3,3)` | 反归一化 + 单车型积分 |
| reshape | `einops.rearrange` | `(B·ns·nj,...) → (B,ns,nj,64,3)` | 注意是 `ns` 在前 `nj` 在后 |

一个容易漏掉的点：**历史轨迹（16 点）不走 `action_in_proj`**，它在 VLM 阶段被 `fuse_traj_tokens()` 以**离散文本 token** 形式写进 prompt（[base_model.py](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/base_model.py#L258-L298)）；`action_in_proj` 只处理**未来 64 个 waypoint 的连续控制量**。

---

## 2. Euler 积分与时间步调度（逐行核对）

核心 5 行（[flow_matching.py L222-L254](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L222-L254)）：

```python
x = torch.randn(batch_size, *self.x_dims, device=device)        # (N,64,2) ~ N(0,I)
time_steps = torch.linspace(0.0, 1.0, inference_step + 1)       # 0, .1, ..., 1.0 (K=10)
for i in range(inference_step):
    dt = time_steps[i + 1] - time_steps[i]                      # 恒等于 1/K
    v  = step_fn(x=x, t=time_steps[i])                          # 用左端点，非中点
    x  = x + dt * v                                             # 一阶前向 Euler
```

| 事实 | 细节 |
|---|---|
| 时间网格 | 严格均匀，`K+1` 个点、`K` 个区间，`dt = 1/K` 为常量；**没有** logit-normal / shifted / Karras 等非均匀调度 |
| 采样点 | `t ∈ {0, 1/K, …, (K-1)/K}`；`K=10` → `{0, .1, …, .9}`；`K=5` → `{0, .2, .4, .6, .8}` |
| 积分误差 | 一阶，全局截断误差 `O(1/K)`。OT 路径近似直线时误差系数很小，这是论文敢用 5–10 步的前提 |
| 广播 | `t`/`dt` 被 reshape 成 `(N,1,1)`（`n_dim=len(x_dims)=2`），全 batch 同一步长 |
| dtype | `x` 建为 fp32；`v` 在 autocast 下是 bf16 → `x + dt*v` 提升回 fp32，**K 步累积不会在 bf16 里漂移** |
| 覆盖入口 | `sample(..., inference_step=k, int_method="euler")`，经由调用点的 `diffusion_kwargs` 透传；注意 `inference_step = inference_step or self.num_inference_steps`（[L169](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L169)），**传 0 会静默回落到默认值** |

### 训练侧调度（只影响“为什么这些 t 学得好”）

[flow_matching.py L284-L289](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L284-L289)：`b ~ Beta(1.5, 1.0)`，`t = 0.999 − 0.999·b` → `t` 向 **0（噪声端）** 倾斜，同时用 0.999 避开 `t=1` 的奇点。这与论文 “shifted beta distribution” 一致。

**推论（重要）**：训练分布偏向低 t（高噪声侧），而推理是**均匀**网格，因此 `t≈0.5~0.9` 区间在训练中覆盖相对稀薄；把 `K` 从 10 改小（dt 变大）时，误差主要来自这一段，属于“未测但高风险”的改动。

### 与论文的一处口径差异（需标注）

- 论文 §5.1 正文：“By default, we use **δt = 0.1** during inference” → 等价 `K=10`，与代码默认 `num_inference_steps=10` 吻合。
- 论文 Table 14 的时延分解写作 “**8.75 ms (5 steps)**” → 等价 `K=5, δt=0.2`。

两者不一致，说明**发布权重的 `diffusion_cfg` 实际值只能以 HF `config.json` 为准**（本沙箱没有该文件，无法确认）。前述 8.75 ms 只能作为“K=5、n≈1、RTX 6000 Pro Blackwell”的量级参考。

---

## 3. 噪声尺度

### 3.1 噪声到底是什么

| 项目 | 取值 | 依据 |
|---|---|---|
| 分布 | 逐元素 i.i.d. `N(0,1)`，无协方差结构、无跨 waypoint 相关建模 | [代码] |
| 所在空间 | **归一化动作空间** `a_norm=(a−mean)/std`、`κ_norm=(κ−mean)/std` | [代码] |
| 每维初始幅度 | `E|ε| = 0.798`，`std = 1` → t=0 时每个 waypoint 的加速度/曲率各偏 ±1 个 std | [代码] |
| 全流程位移 | `a − ε`，逐维 std `√2 ≈ 1.414` → 单个 waypoint 的积分总位移量级 ≈ 1.4 std | [代码] |
| 首步位移 | `dt·|v| ≈ 0.1 × 1.4 ≈ 0.14` std（K=10） | [代码] |

**这决定了“噪声尺度”是隐式的**：代码里没有 `sigma`、`noise_scale`、`temperature` 之类的旋钮。真正决定“1 单位噪声等于多少 m/s²、多少 1/m”的是 checkpoint 里 `action_space_cfg` 的 `accel_std` / `curvature_std`（[unicycle_accel_curvature.py L143-L155](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L143-L155)）。代码默认 `mean=0, std=1`，**若发布权重沿用了该默认值，则“归一化空间”就是物理空间**（a: m/s²，κ: 1/m），噪声幅度直接可读为物理量。

> 联调含义：若运动学侧改动了归一化统计量而不重训，`action_in_proj` 看到的输入分布整体平移/缩放，Fourier 特征（最高频 100）会立刻失配——这是**契约级**风险，不是调参问题。

### 3.2 反向传播/采样的尺度约束点

- 采样结果**不做物理边界裁剪**：`is_within_bounds()`（[L178-L222](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L178-L222)）在整条推理链里**没有被调用**（已全仓库 grep 确认）。因此越界动作会一路积分到轨迹，只能在指标/后处理层发现。
- `action_to_traj` 用 `v0`（由历史反解）作初速，`theta0=0`、`x0=y0=0`（[L556-L612](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L556-L612)）。所以**噪声里没有“绝对位置/朝向”分量**，位置与朝向完全由 (a,κ) 积分得到 → 噪声尺度只影响“动力学问”，不影响“坐标系对齐”。
- 曲率范围 ±0.2 的物理含义：最小转弯半径 5 m，确保采样到的动力学仍可积。

---

## 4. 维度契约表

### 4.1 `get_action_space_dims()` 各位置含义

唯一实现：[unicycle_accel_curvature.py L170-L176](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L170-L176) 返回 `(n_waypoints, 2)`。

| 位置 | 值（代码默认） | 语义 | 被谁消费 | 若改动会连带什么 |
|---|---|---|---|---|
| `[0]` | `64` | **未来 waypoint 数** = 6.4 s @ 10 Hz | ① 扩散 `x_dims[0]`；② `action_in_proj` 的 `T`；③ **expert query token 数** `n_diffusion_tokens`；④ `position_ids`/`attention_mask` 的 L 维；⑤ `action_out_proj` 输出的 reshape 长度 | 同时改变 expert 的 token 预算与轨迹时长；`fuse_traj_tokens`/`tokens_per_future_traj=64` 也需同步 |
| `[1]` | `2` | **每 waypoint 的控制量个数**，顺序固定为 `(a_norm, κ_norm)` | ① `in_dims[-1]` → Fourier 编码器个数；② `action_out_proj.out_features`；③ `action[...,0]/[...,1]` 的通道语义 | 改成 3+ 维需同步 `action_to_traj`/`traj_to_action`/`is_within_bounds` |

`[0]` 承担了 4 种不同角色的“同一个数”，是本模型最关键的耦合点。

### 4.2 `action_in_proj`（Fourier 编码）契约

实例化：[alpamayo_r1.py L167-L172](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L167-L172)；实现：[action_in_proj.py L219-L296](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/action_in_proj.py#L219-L296)。

| 环节 | 形状 / 取值 | 说明 |
|---|---|---|
| 入参 `x` | `(N, 64, 2)` | 必须 3 维；`B,T,_ = x.shape` 强制解包 |
| 入参 `t` | `(N, 1, 1)`（Euler 广播后） | 实际只用 `timesteps[..., -1]` → `(N,1)`，即**标量 t**，全 waypoint 共享 |
| 逐通道 Fourier | 2 个 `FourierEncoderV2(dim=20, max_freq=100)` → 各 `(N,64,20)` | 编码器个数 = `in_dims[-1] = 2` |
| 时间步 Fourier | 1 个 `FourierEncoderV2(dim=20)` → `(N,1,20)` → `repeat(1,64,1)` | 与动作编码器**同频同配置** |
| 拼接维度 | `num_input_feats = 2×20 + 20 = **60**` | `sum(s.out_dim)+ts.out_dim` |
| MLP | `60 → 1024 →(×3)→ H_e`，`num_enc_layers=4`，SiLU + RMSNorm | 参数 ≈ 4.26 M（H_e=1024）/ 5.31 M（H_e=2048） |
| 输出 | `(N,64,H_e)`，经 `LayerNorm(H_e)` | `step_fn` 里 `dim()==2` 的 reshape 分支是**死代码**（实际恒为 3 维） |

频率基（[action_in_proj.py L166-L189](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/action_in_proj.py#L166-L189)）：`freqs = logspace(0, log10(max_freq), dim/2)`，`arg = 2π·x·f`，输出 `√2·[sin, cos]`。

契约风险清单：

1. **`num_fourier_feats` 必须为偶数**。`half=dim//2` 但 `out_dim=dim`，若为奇数，`cat` 实际产出 `2·half = dim−1` 维，而 MLP 的 `in_features` 按 `dim` 计 → **首个 Linear 直接报形状错误**。
2. **`max_freq=100` 且输入是 O(1) 的归一化量**：`sin(2π·100·x)` 对 `Δx=0.001` 就转动 0.63 rad。即该编码在局部近乎“哈希”，平滑性完全依赖后面的 MLP；对输入分布平移极其敏感（见 §3.1）。
3. **时间步编码同样 `max_freq=100`**：`dt=0.1` 的相邻两步，其 `t` 特征参数差异最大达 `2π·10 ≈ 63 rad`，即**相邻步的时间嵌入近似不相关**。这本身与训练配置自洽（同一模块），但意味着**改 K 时 t 落在全新的编码区域**，行为不可外推。
4. 2 个动作通道的 Fourier 基是**数值完全相同**的（各自 `logspace`，无 per-channel 频率或 scale），通道区分只靠 MLP 第一层的列权重。
5. 该模块**无任何可学习频率**（`freqs` 是 buffer），所以“Fourier 编码”部分不占训练参数。

### 4.3 `action_out_proj` 契约

实例化：[alpamayo_r1.py L174-L178](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L174-L178)；使用：[L388-L395](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L388-L395)。

| 项 | 取值 |
|---|---|
| `in_features` | `expert_config.hidden_size`（= `H_e`，与 `action_in_proj.out_dim` **必须相等**） |
| `out_features` | `get_action_space_dims()[-1]` = 2 |
| 输入 | `last_hidden` = `expert.last_hidden_state[:, -64:]`，`(N,64,H_e)` |
| 输出 | `.view(-1, 64, 2)` → 预测的**向量场 v**（不是去噪后的 x，也不是 ε） |
| 参数量 | `2·H_e + 2`（极小，H_e=1024 时 2050） |

`last_hidden[:, -64:]` 在当前实现下是**恒等切片**（expert 输入的 64 个新 token 就是全部输出），属于防御性写法；只有将来把 prefill 的 hidden 拼进来时才会起作用。

### 4.4 条件侧维度契约（VLM ↔ Expert 接口）

| 项 | 形状 | 代码位置 |
|---|---|---|
| `b_star` | `B × num_traj_samples` | [L305](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L305) |
| `n_diffusion_tokens` | `action_space_dims[0] = 64` | [L332](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L332) |
| `position_ids` | `(3, b_star, 64)`，`+= rope_deltas + offset` | [L334-L340](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L334-L340) |
| `attention_mask` | `(b_star, 1, 64, prefill_seq_len + 64)`，fp32，padding 处置 `finfo.min` | [L344-L353](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L344-L353) |
| `prompt_cache` | `b_star` 条序列，长度 `prefill_seq_len`；每步 `crop(prefill_seq_len)` | [L300-L302](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L300-L302)、[L386](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L386) |
| 注意力方向 | `expert_non_causal_attention=True` → `is_causal=False` | [L356-L359](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L356-L359) |

**不变量（联调时逐条验）**：
`x.shape[0] == b_star`、`x.shape[1] == n_diffusion_tokens == 64`、`x.shape[2] == 2 == action_out_proj.out_features`、`action_in_proj.out_dim == expert.hidden_size`。

---

## 5. 采样器参数—效果—开销关系

### 5.1 参数矩阵

| 参数 | 作用域 | 默认 | 对多样性的影响 | 对 minADE 的影响 | 对显存的影响 | 对时延的影响 |
|---|---|---|---|---|---|---|
| `num_traj_samples` (=n) | 调用 `sample_trajectories_from_data_with_vlm_rollout` | 6（函数默认）/ 1（`test_inference.py`） | **主开关**。n↑ → 条件（CoC 文本）数量↑、独立初始噪声份数↑ | minADE_n 单调不增（min 操作），边际收益递减 | **近似线性**↑，主导项是 prompt KV-cache（b\*=B·n） | 近线性↑（VLM 解码 + 扩散 expert 前向都按 n 扩 batch） |
| `inference_step` (=K) | `diffusion.sample(**diffusion_kwargs)` | 10（代码默认） | **几乎不影响**（确定性 ODE，只改离散误差） | K↓ → 截断误差 `O(1/K)`↑，通常 minADE 略差 | **不影响稳态**（cache 每步 crop；噪声张量可忽略） | **线性**↑（K 次 expert 前向） |
| `int_method` | 同上 | `"euler"` | — | — | — | — |
| `num_traj_sets` | 同上 | 1 | — | — | — | **>1 会形状失配崩溃**（见 §6.1） |
| `top_p` / `temperature` | VLM rollout | 0.98 / 0.6 | **强影响**（改的是离散条件） | 越高越多样、min 更易命中但方差更大 | 无 | 无（解码 token 数不变） |
| `num_fourier_feats` / `max_freq` | 权重结构 | 20 / 100 | 权重相关，**推理期不可动** | 同上 | 忽略 | 忽略 |
| `inference_guidance_weight` | `FlowMatching.__init__` | 1.0 | **无效**（未接线） | **无效** | — | — |
| `train_timestep_sampler` | 训练 | `"beta"` | 推理期无效 | 推理期无效 | — | — |

### 5.2 多样性的两个来源（必须分开算账）

```
多样性 = f( VLM rollout 采样 )            ⊕  f( 扩散初始噪声 ε ~ N(0,I) )
         (离散：CoC 文本 / KV-cache)          (连续：每样本独立的 64×2 高斯)
```

- 扩散侧是**确定性 ODE**：给定 (ε, condition) 结果唯一，没有任何随机注入。所以**调 K 不会变“更多样”**，只会变“更准或更糙”。
- 一个样本的 (文本, 轨迹) 是**绑定**的：`extra["cot"]` 与 `pred_xyz[...,j,...]` 同源于第 j 条序列，这既是可解释性卖点，也意味着**轨迹多样性受限于文本多样性**。
- 实用推论：如果发现 n=6 的 6 条轨迹几乎重合，应先查 `temperature/top_p` 与 CoC 是否被压成同一句，而不是去加采样步数。
- 随机性来源提醒：改 n 会改变 VLM 的采样 batch 形状 → 全局 RNG 流整体位移 → **连第 0 条样本的 CoC 都会变**。因此“固定 seed 下 n=1 与 n=6 的第 0 条结果是否一致”不成立，`test_inference.py` 的 seed=42 只能保证**同配置**可复现。

### 5.3 minADE 与 n 的关系

仓库口径（[test_inference.py L200-L219](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/test_inference.py#L200-L219)）：

```python
pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)   # (n, 2, 64)
diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)    # (n,) 每条轨迹的 ADE
min_ade = diff.min()                                                  # min over n
```

| n | 指标名 | 与论文可比性 | 期望趋势 |
|---|---|---|---|
| 1 | ADE（退化版的 minADE1） | **不可比**（论文全程 `minADE6`） | 最高 |
| 6 | `minADE6` | 论文口径：nominal 无路线 **0.955 m** @6.4 s；Alpamayo-R1-10B 表内 **0.849 m** | 论文基准 |
| 12/24 | `minADE12/24` | 需与同 n 的 baseline 对比 | 继续下降但**边际收益递减** |

统计视角（[假设] 采样近似可交换、ADE 的 CDF 为 F）：

```
P(minADE_n ≤ r) = 1 − (1 − F(r))^n  ⇒  E[minADE_n] ≈ F^{-1}(1/n)
```

即 n 从 1→6 的收益远大于 6→12；且**尾部**（困难场景）收益比平均场景更明显。注意 6 条样本共享同一前验（同一图像、同一 prompt 前缀），并非严格独立，实际收益会**低于** i.i.d. 上界。

n 的取值建议（工程判断，非实测）：

- 线上闭环/安全筛选：n=6（论文口径，且与 `minADE6` 对齐）；
- 24 GB 显存 demo：n=1~2（`test_inference.py` 已注明 “set for GPU memory compatibility”）；
- 只做可视化：n=1，把预算留给 K。

---

## 6. 开销模型（公式 + 量级）

### 6.1 显存

设 `n = num_traj_samples`（`num_traj_sets=1`），`L_p` = prefill 长度（图像 token + 文本），`L_kv` = 每 token 每序列的 KV 字节数。

```
KV(L_p, n)      = n · L_p · L_kv                     ← 主导项，随 n 线性
expert 瞬时 KV   = n · 64 · L_kv                     ← 每步 crop 掉，不累积
attention_mask  = n · 64 · (L_p + 64) · 4 B          ← 可忽略
x / v           = n · 64 · 2 · 4 B (×2)              ← 可忽略
```

`L_kv = 2 · n_kv_heads · head_dim · dtype_bytes · n_layers`。

> **[假设]** Qwen3-VL-8B 类骨干：`n_layers=36`、`n_kv_heads=8`、`head_dim=128`、bf16 → `L_kv = 144 KiB/token/序列`；图像按 `min_pixels=163840` 估 ~209 token/图 × 16 图 ≈ 3.3k，加文本取 `L_p ≈ 3600`。

| L_p | 每序列 | n=1 | n=3 | n=6 | n=12 |
|---|---|---|---|---|---|
| 2000 | 281 MiB | 0.27 GiB | 0.82 GiB | 1.65 GiB | 3.30 GiB |
| **3600** | **506 MiB** | **0.49 GiB** | 1.48 GiB | **2.97 GiB** | 5.93 GiB |
| 5000 | 703 MiB | 0.69 GiB | 2.06 GiB | 4.12 GiB | 8.24 GiB |

对照：10B 权重 bf16 ≈ 20 GB，24 GB 卡在 `n=6`、`L_p=3.6k` 时余量仅 ~1 GB → **这正是 README 建议 OOM 时先降 `num_traj_samples` 的原因**（[README](file:///workspace/Alpamayo-R1-hzbwwiso/README.md) “CUDA out-of-memory errors” 段）。表中数字是**估算**，真实值取决于 `config.json` 的层数/head 配置与图像 token 数。

**K 不进显存账**：`prompt_cache.crop(prefill_seq_len)`（[L386](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L386)）每步把新写的 64 token 收回，所以稳态 KV 与 K 无关；只有 `return_all_steps=True` 才会额外存 `(K+1)·n·64·2`。

### 6.2 时延

```
T_total ≈ T_vision + T_prefill + T_reasoning(n) + T_diffusion(n, K)
T_diffusion ≈ K · t_step(n) ,   t_step 对 n 近线性（小 n 区受固定开销主导）
```

| 数据点 | 值 | 来源 |
|---|---|---|
| Vision | 3.43 ms | [论文] Table 14 |
| Prefill | 16.54 ms | [论文] Table 14 |
| Reasoning decode | 70 ms / 40 token | [论文] Table 14 |
| Trajectory decode | **8.75 ms / 5 steps** → 1.75 ms/step | [论文] Table 14（n 未标注，按 1 处理） |
| 端到端 | 99 ms | [论文] |

按 1.75 ms/step 外推（**[假设]** 单样本、RTX 6000 Pro Blackwell、expert 前向受权重与 KV 读取带宽主导）：

| K \ n | 1 | 6 |
|---|---|---|
| 5 | 8.75 ms | ~40–50 ms（近线性，含固定开销略低） |
| 10 | ~17.5 ms | ~80–100 ms |

即 **K 翻倍 ≈ 轨迹解码翻倍；n=6 ≈ 轨迹解码 5~6 倍**，而 n=6 还要额外付 VLM 解码与 KV 显存。做实时性预算时，`n` 的代价远大于 `K`。

### 6.3 计算量（定性）

每步 expert 前向的 query 数只有 `64·n`，但需 attend 到 `L_p` 长度的 KV：注意力 FLOPs ∝ `n·64·L_p·d`，MLP/投影 ∝ `n·64·d²`。因 `L_p ≫ 64`，`t_step` 对 `L_p` 敏感 → **压图像 token 数（`max_pixels`）比调 K 更能省时延**，这一点与 §5.1 的“n 主导”并不冲突：n 乘在整体上，L_p 乘在注意力项上。

---

## 7. 风险与坑（代码级发现）

| # | 问题 | 位置 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | **`num_traj_sets>1` 会形状失配**：`b_star` 由 VLM 定（B·n），而扩散 batch 是 `B·n·ns`；`step_fn` 内又用 `x.shape[0]` 覆盖 `b_star` | [L231](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L231)、[L368](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L368)、[L428-L433](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L428-L433) | expert 收到 `(3, B·n, 64)` 的 position_ids 与 `B·n·ns` 的 inputs_embeds → 报错或错配 | 保持 `num_traj_sets=1`；需要多组时在外部循环 |
| 2 | `inference_step=0` 被 `or` 吞掉，静默回落默认值 | [L169](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L169) | 以为设了 0 步实际跑了 10 步 | 用 `if inference_step is None` 语义 |
| 3 | `num_fourier_feats` 奇数 → MLP 输入维度错 | [action_in_proj.py L166](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/action_in_proj.py#L166) | 加载即报错 | 断言偶数 |
| 4 | `inference_guidance_weight` / `train_ignore_guidance_rate` 是**死配置**，无 CFG 实现 | [flow_matching.py L103-L104](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/diffusion/flow_matching.py#L103-L104) | 想用“引导强度”调效果时完全无效 | 明确告知调用方；如需 CFG 要改 `step_fn` 签名（需无条件分支 + 双前向） |
| 5 | 采样结果**不做边界裁剪**，`is_within_bounds` 未被调用 | [unicycle L178](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L178) | 极端噪声可能生成超物理的 (a,κ)，再积分成怪异轨迹 | 如需安全后处理，在 `action_to_traj` 前加 mask/clip（会偏离发布口径） |
| 6 | `diffusion_kwargs` 直接 `**` 展开进 `sample()`，其中的 `batch_size/step_fn/device/return_all_steps` 会与显式实参冲突 | [L404-L410](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L404-L410) | 传 `return_all_steps=True` → `TypeError`（重复关键字），而且即便传进去也会破坏后续 `action_to_traj`（返回 tuple） | 只用 `inference_step` / `int_method` |
| 7 | `step_fn` 里 `dim()==2` 的 reshape 分支是死代码 | [L373-L374](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/alpamayo_r1.py#L373-L374) | 无功能影响，勿据此推断存在 2 维路径 | 忽略 |
| 8 | 时间步与动作共用 `max_freq=100` 的 Fourier 基，t 的相邻步嵌入近似不相关 | [action_in_proj.py L249](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/models/action_in_proj.py#L249) | 改 K 后 t 落在“新编码区”，行为不可外推 | 改 K 必须实测，不能靠“少走几步”线性外推 |

---

## 8. 与队友接口的待确认项

**给 VLA 推理工程师**
1. 发布权重的 `config.json` 里 `diffusion_cfg.num_inference_steps` 到底是 10 还是 5？`action_space_cfg` 的 `accel_std/curvature_std` 是默认 1.0/0.0 还是拟合值？（决定 §3 的噪声尺度解释）
2. `prefill_seq_len` 的实测值（决定 §6.1 的 KV 显存表落哪一行）。
3. `expert_cfg.hidden_size` 实测值（决定 `action_in_proj` 的参数量与 `L_kv` 是否需要按 expert 单独算）。
4. `num_traj_samples` 在你们的 benchmark 脚本里是否与论文一致取 6（否则 minADE 不可比）。

**给运动学工程师**
1. `n_waypoints=64`、`dt=0.1` 是否冻结；`get_action_space_dims()[0]` 同时是 expert token 数，改它要重训。
2. 通道顺序 `(a, κ)` 是否冻结（`action[...,0]=accel`、`[...,1]=kappa`，见 [L543](file:///workspace/Alpamayo-R1-hzbwwiso/src/alpamayo_r1/action_space/unicycle_accel_curvature.py#L543)）。
3. 是否需要“采样后物理边界投影”作为安全层（当前没有）。

---

## 9. 依据台账

| 类型 | 内容 |
|---|---|
| **[代码]** 已核对 | Euler 实现与网格（`flow_matching.py` L222-L254）；Beta 训练调度（L284-L289）；无 CFG（L103-L104 仅赋值）；`x_dims` 注入（`alpamayo_r1.py` L161-L165）；入/出投影维度绑定（L167-L178）；expert 复用 cache 与 crop（L377-L386）；`n_diffusion_tokens=64`（L332）；`b_star=B·n`（L305）；`minADE` 定义（`test_inference.py` L200-L219）；`(64,2)` 与归一化/积分（`unicycle_accel_curvature.py` L170-L176、L543-L637）；Fourier 维度推导（`action_in_proj.py` L166-L296） |
| **[论文]** | δt=0.1、训练用 shifted beta、`a_t=t·a+(1−t)·ε`、`u=v=a−ε`、Euler 式 (8)（§5.1）；minADE6 定义与 0.955 m / 0.849 m；Table 14 时延（3.43/16.54/70/8.75 ms(5 steps)/99 ms，RTX 6000 Pro Blackwell） |
| **[假设]** | 骨干 36 层 / 8 KV heads / head_dim 128 / bf16；`L_p≈3600`；`t_step` 对 n 近线性；minADE 的可交换近似。**均未在 GPU 上验证，仅供量级判断** |
| **未包含** | 训练代码、权重、`config.json`、数据集本体；因此“实际发布值”与“质量-步数曲线”无法在本沙箱确定 |
