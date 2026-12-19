"""最小复现点 A：主链路的 KV-cache / 4D attention mask / position_ids 张量契约。

用途
----
在没有 GPU、没有权重的机器上，用 tiny 随机权重 Qwen3-VL（与 uv.lock 锁定的
transformers==4.57.1 同版本）复刻 alpamayo_r1.py 里
`sample_trajectories_from_data_with_vlm_rollout()` 的关键张量操作，验证：

  A. generate 结束后 cache_len == seq_len - 1；<traj_future_start> 位于 seq_len-2
     （= cache 的最后一个位置，因此其 KV 一定在 cache 里）
  B. 早结束的序列在 <traj_future_start> 之后仍会继续生成真实 token，
     这些 token 的 KV 进入 cache，必须靠 4D mask 屏蔽
  C. 4D mask 的语义：offset 之后被置 finfo.min 的段确实不被 attend；
     cache 最后一个位置（<traj_future_start>）确实被 attend
  D. crop(prefill_seq_len) 能把 cache 恢复到生成结束时的长度，可重复多步去噪
  E. num_traj_sets > 1 时 expert 的 batch 与 position_ids 的 batch 不匹配（必崩）

运行
----
    pip install torch==2.8.0 transformers==4.57.1 einops
    python verify/tiny_qwen3vl_cache_check.py      # 仓库根目录执行，仅 CPU

结论均为本文件打印的 True/False，不含概率性断言。
"""

import importlib.util
from pathlib import Path

import einops
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.generation.logits_process import LogitsProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "token_utils", REPO / "src/alpamayo_r1/models/token_utils.py"
)
token_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(token_utils)
StopAfterEOS = token_utils.StopAfterEOS
replace_padding_after_eos = token_utils.replace_padding_after_eos

torch.manual_seed(0)

TEXT_KW = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=8, vocab_size=128, max_position_embeddings=512,
    rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1], "rope_type": "default"},
)
VIS_KW = dict(depth=1, hidden_size=32, hidden_act="gelu_pytorch_tanh", intermediate_size=64,
              num_heads=4, in_channels=3, patch_size=8, spatial_merge_size=2, temporal_patch_size=1)
EOS = 5  # 冒充 <|traj_future_start|>
N_NEW = 4  # 冒充 n_diffusion_tokens（真实为 64）


def build_model(dtype=torch.float32):
    text_cfg = Qwen3VLTextConfig(**TEXT_KW, _attn_implementation="sdpa")
    vis_cfg = Qwen3VLVisionConfig(**VIS_KW, _attn_implementation="sdpa")
    cfg = Qwen3VLConfig(text_config=text_cfg.to_dict(), vision_config=vis_cfg.to_dict())
    cfg._attn_implementation = "sdpa"
    return Qwen3VLForConditionalGeneration(cfg).to(dtype).eval()


class StaggeredEOS(LogitsProcessor):
    """按行在不同调用步强行抬升 EOS logit，模拟 num_return_sequences 中不同序列提前结束。"""

    def __init__(self, eos_id, schedule):
        self.eos_id, self.schedule, self.n = eos_id, schedule, 0

    def __call__(self, input_ids, scores):
        for row, at in enumerate(self.schedule):
            if self.n == at:
                scores[row, self.eos_id] = 1e4
        self.n += 1
        return scores


class MaskDiscreteTraj(LogitsProcessor):
    """对应 ExpertLogitsProcessor：屏蔽一段离散轨迹 token 的 logits。"""

    def __call__(self, input_ids, scores):
        scores[:, 100:110] = float("-inf")
        return scores


def generate(model, prompt, schedule):
    gen = model.generation_config
    gen.do_sample, gen.top_p, gen.temperature = True, 0.98, 1.0
    gen.num_return_sequences, gen.max_new_tokens = len(schedule), 20
    gen.return_dict_in_generate, gen.output_logits, gen.pad_token_id = True, True, 0
    return model.generate(
        input_ids=prompt,
        generation_config=gen,
        stopping_criteria=[StopAfterEOS(eos_token_id=EOS)],
        logits_processor=[MaskDiscreteTraj(), StaggeredEOS(EOS, schedule)],
        use_cache=True,
    )


def build_position_ids_and_mask(offset, cache_len, b):
    """逐行复刻 alpamayo_r1.py:334-353。"""
    position_ids = einops.repeat(torch.arange(N_NEW), "l -> 3 b l", b=b).clone()
    rope_deltas = torch.zeros((b, 1), dtype=torch.long)  # 真实为 (B,1) 的 mrope delta
    position_ids = position_ids + (rope_deltas + offset[:, None])
    attention_mask = torch.zeros((b, 1, N_NEW, cache_len + N_NEW), dtype=torch.float32)
    for i in range(b):
        attention_mask[i, :, :, offset[i]:-N_NEW] = torch.finfo(torch.float32).min
    return position_ids, attention_mask


def main():
    model = build_model()
    expert = model.model.language_model
    prompt = torch.randint(11, 100, (1, 10))
    out = generate(model, prompt, [3, 6])

    seq, cache = out.sequences, out.past_key_values
    seq_len, cache_len, b = seq.shape[1], cache.get_seq_length(), seq.shape[0]
    eos_pos = (seq == EOS).int().argmax(dim=1)
    offset = eos_pos + 1
    print(f"[A] seq_len={seq_len} cache_len={cache_len} eos_pos={eos_pos.tolist()} "
          f"offset={offset.tolist()}")
    print(f"[A] cache_len == seq_len-1 : {cache_len == seq_len - 1}")
    print(f"[A] 最后结束的行 eos 位于 cache 最后一个位置 : "
          f"{(eos_pos == cache_len - 1).any().item()}")
    print(f"[B] 早结束行在 EOS 之后仍为真实 token（非 pad） : "
          f"{[bool((seq[i, offset[i]:cache_len] != 0).any()) for i in range(b)]}")
    print(f"[B] replace_padding_after_eos 后 -> "
          f"{replace_padding_after_eos(seq.clone(), EOS, 0)[0, eos_pos[0] - 1:].tolist()}")

    position_ids, attention_mask = build_position_ids_and_mask(offset, cache_len, b)
    print(f"[pos] position_ids={tuple(position_ids.shape)} mask={tuple(attention_mask.shape)}")
    print(f"[pos] 每行首个动作 token 的位置 : "
          f"{[position_ids[0, i, 0].item() for i in range(b)]} (应 = offset+rope_delta)")

    embeds = torch.randn(b, N_NEW, TEXT_KW["hidden_size"])

    def step(attn=None, is_causal=False):
        o = expert(inputs_embeds=embeds, position_ids=position_ids, past_key_values=cache,
                   attention_mask=attn, use_cache=True, is_causal=is_causal)
        cache.crop(cache_len)  # 对应 alpamayo_r1.py:386
        return o.last_hidden_state[:, -N_NEW:].clone()

    base = step(attention_mask)
    print(f"[D] forward 后 crop 回 cache_len={cache_len} : {cache.get_seq_length() == cache_len}")
    print(f"[D] 连续两步输出一致（可重复去噪） : {torch.allclose(base, step(attention_mask))}")

    saved = [(l.keys.clone(), l.values.clone()) for l in cache.layers]

    # C1：污染 offset 之后的 padding 段
    for i in range(b):
        if offset[i].item() < cache_len:
            for l in cache.layers:
                l.keys[i, :, offset[i].item():, :] = 1e3
                l.values[i, :, offset[i].item():, :] = -1e3
    print(f"[C] 污染 padding 段后输出不变 : {torch.allclose(base, step(attention_mask))}")
    for l, (k, v) in zip(cache.layers, saved):
        l.keys[:], l.values[:] = k, v

    # C2：污染 cache 最后一个位置（对最后结束的行即 <traj_future_start>）
    row = int((eos_pos == cache_len - 1).nonzero()[0])
    for l in cache.layers:
        l.keys[row, :, cache_len - 1, :] = 1e3
        l.values[row, :, cache_len - 1, :] = -1e3
    h = step(attention_mask)
    print(f"[C] 污染 <traj_future_start> 位置后该行输出改变 : "
          f"{not torch.allclose(base[row], h[row])}")
    for l, (k, v) in zip(cache.layers, saved):
        l.keys[:], l.values[:] = k, v

    # C3：去掉 4D mask 作对照
    print(f"[C] 去掉 4D mask 后输出改变 : {not torch.allclose(base, step(None))}")

    # D2：非因果性（未来 token 之间互相可见）
    emb2 = embeds.clone()
    emb2[:, 0, :] += 10.0
    o = expert(inputs_embeds=emb2, position_ids=position_ids, past_key_values=cache,
               attention_mask=attention_mask, use_cache=True, is_causal=False)
    cache.crop(cache_len)
    print(f"[D] 非因果：改第0个未来 token 影响最后一个 : "
          f"{not torch.allclose(base[:, -1], o.last_hidden_state[:, -1])}")

    # E：num_traj_sets > 1
    try:
        expert(inputs_embeds=torch.randn(b * 2, N_NEW, TEXT_KW["hidden_size"]),
               position_ids=position_ids, past_key_values=cache,
               attention_mask=attention_mask, use_cache=True, is_causal=False)
        print("[E] num_traj_sets>1 未报错（意外）")
    except RuntimeError as exc:
        print(f"[E] num_traj_sets>1 必崩 : {str(exc)[:110]}")
    finally:
        cache.crop(cache_len)

    # F：bf16 模型 + float32 mask（CPU 用 math 后端，仅作参考）
    mb = build_model(torch.bfloat16)
    outb = generate(mb, prompt, [3, 6])
    cb_len = outb.past_key_values.get_seq_length()
    try:
        mb.model.language_model(
            inputs_embeds=embeds.to(torch.bfloat16), position_ids=position_ids,
            past_key_values=outb.past_key_values,
            attention_mask=attention_mask[:, :, :, : cb_len + N_NEW],
            use_cache=True, is_causal=False,
        )
        print("[F] bf16 + float32 mask 前向 ok（CPU sdpa）")
    except RuntimeError as exc:
        print(f"[F] bf16 + float32 mask 失败 : {str(exc)[:110]}")


if __name__ == "__main__":
    main()
