"""最小复现点 B：token 侧工具函数与主链路前后处理的行为边界。

覆盖：
  1. StopAfterEOS 的"EOS 后再放行一个 token"语义（依赖真实 generate 循环时要配合脚本 A）
  2. replace_padding_after_eos：只擦首个 EOS 之后的 token；pad_token_id=None 会 TypeError
  3. extract_text_tokens：正常 CoC / 截断（无 cot_end）/ 无 cot_start 三种情形
  4. return_extra 的 reshape 与 num_traj_sets 的耦合
  5. replace_pad_token(masked_scatter) 在占位符数量错配时的失败方式

运行
----
    pip install torch==2.8.0 transformers==4.57.1
    python verify/token_utils_check.py       # 仓库根目录执行，仅 CPU
"""

import importlib.util
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "token_utils", REPO / "src/alpamayo_r1/models/token_utils.py"
)
tu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tu)

BASE = REPO / "src/alpamayo_r1/models/base_model.py"


def check_replace_padding():
    print("== 1. replace_padding_after_eos ==")
    ids = torch.tensor([[1, 2, 3, 5, 7, 8], [1, 2, 3, 4, 5, 9]])
    print("  正常:", tu.replace_padding_after_eos(ids.clone(), eos_token_id=5, pad_token_id=0).tolist())
    try:
        tu.replace_padding_after_eos(ids.clone(), eos_token_id=5, pad_token_id=None)
        print("  pad_token_id=None 未报错（意外）")
    except TypeError as exc:
        print("  pad_token_id=None ->", type(exc).__name__, str(exc)[:60])


def check_stop_after_eos():
    print("== 2. StopAfterEOS ==")
    crit = tu.StopAfterEOS(eos_token_id=5)
    seq = torch.zeros(2, 4, dtype=torch.long)
    # 步0：还没有 EOS
    print("  步0(无EOS) ->", crit(seq, None))
    seq = torch.cat([seq, torch.tensor([[5], [7]])], dim=1)
    print("  步1(行0出现EOS) ->", crit(seq, None), " eos_found:", crit.eos_found.tolist())
    seq = torch.cat([seq, torch.tensor([[8], [5]])], dim=1)
    print("  步2(两行都有EOS) ->", crit(seq, None), "（返回 False，仍多放行 1 个 token）")
    seq = torch.cat([seq, torch.tensor([[9], [9]])], dim=1)
    print("  步3 ->", crit(seq, None), "（True，generate 在此停止）")


class FakeTok:
    def __init__(self, strings):
        self.strings = strings

    def batch_decode(self, ids, skip_special_tokens=False):
        assert len(ids) == len(self.strings)
        return self.strings


def check_extract_text():
    print("== 3. extract_text_tokens（return_extra 的 CoC 提取） ==")
    prompt = (
        "<|im_start|>system\nYou are a driving assistant.<|im_end|>\n"
        "<|im_start|>user\n<|image_pad|><|traj_history_start|><|traj_history|>"
        "<|traj_history_end|>output the chain-of-thought<|im_end|>\n"
        "<|im_start|>assistant\n<|cot_start|>"
    )
    ok = prompt + ("Keep lane, slight decel because lead car brakes.<|cot_end|>"
                   "<|meta_action_start|>keep_lane<|meta_action_end|>"
                   "<|traj_future_start|>" + "<|endoftext|>" * 5)
    truncated = prompt + "Keep lane, slight decel" + "<|endoftext|>" * 5
    no_start = "garbage<|cot_end|>" + "<|endoftext|>" * 3
    out = tu.extract_text_tokens(FakeTok([ok, truncated, no_start]), torch.zeros(3, 8))
    print("  cot        :", out["cot"])
    print("  meta_action:", out["meta_action"])
    print("  answer     :", out["answer"], "（未注入 answer_start/end 时恒为空）")


def check_reshape():
    print("== 4. extra 的 reshape([B, ns, nj]) ==")
    for B, ns, nj in [(1, 1, 1), (1, 1, 6), (1, 2, 6), (2, 1, 6)]:
        arr = np.array([f"c{i}" for i in range(B * nj)])
        try:
            print(f"  B={B} ns={ns} nj={nj} -> ok {arr.reshape([B, ns, nj]).shape}")
        except ValueError as exc:
            print(f"  B={B} ns={ns} nj={nj} -> {type(exc).__name__}: {exc}")


def check_masked_scatter():
    print("== 5. replace_pad_token / masked_scatter 的错配行为 ==")
    ids = torch.zeros(1, 10, dtype=torch.long)  # 10 个占位符
    try:
        ids.masked_scatter(ids == 0, torch.arange(3))  # 源少于占位（tokens_per_history_traj 偏小）
    except RuntimeError as exc:
        print("  源 < 占位 ->", type(exc).__name__, str(exc)[:60])
    ids2 = torch.zeros(1, 4, dtype=torch.long)
    out2 = ids2.masked_scatter(ids2 == 0, torch.arange(8))
    print("  源 > 占位 -> 不报错，取前 4 个:", out2.tolist(), "（会静默错位）")


if __name__ == "__main__":
    check_replace_padding()
    check_stop_after_eos()
    check_extract_text()
    check_reshape()
    check_masked_scatter()
