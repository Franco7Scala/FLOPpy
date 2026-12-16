import gc
import os
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    PaliGemmaForConditionalGeneration,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
    ResNetForImageClassification,
    ViTForImageClassification,
)

from floppy import FLOPpyTracker

# ==============================================================================
# GLOBAL CONFIGURATION AND UTILITIES
# ==============================================================================
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
model_text = "distilgpt2"
model_vision = "microsoft/resnet-50"
model_vlm = "hf-internal-testing/tiny-random-PaliGemmaForConditionalGeneration"  # Using the tiny version for fast CI tests

if device == "cpu":
    print("⚠️ WARNING: Running on CPU. Multi-GPU branch falls back to heterogeneous CPU+CPU/device check.")


def clear_vram():
    """Forces memory cleanup between tests."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def print_header(title):
    print("\n" + "=" * 80)
    print(f" 🚀 TEST: {title}")
    print("=" * 80)


passed_tests = 0
failed_tests = 0


def evaluate_test(condition, success_msg, fail_msg):
    global passed_tests, failed_tests
    if condition:
        passed_tests += 1
        print(f"✅ PASS: {success_msg}")
    else:
        failed_tests += 1
        print(f"❌ FAIL: {fail_msg}")


# Setup base Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_text)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ==============================================================================
# TEST 1: QUANTIZED ESCAPE HATCH & PRECISION BOPS SCALING (FP32 vs FP16 vs 4-bit)
# ==============================================================================
print_header("Quantization Escape Hatch & Bit-Width BOPs Scaling")


class Linear4bit(nn.Module):
    """Minimal stub matching FLOPpy's quantized escape-hatch module contract."""

    def __init__(self, in_features: int, out_features: int, bits: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : self.out_features]


# 1.1 Deterministic 4-bit escape hatch verification (CPU & CUDA)
quant_model = nn.Sequential(Linear4bit(128, 64, bits=4)).to(device).eval()
x_q = torch.randn(4, 128, device=device)

tracker_q = FLOPpyTracker(run_name="quant_4bit")
tracker_q.run(model=quant_model)
with torch.no_grad():
    quant_model(x_q)
rep_q = tracker_q.report()
tracker_q.stop()

expected_q_flops = 2 * 4 * 128 * 64 + (128 * 64)  # matmul + dequant
expected_q_bops = (2 * 4 * 128 * 64) * 4 + (128 * 64) * 16
print(f"4-bit Escape Hatch : {rep_q.model_forward_flop} FLOPs | {rep_q.model_forward_bop} BOPs | AI: {rep_q.arithmetic_intensity:.2f}")

evaluate_test(
    rep_q.model_forward_flop == expected_q_flops,
    f"4-bit quantized escape hatch computed exact FLOPs ({expected_q_flops}).",
    f"Unexpected 4-bit FLOPs: {rep_q.model_forward_flop} vs {expected_q_flops}",
)
evaluate_test(
    rep_q.model_forward_bop == expected_q_bops,
    f"4-bit quantized escape hatch computed exact BOPs ({expected_q_bops}).",
    f"Unexpected 4-bit BOPs: {rep_q.model_forward_bop} vs {expected_q_bops}",
)
evaluate_test(
    rep_q.arithmetic_intensity > 0,
    f"4-bit quantized Arithmetic Intensity is positive ({rep_q.arithmetic_intensity:.2f} FLOPs/Byte).",
    "4-bit quantized AI failed.",
)

# 1.2 FP32 vs FP16 bit-width BOPs scaling
lin_fp32 = nn.Linear(64, 64, bias=False).to(device=device, dtype=torch.float32).eval()
lin_fp16 = nn.Linear(64, 64, bias=False).to(device=device, dtype=torch.float16).eval()
x32 = torch.randn(8, 64, device=device, dtype=torch.float32)
x16 = x32.to(torch.float16)

t32 = FLOPpyTracker(run_name="bops_fp32")
t32.run(model=lin_fp32)
with torch.no_grad():
    lin_fp32(x32)
r32 = t32.report()
t32.stop()

t16 = FLOPpyTracker(run_name="bops_fp16")
t16.run(model=lin_fp16)
with torch.no_grad():
    lin_fp16(x16)
r16 = t16.report()
t16.stop()

print(f"FP32 vs FP16 BOPs  : FP32={r32.model_forward_bop} | FP16={r16.model_forward_bop}")
evaluate_test(
    r32.model_forward_flop == r16.model_forward_flop and r32.model_forward_bop == r16.model_forward_bop * 2,
    "FP16 keeps equal FLOPs while halving BOPs vs FP32.",
    f"BOPs bit-width scaling mismatch: FP32={r32.model_forward_bop}, FP16={r16.model_forward_bop}",
)

del quant_model, lin_fp32, lin_fp16, tracker_q, t32, t16
clear_vram()

# ==============================================================================
# TEST 2: AUTOREGRESSIVE KV-CACHE EFFICIENCY
# ==============================================================================
print_header("Autoregressive KV-Cache Efficiency (use_cache=True vs False)")

kv_model = AutoModelForCausalLM.from_pretrained(model_text).to(device).eval()
kv_inputs = tokenizer("The future of green AI is", return_tensors="pt").to(device)

tracker_kv_on = FLOPpyTracker(run_name="kv_on")
tracker_kv_on.run(model=kv_model)
with torch.no_grad():
    kv_model.generate(
        **kv_inputs,
        max_new_tokens=20,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
flops_kv_on = tracker_kv_on.report().model_forward_flop
tracker_kv_on.stop()

tracker_kv_off = FLOPpyTracker(run_name="kv_off")
tracker_kv_off.run(model=kv_model)
with torch.no_grad():
    kv_model.generate(
        **kv_inputs,
        max_new_tokens=20,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )
flops_kv_off = tracker_kv_off.report().model_forward_flop
tracker_kv_off.stop()

print(f"KV-Cache ON  : {flops_kv_on / 1e6:.2f} MFLOPs")
print(f"KV-Cache OFF : {flops_kv_off / 1e6:.2f} MFLOPs (ratio={flops_kv_on / flops_kv_off:.3f})")

evaluate_test(
    flops_kv_on > 0 and flops_kv_on < flops_kv_off * 0.30,
    f"KV-Cache reduced autoregressive generation FLOPs cleanly ({flops_kv_on / flops_kv_off:.2f}x).",
    f"KV-Cache check failed: on={flops_kv_on}, off={flops_kv_off}",
)

del kv_model, tracker_kv_on, tracker_kv_off
clear_vram()

# ==============================================================================
# TEST 3: MIXTURE OF EXPERTS (MoE) SPARSE ROUTING
# ==============================================================================
print_header("Mixture of Experts (MoE) - Sparse Top-K vs Dense Routing")


def build_tiny_moe(top_k: int) -> Qwen2MoeForCausalLM:
    cfg = Qwen2MoeConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=top_k,
    )
    return Qwen2MoeForCausalLM(cfg).to(device).eval()


moe_top2 = build_tiny_moe(top_k=2)
moe_top8 = build_tiny_moe(top_k=8)
moe_ids = torch.randint(0, 1024, (2, 16), device=device)

t_moe2 = FLOPpyTracker(run_name="moe_top2")
t_moe2.run(model=moe_top2)
with torch.no_grad():
    moe_top2(input_ids=moe_ids)
rep_moe2 = t_moe2.report()
t_moe2.stop()

t_moe8 = FLOPpyTracker(run_name="moe_top8")
t_moe8.run(model=moe_top8)
with torch.no_grad():
    moe_top8(input_ids=moe_ids)
rep_moe8 = t_moe8.report()
t_moe8.stop()

print(f"MoE Top-2 : {rep_moe2.model_forward_flop / 1e6:.2f} MFLOPs | AI: {rep_moe2.arithmetic_intensity:.2f}")
print(f"MoE Top-8 : {rep_moe8.model_forward_flop / 1e6:.2f} MFLOPs")

evaluate_test(
    rep_moe2.model_forward_flop > 0 and rep_moe2.model_forward_flop < rep_moe8.model_forward_flop * 0.70,
    "MoE tracker captures only active Top-K routed experts.",
    f"Sparse MoE routing scaling failed: top2={rep_moe2.model_forward_flop}, top8={rep_moe8.model_forward_flop}",
)
evaluate_test(
    rep_moe2.arithmetic_intensity > 0,
    f"MoE Arithmetic Intensity is positive ({rep_moe2.arithmetic_intensity:.2f} FLOPs/Byte).",
    "MoE AI failed.",
)

del moe_top2, moe_top8, t_moe2, t_moe8
clear_vram()

# ==============================================================================
# TEST 4: ACTIVATION / GRADIENT CHECKPOINTING (2x -> 3x Backward Scaling)
# ==============================================================================
print_header("Activation Checkpointing - Backward Re-computation Multiplier")

ckpt_model = AutoModelForCausalLM.from_pretrained(model_text).to(device).train()
ckpt_inputs = tokenizer("Activation checkpointing doubles forward cost in backward.", return_tensors="pt").to(device)
ckpt_inputs["labels"] = ckpt_inputs["input_ids"].clone()

t_nockpt = FLOPpyTracker(run_name="no_ckpt")
t_nockpt.run(model=ckpt_model)
ckpt_model(**ckpt_inputs).loss.backward()
r_nockpt = t_nockpt.report()
t_nockpt.stop()
ckpt_model.zero_grad()

if hasattr(ckpt_model, "activation_checkpointing_enable"):
    ckpt_model.activation_checkpointing_enable()
else:
    ckpt_model.gradient_checkpointing_enable()

t_ckpt = FLOPpyTracker(run_name="with_ckpt")
t_ckpt.run(model=ckpt_model)
ckpt_model(**ckpt_inputs).loss.backward()
r_ckpt = t_ckpt.report()
t_ckpt.stop()

mult_nockpt = r_nockpt.model_backward_flop / r_nockpt.model_forward_flop
mult_ckpt = r_ckpt.model_backward_flop / r_ckpt.model_forward_flop
print(f"Checkpointing OFF : fwd={r_nockpt.model_forward_flop / 1e6:.2f}M, bwd/fwd={mult_nockpt:.2f}x")
print(f"Checkpointing ON  : fwd={r_ckpt.model_forward_flop / 1e6:.2f}M, bwd/fwd={mult_ckpt:.2f}x")

evaluate_test(
    abs(mult_nockpt - 2.0) < 1e-3 and abs(mult_ckpt - 3.0) < 1e-3,
    f"Activation checkpointing properly shifted backward multiplier ({mult_nockpt:.2f}x -> {mult_ckpt:.2f}x).",
    f"Unexpected checkpointing multipliers: off={mult_nockpt:.2f}x, on={mult_ckpt:.2f}x",
)

del ckpt_model, t_nockpt, t_ckpt
clear_vram()

# ==============================================================================
# TEST 5: BASE LoRA PARAMETER FREEZING (vs Full Fine-Tuning)
# ==============================================================================
print_header("Base LoRA Parameter Freezing - Backward & Optimizer Savings")

full_model = AutoModelForCausalLM.from_pretrained(model_text).to(device).train()
full_opt = torch.optim.AdamW(full_model.parameters(), lr=1e-4)
lora_inputs = tokenizer("Parameter efficient fine tuning reduces backward and optimizer cost.", return_tensors="pt").to(device)
lora_inputs["labels"] = lora_inputs["input_ids"].clone()

t_full = FLOPpyTracker(run_name="full_ft")
t_full.run(model=full_model, optimizer=full_opt)
full_opt.zero_grad()
full_model(**lora_inputs).loss.backward()
full_opt.step()
rep_full = t_full.report()
t_full.stop()
del full_model, full_opt, t_full
clear_vram()

base_for_lora = AutoModelForCausalLM.from_pretrained(model_text).to(device)
lora_model = get_peft_model(base_for_lora, LoraConfig(r=8, target_modules=["c_attn"])).train()
lora_opt = torch.optim.AdamW(lora_model.parameters(), lr=1e-4)

t_lora = FLOPpyTracker(run_name="base_lora")
t_lora.run(model=lora_model, optimizer=lora_opt)
lora_opt.zero_grad()
lora_model(**lora_inputs).loss.backward()
lora_opt.step()
rep_lora = t_lora.report()
t_lora.stop()

print(f"Full FT Backward/Opt : {rep_full.model_backward_flop / 1e6:.2f}M / {rep_full.optimizer_flop / 1e6:.2f}M")
print(f"LoRA Backward/Opt    : {rep_lora.model_backward_flop / 1e6:.2f}M / {rep_lora.optimizer_flop / 1e6:.4f}M")

evaluate_test(
    rep_lora.model_backward_flop < rep_full.model_backward_flop * 0.60,
    "LoRA properly scaled backward FLOPs down according to trainable parameter ratio.",
    f"LoRA backward savings failed: lora={rep_lora.model_backward_flop}, full={rep_full.model_backward_flop}",
)
evaluate_test(
    rep_lora.optimizer_flop > 0 and rep_lora.optimizer_flop < rep_full.optimizer_flop * 0.02,
    "LoRA optimizer FLOPs reflect only small trainable adapter weights (<2% of Full FT).",
    f"LoRA optimizer FLOPs anomalous: lora={rep_lora.optimizer_flop}, full={rep_full.optimizer_flop}",
)

del lora_model, base_for_lora, lora_opt, t_lora
clear_vram()

# ==============================================================================
# TEST 6: CNN (ResNet-50) + LoRA
# ==============================================================================
print_header("CNN (ResNet-50) + LoRA - Forward, Backward & Optimizer Workload")

base_cnn = ResNetForImageClassification.from_pretrained(model_vision).to(device)
lora_cnn_cfg = LoraConfig(r=16, target_modules=["convolution"], modules_to_save=["classifier"])
peft_cnn = get_peft_model(base_cnn, lora_cnn_cfg)
peft_cnn.train()

opt_cnn = torch.optim.AdamW(peft_cnn.parameters(), lr=1e-4)
inputs_cnn = {
    "pixel_values": torch.randn(1, 3, 224, 224).to(device),
    "labels": torch.tensor([1]).to(device),
}

tracker_cnn = FLOPpyTracker(run_name="resnet")
tracker_cnn.run(model=peft_cnn, optimizer=opt_cnn)

opt_cnn.zero_grad()
loss_cnn = peft_cnn(**inputs_cnn).loss
loss_cnn.backward()
opt_cnn.step()

rep_cnn = tracker_cnn.report()
fw_gflops = rep_cnn.model_forward_flop / 1e9
ai_cnn = rep_cnn.arithmetic_intensity

print(f"ResNet Forward : {fw_gflops:.2f} GFLOPs | BOPs: {rep_cnn.model_forward_bop / 1e9:.2f} GBOPs")
print(f"ResNet Backward: {rep_cnn.model_backward_flop / 1e9:.2f} GFLOPs")
print(f"ResNet AI      : {ai_cnn:.2f} FLOPs/Byte")

evaluate_test(7.5 < fw_gflops < 9.5, "ResNet-50 Forward FLOPs matches theoretical ~8-9 GFLOPs.", f"Anomalous CNN FLOPs: {fw_gflops:.2f} GFLOPs")
evaluate_test(rep_cnn.model_backward_flop > rep_cnn.model_forward_flop, "Backward cost properly exceeds Forward cost in CNNs.", "Backward scaling failed.")
evaluate_test(ai_cnn > 0, f"ResNet-50 Arithmetic Intensity is positive ({ai_cnn:.2f} FLOPs/Byte).", "ResNet-50 Arithmetic Intensity calculation failed.")

tracker_cnn.stop()
del peft_cnn, tracker_cnn
clear_vram()

# ==============================================================================
# TEST 7: ALIGNMENT (DPO vs SimPO)
# ==============================================================================
print_header("Alignment Methods - DPO (with Reference) vs SimPO (Reference-Free)")

ref_model = AutoModelForCausalLM.from_pretrained(model_text).to(device).eval()
policy_dpo = AutoModelForCausalLM.from_pretrained(model_text).to(device).train()
for p in ref_model.parameters():
    p.requires_grad = False
opt_dpo = torch.optim.AdamW(policy_dpo.parameters(), lr=1e-5)

inputs_c = tokenizer("Green AI is FLOPpy.", return_tensors="pt").to(device)
inputs_r = tokenizer("Green AI is useless.", return_tensors="pt").to(device)


def dpo_loss_sim(p_c, p_r, r_c, r_r):
    return (p_c.sum() - p_r.sum() - r_c.sum() + r_r.sum()) * 0.1


tracker_ref = FLOPpyTracker(run_name="dpo_ref")
tracker_ref.run(model=ref_model)
tracker_pol = FLOPpyTracker(run_name="dpo_pol")
tracker_pol.run(model=policy_dpo, optimizer=opt_dpo)

opt_dpo.zero_grad()
with torch.no_grad():
    r_c, r_r = ref_model(**inputs_c).logits, ref_model(**inputs_r).logits
p_c, p_r = policy_dpo(**inputs_c).logits, policy_dpo(**inputs_r).logits
loss_dpo = dpo_loss_sim(p_c, p_r, r_c, r_r)
loss_dpo.backward()
opt_dpo.step()

rep_ref = tracker_ref.report()
rep_pol = tracker_pol.report()
dpo_total_flops = rep_ref.overall_flop + rep_pol.overall_flop
tracker_ref.stop()
tracker_pol.stop()

policy_simpo = AutoModelForCausalLM.from_pretrained(model_text).to(device).train()
opt_simpo = torch.optim.AdamW(policy_simpo.parameters(), lr=1e-5)


def simpo_loss_sim(p_c, p_r):
    return -F.logsigmoid((p_c.sum() - p_r.sum()))


tracker_simpo = FLOPpyTracker(run_name="simpo_pol")
tracker_simpo.run(model=policy_simpo, optimizer=opt_simpo)

opt_simpo.zero_grad()
p_c_s, p_r_s = policy_simpo(**inputs_c).logits, policy_simpo(**inputs_r).logits
loss_simpo = simpo_loss_sim(p_c_s, p_r_s)
loss_simpo.backward()
opt_simpo.step()

simpo_total_flops = tracker_simpo.report().overall_flop
tracker_simpo.stop()

print(f"Total DPO Cost   : {dpo_total_flops / 1e6:.2f} MFLOPs")
print(f"Total SimPO Cost : {simpo_total_flops / 1e6:.2f} MFLOPs")

evaluate_test(rep_ref.model_backward_flop == 0, "Frozen reference model accumulated 0 backward FLOPs.", f"Reference model accumulated phantom backward FLOPs: {rep_ref.model_backward_flop}")
evaluate_test(simpo_total_flops < dpo_total_flops, "SimPO is demonstrably cheaper than DPO (no Reference Model overhead).", "SimPO cost is anomalous.")
ratio = simpo_total_flops / dpo_total_flops
evaluate_test(0.65 < ratio < 0.85, f"SimPO saves ~25% FLOPs vs DPO (Ratio: {ratio:.2f}).", f"Unexpected ratio: {ratio:.2f}")

del ref_model, policy_dpo, policy_simpo, tracker_ref, tracker_pol, tracker_simpo
clear_vram()

# ==============================================================================
# TEST 8: GRADIENT ACCUMULATION
# ==============================================================================
print_header("Gradient Accumulation - Optimizer Update Frequency")

acc_model = AutoModelForCausalLM.from_pretrained(model_text).to(device).train()
acc_opt = torch.optim.AdamW(acc_model.parameters(), lr=1e-5)
inputs_acc = tokenizer("Accumulate gradients over steps.", return_tensors="pt").to(device)
inputs_acc["labels"] = inputs_acc["input_ids"].clone()

tracker_acc = FLOPpyTracker(run_name="grad_acc")
tracker_acc.run(model=acc_model, optimizer=acc_opt)

steps = 4
acc_opt.zero_grad()
for _ in range(steps):
    loss = acc_model(**inputs_acc).loss / steps
    loss.backward()

acc_opt.step()
rep_acc = tracker_acc.report()

fw_flops = rep_acc.model_forward_flop
bw_flops = rep_acc.model_backward_flop
opt_flops = rep_acc.optimizer_flop

print(f"Forward (x4)  : {fw_flops / 1e6:.2f} MFLOPs")
print(f"Backward (x4) : {bw_flops / 1e6:.2f} MFLOPs")
print(f"Optimizer (x1): {opt_flops / 1e6:.2f} MFLOPs")

evaluate_test(bw_flops > fw_flops * 1.5, "Backward FLOPs correctly accumulated across multiple steps.", "Backward accumulation failed.")
evaluate_test(opt_flops < (bw_flops / steps), "Optimizer FLOPs stayed low, reflecting a single parameter update.", "Optimizer was incorrectly tracked on every step.")

tracker_acc.stop()
del acc_model, tracker_acc
clear_vram()

# ==============================================================================
# TEST 9: MULTIMODAL (PaliGemma VLM)
# ==============================================================================
print_header("Multimodal Graph - Vision + Language (PaliGemma)")

processor = AutoProcessor.from_pretrained(model_vlm)
vlm_model = PaliGemmaForConditionalGeneration.from_pretrained(model_vlm, torch_dtype=torch.float32).to(device)
vlm_model.eval()

image = Image.new("RGB", (224, 224), color="blue")
inputs_vlm = processor(text="caption en", images=image, return_tensors="pt").to(device)

tracker_vlm = FLOPpyTracker(run_name="vlm")
tracker_vlm.run(model=vlm_model)

with torch.no_grad():
    vlm_model(**inputs_vlm)

rep_vlm = tracker_vlm.report()
tracker_vlm.stop()
print(f"Multimodal Forward : {rep_vlm.model_forward_flop / 1e6:.2f} MFLOPs")
print(f"Multimodal AI      : {rep_vlm.arithmetic_intensity:.2f} FLOPs/Byte")

evaluate_test(rep_vlm.model_forward_flop > 0, "FLOPpy successfully mapped a heterogeneous Vision-Language graph.", "Failed to track VLM.")
evaluate_test(rep_vlm.arithmetic_intensity > 0, f"VLM Arithmetic Intensity is positive ({rep_vlm.arithmetic_intensity:.2f} FLOPs/Byte).", "VLM Arithmetic Intensity calculation failed.")

del vlm_model, tracker_vlm
clear_vram()

# ==============================================================================
# TEST 10: TRACKER LIFECYCLE (On / Off / Reattach)
# ==============================================================================
print_header("Lifecycle Resilience - Attach, Detach, and Reattach")

lc_model = nn.Sequential(nn.Linear(10, 16), nn.Linear(16, 3)).to(device)
lc_opt = torch.optim.Adam(lc_model.parameters(), lr=1e-3)
x_lc, y_lc = torch.randn(16, 10).to(device), torch.randn(16, 3).to(device)

tracker_lc = FLOPpyTracker(run_name="lifecycle")


def run_mini_step():
    lc_opt.zero_grad()
    loss = F.mse_loss(lc_model(x_lc), y_lc)
    loss.backward()
    lc_opt.step()


tracker_lc.run(model=lc_model, optimizer=lc_opt)
run_mini_step()
flops_p1 = tracker_lc.report().overall_flop

tracker_lc.stop()
run_mini_step()
flops_p2 = tracker_lc.report().overall_flop

tracker_lc.run(model=lc_model, optimizer=lc_opt)
run_mini_step()
run_mini_step()
flops_p3 = tracker_lc.report().overall_flop

print(f"Phase 1 (ON - 1 step)     : {flops_p1} FLOPs")
print(f"Phase 2 (OFF - 1 step)    : {flops_p2} FLOPs")
print(f"Phase 3 (RE-ON - 2 steps) : {flops_p3} FLOPs")

evaluate_test(flops_p1 == flops_p2, "Detaching stopped all hardware profiling safely.", "Ghost tracking detected!")
evaluate_test(flops_p3 == flops_p1 * 2, "Reattaching correctly started a clean, active tracking session.", "State corruption on reattach.")

tracker_lc.stop()
del lc_model, tracker_lc
clear_vram()

# ==============================================================================
# TEST 11: MULTI-GPU MODEL PARALLELISM
# ==============================================================================
print_header("Multi-Device Pipeline - Model Parallelism")

if torch.cuda.device_count() >= 2:
    dev0, dev1 = "cuda:0", "cuda:1"
else:
    dev0, dev1 = device, "cpu"


class SplitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.p1 = nn.Linear(1024, 2048).to(dev0)
        self.p2 = nn.Linear(2048, 10).to(dev1)

    def forward(self, x):
        x = x.to(dev0)
        return self.p2(self.p1(x).to(dev1))


split_model = SplitNet()
split_opt = torch.optim.AdamW(split_model.parameters(), lr=1e-3)
x_split = torch.randn(128, 1024)
y_split = torch.empty(128, dtype=torch.long).random_(10).to(dev1)

tracker_split = FLOPpyTracker(run_name="split")
tracker_split.run(model=split_model, optimizer=split_opt)

split_opt.zero_grad()
loss_split = F.cross_entropy(split_model(x_split), y_split)
loss_split.backward()
split_opt.step()

rep_split = tracker_split.report()
print(f"Distributed Forward : {rep_split.model_forward_flop / 1e6:.2f} MFLOPs")
print(f"Distributed Backward: {rep_split.model_backward_flop / 1e6:.2f} MFLOPs")

evaluate_test(rep_split.overall_flop > 0, "Successfully tracked logic crossing device boundaries.", "Failed to track multi-device execution.")

tracker_split.stop()
del split_model, tracker_split
clear_vram()

# ==============================================================================
# TEST 12: SCIKIT-LEARN ROBUSTNESS & AI
# ==============================================================================
print_header("Scikit-Learn Workload & Arithmetic Intensity")

X_sk, y_sk = make_classification(n_samples=500, n_features=20, random_state=42)


def eval_sklearn(model_cls, kwargs, name):
    mod = model_cls(**kwargs)
    trk = FLOPpyTracker(run_name=name)
    trk.run(model=mod)
    mod.fit(X_sk, y_sk)
    mod.predict(X_sk)
    rep = trk.report()
    trk.stop()
    return rep


rep_rf_10 = eval_sklearn(RandomForestClassifier, {"n_estimators": 10, "random_state": 42}, "rf10")
rep_rf_100 = eval_sklearn(RandomForestClassifier, {"n_estimators": 100, "random_state": 42}, "rf100")
rep_svm = eval_sklearn(SVC, {"kernel": "rbf"}, "svm")

f_10, f_100, f_svm = rep_rf_10.overall_flop, rep_rf_100.overall_flop, rep_svm.overall_flop
ai_100 = rep_rf_100.arithmetic_intensity

print(f"RF (10 trees)  : {f_10 / 1e6:.2f} MFLOPs")
print(f"RF (100 trees) : {f_100 / 1e6:.2f} MFLOPs | AI: {ai_100:.2f} FLOPs/Byte")
print(f"SVM (RBF)      : {f_svm / 1e6:.2f} MFLOPs")

evaluate_test(f_100 > f_10 * 8, "Random Forest FLOPs scale accurately with n_estimators.", "Sklearn heuristic missed scaling.")
evaluate_test(ai_100 > 10, "Tree ensembles correctly exhibit high cache-friendly Arithmetic Intensity.", "Sklearn Arithmetic Intensity calculation failed.")

# ==============================================================================
# TEST 13: VISION TRANSFORMER (ViT) + LoRA
# ==============================================================================
print_header("Vision Transformer (ViT) + LoRA Workload")

vit_model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224").to(device)

target_modules = set()
for name, module in vit_model.named_modules():
    if isinstance(module, torch.nn.Linear) and "classifier" not in name:
        target_modules.add(name.split(".")[-1])

vit_lora_cfg = LoraConfig(r=16, target_modules=list(target_modules))
peft_vit = get_peft_model(vit_model, vit_lora_cfg)
peft_vit.train()

opt_vit = torch.optim.AdamW(peft_vit.parameters(), lr=1e-4)
inputs_vit = {
    "pixel_values": torch.randn(1, 3, 224, 224).to(device),
    "labels": torch.tensor([1]).to(device),
}

tracker_vit = FLOPpyTracker(run_name="vit_lora")
tracker_vit.run(model=peft_vit, optimizer=opt_vit)

opt_vit.zero_grad()
loss_vit = peft_vit(**inputs_vit).loss
loss_vit.backward()
opt_vit.step()

rep_vit = tracker_vit.report()
tracker_vit.stop()
vit_fw_gflops = rep_vit.model_forward_flop / 1e9
print(f"ViT-LoRA Forward: {vit_fw_gflops:.2f} GFLOPs | AI: {rep_vit.arithmetic_intensity:.2f} FLOPs/Byte")
print(f"ViT-LoRA Total  : {rep_vit.overall_flop / 1e9:.2f} GFLOPs")

evaluate_test(
    34.0 < vit_fw_gflops < 38.5,
    f"ViT-Base/16 + LoRA Forward FLOPs matches theoretical ~36.2 GFLOPs ({vit_fw_gflops:.2f}).",
    f"Anomalous ViT-LoRA Forward FLOPs: {vit_fw_gflops:.2f} GFLOPs",
)
evaluate_test(rep_vit.arithmetic_intensity > 0, "ViT-LoRA Arithmetic Intensity is positive.", "ViT-LoRA AI failed.")

del peft_vit, tracker_vit
clear_vram()

# ==============================================================================
# TEST 14: MULTI-ADAPTER (LoRA Duo)
# ==============================================================================
print_header("Multi-Adapter (LoRA Duo) Workload")

base_multi = AutoModelForCausalLM.from_pretrained(model_text).to(device)
model_multi = get_peft_model(base_multi, LoraConfig(r=8, target_modules=["c_attn"]), adapter_name="adapter_A")
model_multi.add_adapter("adapter_B", LoraConfig(r=16, target_modules=["c_attn"]))
model_multi.set_adapter("adapter_B")
model_multi.train()

for name, param in model_multi.named_parameters():
    if "lora_" in name:
        param.requires_grad = True

opt_multi = torch.optim.AdamW(model_multi.parameters(), lr=1e-4)
inputs_multi = tokenizer("Multi-adapter execution test.", return_tensors="pt").to(device)
inputs_multi["labels"] = inputs_multi["input_ids"].clone()

tracker_multi = FLOPpyTracker(run_name="multi_lora")
tracker_multi.run(model=model_multi, optimizer=opt_multi)

opt_multi.zero_grad()
loss_multi = model_multi(**inputs_multi).loss
loss_multi.backward()
opt_multi.step()

rep_multi = tracker_multi.report()
tracker_multi.stop()
print(f"Multi-Adapter Forward  : {rep_multi.model_forward_flop / 1e6:.2f} MFLOPs")
print(f"Multi-Adapter Backward : {rep_multi.model_backward_flop / 1e6:.2f} MFLOPs")

evaluate_test(rep_multi.overall_flop > 0, "Successfully tracked dual active LoRA adapters simultaneously.", "Failed on multi-adapter routing.")

del model_multi, tracker_multi
clear_vram()

# ==============================================================================
# TEST 15: RECURRENT (LSTM) ANALYTICAL FLOPs & GNN (GCN) GRAPH SCALING
# ==============================================================================
print_header("Recurrent (LSTM) Analytical FLOPs & GNN (GCN) Scaling")


class MiniLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(16, 32, batch_first=True)
        self.fc = nn.Linear(32, 4)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


lstm_model = MiniLSTM().to(device).train()
lstm_opt = torch.optim.AdamW(lstm_model.parameters(), lr=1e-3)
lstm_crit = nn.CrossEntropyLoss()
x_lstm = torch.randn(4, 10, 16, device=device)
y_lstm = torch.randint(0, 4, (4,), device=device)

tracker_lstm = FLOPpyTracker(run_name="lstm_exact")
tracker_lstm.run(model=lstm_model, optimizer=lstm_opt, criterion=lstm_crit)
lstm_opt.zero_grad()
loss_lstm = lstm_crit(lstm_model(x_lstm), y_lstm)
loss_lstm.backward()
lstm_opt.step()
rep_lstm = tracker_lstm.report()
tracker_lstm.stop()

# Exact theoretical forward FLOPs:
# LSTM (B*T=40): 2*40*(128*16 + 128*32) + 40*(128+128) + 40*32*10 = 491,520 + 10,240 + 12,800 = 514,560
# Linear (4x32 @ 32x4 + bias): 2*4*32*4 + 4*4 = 1,040 => Total = 515,600
print(f"LSTM Forward : {rep_lstm.model_forward_flop} FLOPs | LossFwd: {rep_lstm.loss_forward_flop} | Opt: {rep_lstm.optimizer_flop} | AI: {rep_lstm.arithmetic_intensity:.2f}")
evaluate_test(
    rep_lstm.model_forward_flop == 515_600 and rep_lstm.loss_forward_flop > 0 and rep_lstm.optimizer_flop > 0 and rep_lstm.arithmetic_intensity > 0,
    "LSTM forward FLOPs match exact analytical formula (515,600) with criterion, optimizer & AI.",
    f"LSTM check failed: fwd={rep_lstm.model_forward_flop}, loss_fwd={rep_lstm.loss_forward_flop}, opt={rep_lstm.optimizer_flop}",
)
del lstm_model, tracker_lstm
clear_vram()

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv

    class TwoLayerGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(64, 32)
            self.conv2 = GCNConv(32, 7)

        def forward(self, data):
            x = F.relu(self.conv1(data.x, data.edge_index))
            return F.log_softmax(self.conv2(x, data.edge_index), dim=1)

    gnn_model = TwoLayerGCN().to(device).train()
    gnn_crit = nn.NLLLoss()
    data_1x = Data(
        x=torch.randn((500, 64)),
        edge_index=torch.randint(0, 500, (2, 2000), dtype=torch.long),
        y=torch.randint(0, 7, (500,), dtype=torch.long),
    ).to(device)
    data_2x = Data(
        x=torch.randn((1000, 64)),
        edge_index=torch.randint(0, 1000, (2, 4000), dtype=torch.long),
        y=torch.randint(0, 7, (1000,), dtype=torch.long),
    ).to(device)

    t_gnn1 = FLOPpyTracker(run_name="gnn_1x")
    t_gnn1.run(model=gnn_model, criterion=gnn_crit)
    with torch.no_grad():
        gnn_crit(gnn_model(data_1x), data_1x.y)
    rep_gnn1 = t_gnn1.report()
    t_gnn1.stop()

    t_gnn2 = FLOPpyTracker(run_name="gnn_2x")
    t_gnn2.run(model=gnn_model, criterion=gnn_crit)
    with torch.no_grad():
        gnn_crit(gnn_model(data_2x), data_2x.y)
    rep_gnn2 = t_gnn2.report()
    t_gnn2.stop()

    print(f"GNN 1x vs 2x : {rep_gnn1.model_forward_flop / 1e6:.2f} MFLOPs vs {rep_gnn2.model_forward_flop / 1e6:.2f} MFLOPs | AI: {rep_gnn2.arithmetic_intensity:.2f}")
    evaluate_test(
        rep_gnn2.model_forward_flop > rep_gnn1.model_forward_flop * 1.8 and rep_gnn2.arithmetic_intensity > 0,
        "GNN FLOPs scale linearly with graph size and report positive AI.",
        f"GNN scaling check failed: 1x={rep_gnn1.model_forward_flop}, 2x={rep_gnn2.model_forward_flop}",
    )
    del gnn_model, t_gnn1, t_gnn2
except ImportError:
    print("⚠️ torch_geometric not installed. Skipping GNN correctness check.")
clear_vram()

# ==============================================================================
# TEST 16: CONTEXT MANAGER API, WRAPPED TOKENIZER, SNAPSHOTS & CSV EXPORT
# ==============================================================================
print_header("Context-Manager API, Wrapped Tokenizer & CSV Export")

cm_model = nn.Sequential(nn.Embedding(len(tokenizer), 16), nn.Linear(16, 4)).to(device).train()
cm_opt = torch.optim.AdamW(cm_model.parameters(), lr=1e-3)
cm_crit = nn.CrossEntropyLoss()

with tempfile.TemporaryDirectory() as tmpdir:
    csv_path = os.path.join(tmpdir, "cm_validation.csv")
    with FLOPpyTracker(run_name="cm_api") as trk:
        trk.start(
            model=cm_model,
            optimizer=cm_opt,
            criterion=cm_crit,
            tokenizer=tokenizer,
            export_path=csv_path,
        )
        tok_ids = trk.tokenizer("Green AI validation run.", return_tensors="pt")["input_ids"].to(device)
        targets_cm = torch.randint(0, 4, (tok_ids.shape[0], tok_ids.shape[1]), device=device)

        cm_opt.zero_grad()
        logits_cm = cm_model(tok_ids).view(-1, 4)
        loss_cm = cm_crit(logits_cm, targets_cm.view(-1))
        loss_cm.backward()
        cm_opt.step()

        snap_b = trk.batch()
        snap_e = trk.epoch()

    rep_cm = trk.report()
    csv_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0

print(f"Preproc ops: {rep_cm.preproc_ops} | Overall FLOPs: {rep_cm.overall_flop} | CSV written: {csv_exists}")
evaluate_test(
    rep_cm.preproc_ops > 0 and snap_b["batch_idx"] == 0 and snap_e["epoch_idx"] == 0 and csv_exists,
    "Context manager, wrapped tokenizer preproc_ops, batch/epoch snapshots & CSV export succeeded.",
    f"CM/CSV check failed: preproc={rep_cm.preproc_ops}, csv_exists={csv_exists}",
)

del cm_model, cm_opt
clear_vram()

print("\n" + "=" * 80)
if failed_tests == 0:
    print(f" 🏁 ALL {passed_tests} TESTS COMPLETED SUCCESSFULLY")
else:
    print(f" ❌ TEST SUITE FINISHED WITH {failed_tests} FAILURES ({passed_tests} PASSED)")
print("=" * 80)
if failed_tests > 0:
    sys.exit(1)
