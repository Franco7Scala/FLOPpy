import gc
import statistics
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from peft import LoraConfig, get_peft_model
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    BlipForConditionalGeneration,
    ViTForImageClassification,
)

from floppy import FLOPpyTracker

# Suppress library deprecation noise for clean benchmark output
warnings.filterwarnings("ignore")

# ==============================================================================
# GLOBAL CONFIGURATION AND UTILITIES
# ==============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
is_cuda = device == "cuda"


def get_time_in_millis() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() * 1000.0


def start_timer() -> float:
    gc.collect()
    return get_time_in_millis()


def clear_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" ⏱️ OVERHEAD BENCHMARK: {title}")
    print("=" * 80)


if device == "cpu":
    print("⚠️ WARNING: Running on CPU. CUDA-specific models/paths will run on CPU.")

# Data structure to accumulate results
benchmark_results = []


def run_interleaved_benchmark(
    name: str,
    run_untracked_block_fn,
    run_tracked_block_fn,
    *,
    total_cycles: int,
    rounds: int = 4,
) -> None:
    """
    Executes AB / BA counterbalanced interleaved timing rounds so thermal and
    OS frequency drift cancel symmetrically across Without and With blocks.
    Also verifies tracker.report().overall_flop > 0 on every round.
    """
    block_cycles = max(1, total_cycles // rounds)
    t_no_rounds = []
    t_with_rounds = []
    pct_rounds = []

    for round_idx in range(rounds):
        if round_idx % 2 == 0:
            t_no_r = run_untracked_block_fn(block_cycles)
            t_with_r = run_tracked_block_fn(block_cycles, round_idx)
        else:
            t_with_r = run_tracked_block_fn(block_cycles, round_idx)
            t_no_r = run_untracked_block_fn(block_cycles)

        t_no_rounds.append(t_no_r)
        t_with_rounds.append(t_with_r)
        if t_no_r > 0:
            pct_rounds.append(((t_with_r - t_no_r) / t_no_r) * 100.0)

    time_no = sum(t_no_rounds)
    time_with = sum(t_with_rounds)
    overhead_ms = time_with - time_no
    overhead_pct = (overhead_ms / time_no) * 100.0 if time_no > 0 else 0.0
    std_pct = statistics.stdev(pct_rounds) if len(pct_rounds) >= 2 else 0.0
    sign = "+" if overhead_pct >= 0 else ""

    benchmark_results.append(
        {
            "Architecture": name,
            "Without Tracker (ms)": f"{time_no:.2f}",
            "With Tracker (ms)": f"{time_with:.2f}",
            "Overhead (ms)": f"{overhead_ms:.2f}",
            "Overhead (%)": f"{sign}{overhead_pct:.2f}%",
            "Std (%)": f"±{std_pct:.2f}%",
        }
    )
    print(f"Result: {time_no:.2f}ms vs {time_with:.2f}ms -> Overhead: {sign}{overhead_pct:.2f}% (±{std_pct:.2f}%)")


# ==============================================================================
# 1. CNN (ResNet-18) TRAINING OVERHEAD
# ==============================================================================
print_header("CNN (ResNet-18) Training")
cnn_bs = 64 if is_cuda else 16
model_cnn = models.resnet18(weights=None).to(device).train()
opt_cnn = torch.optim.AdamW(model_cnn.parameters(), lr=1e-3)
criterion_cnn = nn.CrossEntropyLoss()
img_cnn = torch.randn(cnn_bs, 3, 224, 224).to(device)
lbl_cnn = torch.randint(0, 1000, (cnn_bs,)).to(device)

# Warmup
opt_cnn.zero_grad()
criterion_cnn(model_cnn(img_cnn), lbl_cnn).backward()
opt_cnn.step()
opt_cnn.zero_grad()


def _cnn_untracked(n: int) -> float:
    t0 = start_timer()
    for _ in range(n):
        opt_cnn.zero_grad()
        criterion_cnn(model_cnn(img_cnn), lbl_cnn).backward()
        opt_cnn.step()
    return get_time_in_millis() - t0


def _cnn_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"cnn_over_{r_idx}")
    tracker.run(model=model_cnn, optimizer=opt_cnn, criterion=criterion_cnn)
    t0 = start_timer()
    for _ in range(n):
        opt_cnn.zero_grad()
        criterion_cnn(model_cnn(img_cnn), lbl_cnn).backward()
        opt_cnn.step()
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in CNN benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"CNN (ResNet-18, bs={cnn_bs})",
    _cnn_untracked,
    _cnn_tracked,
    total_cycles=48 if is_cuda else 16,
    rounds=4,
)
del model_cnn, opt_cnn
clear_vram()

# ==============================================================================
# 2. AUTOREGRESSIVE DECODER (GPT-2) INFERENCE
# ==============================================================================
print_header("Autoregressive Decoder (GPT-2) Generation")
dec_bs = 16 if is_cuda else 2
model_name_dec = "gpt2"
tokenizer_dec = AutoTokenizer.from_pretrained(model_name_dec)
tokenizer_dec.pad_token = tokenizer_dec.eos_token
tokenizer_dec.padding_side = "left"
model_dec = AutoModelForCausalLM.from_pretrained(model_name_dec).to(device).eval()
inputs_dec = tokenizer_dec(["The future of green AI is"] * dec_bs, return_tensors="pt", padding=True).to(device)

# Warmup
with torch.no_grad():
    model_dec.generate(**inputs_dec, max_new_tokens=5, pad_token_id=tokenizer_dec.eos_token_id)


def _dec_untracked(n: int) -> float:
    t0 = start_timer()
    with torch.no_grad():
        for _ in range(n):
            model_dec.generate(**inputs_dec, max_new_tokens=50, pad_token_id=tokenizer_dec.eos_token_id)
    return get_time_in_millis() - t0


def _dec_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"dec_over_{r_idx}")
    tracker.run(model=model_dec)
    t0 = start_timer()
    with torch.no_grad():
        for _ in range(n):
            model_dec.generate(**inputs_dec, max_new_tokens=50, pad_token_id=tokenizer_dec.eos_token_id)
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in GPT-2 benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"GPT-2 Gen (bs={dec_bs}, 50 tok)",
    _dec_untracked,
    _dec_tracked,
    total_cycles=12 if is_cuda else 4,
    rounds=4,
)
del model_dec
clear_vram()

# ==============================================================================
# 3. ENCODER (BERT) TRAINING
# ==============================================================================
print_header("Encoder (BERT) Training")
enc_bs = 32 if is_cuda else 8
enc_len = 128 if is_cuda else 64
model_name_enc = "bert-base-uncased"
tokenizer_enc = AutoTokenizer.from_pretrained(model_name_enc)
model_enc = AutoModelForSequenceClassification.from_pretrained(model_name_enc, num_labels=2).to(device).train()
opt_enc = torch.optim.AdamW(model_enc.parameters(), lr=2e-5)
inputs_enc = tokenizer_enc(
    ["Green AI is FLOPpy! " * 16] * enc_bs,
    return_tensors="pt",
    padding="max_length",
    max_length=enc_len,
    truncation=True,
).to(device)
inputs_enc["labels"] = torch.randint(0, 2, (enc_bs,)).to(device)

# Warmup
opt_enc.zero_grad()
model_enc(**inputs_enc).loss.backward()
opt_enc.step()
opt_enc.zero_grad()


def _enc_untracked(n: int) -> float:
    t0 = start_timer()
    for _ in range(n):
        opt_enc.zero_grad()
        model_enc(**inputs_enc).loss.backward()
        opt_enc.step()
    return get_time_in_millis() - t0


def _enc_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"enc_over_{r_idx}")
    tracker.run(model=model_enc, optimizer=opt_enc)
    t0 = start_timer()
    for _ in range(n):
        opt_enc.zero_grad()
        model_enc(**inputs_enc).loss.backward()
        opt_enc.step()
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in BERT benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"BERT Training (bs={enc_bs}, len={enc_len})",
    _enc_untracked,
    _enc_tracked,
    total_cycles=60 if is_cuda else 12,
    rounds=4,
)
del model_enc, opt_enc
clear_vram()

# ==============================================================================
# 4. GNN (GCN) TRAINING
# ==============================================================================
print_header("GNN (GCN) Training")
try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv

    class GCN(torch.nn.Module):
        def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, out_channels)

        def forward(self, data):
            x = F.relu(self.conv1(data.x, data.edge_index))
            return F.log_softmax(self.conv2(x, data.edge_index), dim=1)

    if is_cuda:
        gnn_nodes, gnn_edges, gnn_in, gnn_hid, gnn_out = 20000, 160000, 256, 256, 40
        gnn_cycles = 200
        gnn_label = "GNN (GCN, 20k nodes)"
    else:
        gnn_nodes, gnn_edges, gnn_in, gnn_hid, gnn_out = 2708, 10556, 1433, 64, 7
        gnn_cycles = 100
        gnn_label = "GNN (GCN, Cora)"

    model_gnn = GCN(gnn_in, gnn_hid, gnn_out).to(device).train()
    opt_gnn = torch.optim.Adam(model_gnn.parameters(), lr=0.01)
    criterion_gnn = nn.NLLLoss()
    data_gnn = Data(
        x=torch.randn((gnn_nodes, gnn_in), dtype=torch.float),
        edge_index=torch.randint(0, gnn_nodes, (2, gnn_edges), dtype=torch.long),
        y=torch.randint(0, gnn_out, (gnn_nodes,), dtype=torch.long),
    ).to(device)

    # Warmup
    opt_gnn.zero_grad()
    criterion_gnn(model_gnn(data_gnn), data_gnn.y).backward()
    opt_gnn.step()
    opt_gnn.zero_grad()

    def _gnn_untracked(n: int) -> float:
        t0 = start_timer()
        for _ in range(n):
            opt_gnn.zero_grad()
            criterion_gnn(model_gnn(data_gnn), data_gnn.y).backward()
            opt_gnn.step()
        return get_time_in_millis() - t0

    def _gnn_tracked(n: int, r_idx: int) -> float:
        tracker = FLOPpyTracker(run_name=f"gnn_over_{r_idx}")
        tracker.run(model=model_gnn, optimizer=opt_gnn, criterion=criterion_gnn)
        t0 = start_timer()
        for _ in range(n):
            opt_gnn.zero_grad()
            criterion_gnn(model_gnn(data_gnn), data_gnn.y).backward()
            opt_gnn.step()
        dt = get_time_in_millis() - t0
        assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in GNN benchmark!"
        tracker.stop()
        return dt

    run_interleaved_benchmark(gnn_label, _gnn_untracked, _gnn_tracked, total_cycles=gnn_cycles, rounds=4)
    del model_gnn, opt_gnn
except ImportError:
    print("torch_geometric is not installed. Skipping GNN test.")
clear_vram()

# ==============================================================================
# 5. MIXTURE OF EXPERTS (MoE) + LoRA TRAINING
# ==============================================================================
print_header("MoE (Qwen Safetensors) + LoRA Training")
model_name_moe = "Qwen/Qwen1.5-MoE-A2.7B"
try:
    has_large_cuda = (
        device == "cuda"
        and torch.cuda.get_device_properties(0).total_memory >= 36 * (1024**3)
    )
    if has_large_cuda:
        moe_bs, moe_len, moe_cycles = 4, 128, 40
        tok_moe = AutoTokenizer.from_pretrained(model_name_moe)
        if tok_moe.pad_token is None:
            tok_moe.pad_token = tok_moe.eos_token
        base_moe = AutoModelForCausalLM.from_pretrained(model_name_moe, torch_dtype="auto", use_safetensors=True).to(device)
        inputs_moe = tok_moe(
            ["Sustainable AI and energy-efficient deep learning models require accurate FLOP tracking. " * 8] * moe_bs,
            return_tensors="pt",
            padding="max_length",
            max_length=moe_len,
            truncation=True,
        ).to(device)
        inputs_moe["labels"] = inputs_moe["input_ids"].clone()
    else:
        from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

        moe_bs, moe_len, moe_cycles = 2, 64, 12
        moe_cfg = Qwen2MoeConfig(
            vocab_size=32000,
            hidden_size=512,
            intermediate_size=1024,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
            num_experts=16,
            num_experts_per_tok=4,
        )
        base_moe = Qwen2MoeForCausalLM(moe_cfg).to(device)
        input_ids_moe = torch.randint(0, moe_cfg.vocab_size, (moe_bs, moe_len), device=device)
        inputs_moe = {"input_ids": input_ids_moe, "labels": input_ids_moe.clone()}

    lora_cfg_moe = LoraConfig(r=16, target_modules=["q_proj", "v_proj"])
    model_moe = get_peft_model(base_moe, lora_cfg_moe).train()
    opt_moe = torch.optim.AdamW(model_moe.parameters(), lr=1e-4)

    # Warmup
    opt_moe.zero_grad()
    model_moe(**inputs_moe).loss.backward()
    opt_moe.step()
    opt_moe.zero_grad()

    def _moe_untracked(n: int) -> float:
        t0 = start_timer()
        for _ in range(n):
            opt_moe.zero_grad()
            model_moe(**inputs_moe).loss.backward()
            opt_moe.step()
        return get_time_in_millis() - t0

    def _moe_tracked(n: int, r_idx: int) -> float:
        tracker = FLOPpyTracker(run_name=f"moe_over_{r_idx}")
        tracker.run(model=model_moe, optimizer=opt_moe)
        t0 = start_timer()
        for _ in range(n):
            opt_moe.zero_grad()
            model_moe(**inputs_moe).loss.backward()
            opt_moe.step()
        dt = get_time_in_millis() - t0
        assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in MoE benchmark!"
        tracker.stop()
        return dt

    run_interleaved_benchmark(
        f"MoE + LoRA (bs={moe_bs}, len={moe_len})",
        _moe_untracked,
        _moe_tracked,
        total_cycles=moe_cycles,
        rounds=4,
    )
    del model_moe, base_moe, opt_moe
except Exception as e:
    print(f"Skipping MoE due to memory/loading limits: {e}")
clear_vram()

# ==============================================================================
# 6. MULTIMODAL (BLIP) INFERENCE
# ==============================================================================
print_header("Multimodal (BLIP) Inference")
blip_bs = 16 if is_cuda else 2
model_name_blip = "Salesforce/blip-image-captioning-base"
proc_blip = AutoProcessor.from_pretrained(model_name_blip, use_safetensors=True)
model_blip = BlipForConditionalGeneration.from_pretrained(model_name_blip, use_safetensors=True).to(device).eval()
inputs_blip = {
    "pixel_values": torch.randn(blip_bs, 3, 384, 384).to(device),
    "input_ids": proc_blip.tokenizer(["A picture of"] * blip_bs, return_tensors="pt", padding=True).input_ids.to(device),
}

# Warmup
with torch.no_grad():
    model_blip.generate(**inputs_blip, max_new_tokens=5)


def _blip_untracked(n: int) -> float:
    t0 = start_timer()
    with torch.no_grad():
        for _ in range(n):
            model_blip.generate(**inputs_blip, max_new_tokens=20)
    return get_time_in_millis() - t0


def _blip_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"mult_over_{r_idx}")
    tracker.run(model=model_blip)
    t0 = start_timer()
    with torch.no_grad():
        for _ in range(n):
            model_blip.generate(**inputs_blip, max_new_tokens=20)
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in BLIP benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"BLIP Inference (bs={blip_bs}, 20 tok)",
    _blip_untracked,
    _blip_tracked,
    total_cycles=12 if is_cuda else 4,
    rounds=4,
)
del model_blip
clear_vram()

# ==============================================================================
# 7. RNN (LSTM) SEQUENCE TRAINING
# ==============================================================================
print_header("RNN (LSTM) Sequence Training")


class SimpleRNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


if is_cuda:
    rnn_bs, rnn_len, rnn_in, rnn_hid, rnn_layers, rnn_cycles = 128, 128, 128, 512, 2, 200
else:
    rnn_bs, rnn_len, rnn_in, rnn_hid, rnn_layers, rnn_cycles = 32, 64, 64, 128, 1, 100

model_rnn = SimpleRNN(rnn_in, rnn_hid, rnn_layers).to(device).train()
opt_rnn = torch.optim.Adam(model_rnn.parameters(), lr=1e-3)
criterion_rnn = nn.CrossEntropyLoss()
in_rnn = torch.randn(rnn_bs, rnn_len, rnn_in).to(device)
lbl_rnn = torch.randint(0, 2, (rnn_bs,)).to(device)

# Warmup
opt_rnn.zero_grad()
criterion_rnn(model_rnn(in_rnn), lbl_rnn).backward()
opt_rnn.step()
opt_rnn.zero_grad()


def _rnn_untracked(n: int) -> float:
    t0 = start_timer()
    for _ in range(n):
        opt_rnn.zero_grad()
        criterion_rnn(model_rnn(in_rnn), lbl_rnn).backward()
        opt_rnn.step()
    return get_time_in_millis() - t0


def _rnn_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"rnn_over_{r_idx}")
    tracker.run(model=model_rnn, optimizer=opt_rnn, criterion=criterion_rnn)
    t0 = start_timer()
    for _ in range(n):
        opt_rnn.zero_grad()
        criterion_rnn(model_rnn(in_rnn), lbl_rnn).backward()
        opt_rnn.step()
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in RNN benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"RNN (LSTM, bs={rnn_bs}, len={rnn_len})",
    _rnn_untracked,
    _rnn_tracked,
    total_cycles=rnn_cycles,
    rounds=4,
)
del model_rnn, opt_rnn
clear_vram()

# ==============================================================================
# 8. SCIKIT-LEARN (Random Forest) INFERENCE & TRAINING
# ==============================================================================
print_header("Scikit-Learn (Random Forest) Overhead")
X_sk, y_sk = make_classification(n_samples=5000, n_features=100, n_classes=2, random_state=42)


def _sk_untracked(n: int) -> float:
    model_sk = RandomForestClassifier(n_estimators=50, random_state=42)
    t0 = start_timer()
    for _ in range(n):
        model_sk.fit(X_sk, y_sk)
    for _ in range(n * 10):
        model_sk.predict(X_sk)
    return get_time_in_millis() - t0


def _sk_tracked(n: int, r_idx: int) -> float:
    model_sk = RandomForestClassifier(n_estimators=50, random_state=42)
    tracker = FLOPpyTracker(run_name=f"sk_over_{r_idx}")
    tracker.run(model=model_sk)
    t0 = start_timer()
    for _ in range(n):
        model_sk.fit(X_sk, y_sk)
    for _ in range(n * 10):
        model_sk.predict(X_sk)
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in Scikit-Learn benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark("Scikit-Learn (Random Forest)", _sk_untracked, _sk_tracked, total_cycles=4, rounds=4)

# ==============================================================================
# 9. ViT + LoRA TRAINING OVERHEAD
# ==============================================================================
print_header("ViT + LoRA Training")
vit_bs = 32 if is_cuda else 4
model_name_vit = "google/vit-base-patch16-224"
base_vit = ViTForImageClassification.from_pretrained(model_name_vit).to(device)

target_modules = set()
for name, module in base_vit.named_modules():
    if isinstance(module, torch.nn.Linear) and "classifier" not in name:
        target_modules.add(name.split(".")[-1])

lora_cfg_vit = LoraConfig(r=16, target_modules=list(target_modules))
model_vit = get_peft_model(base_vit, lora_cfg_vit).train()
opt_vit = torch.optim.AdamW(model_vit.parameters(), lr=1e-4)
inputs_vit = {"pixel_values": torch.randn(vit_bs, 3, 224, 224).to(device), "labels": torch.randint(0, 1000, (vit_bs,)).to(device)}

# Warmup
opt_vit.zero_grad()
model_vit(**inputs_vit).loss.backward()
opt_vit.step()
opt_vit.zero_grad()


def _vit_untracked(n: int) -> float:
    t0 = start_timer()
    for _ in range(n):
        opt_vit.zero_grad()
        model_vit(**inputs_vit).loss.backward()
        opt_vit.step()
    return get_time_in_millis() - t0


def _vit_tracked(n: int, r_idx: int) -> float:
    tracker = FLOPpyTracker(run_name=f"vit_over_{r_idx}")
    tracker.run(model=model_vit, optimizer=opt_vit)
    t0 = start_timer()
    for _ in range(n):
        opt_vit.zero_grad()
        model_vit(**inputs_vit).loss.backward()
        opt_vit.step()
    dt = get_time_in_millis() - t0
    assert tracker.report().overall_flop > 0, "Tracker recorded 0 FLOPs in ViT benchmark!"
    tracker.stop()
    return dt


run_interleaved_benchmark(
    f"ViT + LoRA (bs={vit_bs})",
    _vit_untracked,
    _vit_tracked,
    total_cycles=48 if is_cuda else 8,
    rounds=4,
)
del model_vit, base_vit, opt_vit
clear_vram()

# ==============================================================================
# SUMMARY MARKDOWN TABLE OUTPUT
# ==============================================================================
print("\n" + "=" * 134)
print(" 📊 OVERHEAD BENCHMARK RESULTS (MARKDOWN FORMAT)")
print("=" * 134)

w1 = 42  # Architecture
w2 = 20  # Without Tracker (ms)
w3 = 17  # With Tracker (ms)
w4 = 13  # Overhead (ms)
w5 = 12  # Overhead (%)
w6 = 10  # Std (%)

print(
    f"| {'Architecture':<{w1}} | {'Without Tracker (ms)':>{w2}} | {'With Tracker (ms)':>{w3}} | "
    f"{'Overhead (ms)':>{w4}} | {'Overhead (%)':>{w5}} | {'Std (%)':>{w6}} |"
)
print(
    f"|{'-' * (w1 + 2)}|{'-' * (w2 + 2)}|{'-' * (w3 + 2)}|"
    f"{'-' * (w4 + 2)}|{'-' * (w5 + 2)}|{'-' * (w6 + 2)}|"
)

for res in benchmark_results:
    print(
        f"| {res['Architecture']:<{w1}} | {res['Without Tracker (ms)']:>{w2}} | {res['With Tracker (ms)']:>{w3}} | "
        f"{res['Overhead (ms)']:>{w4}} | {res['Overhead (%)']:>{w5}} | {res['Std (%)']:>{w6}} |"
    )

print("=" * 134)
