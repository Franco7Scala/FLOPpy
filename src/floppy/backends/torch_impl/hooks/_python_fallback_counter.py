from __future__ import annotations

import math
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_VIEW_OPS = frozenset({
    "view", "view_as", "_unsafe_view", "reshape", "_reshape_alias", "as_strided",
    "as_strided_", "squeeze", "squeeze_", "unsqueeze", "unsqueeze_", "transpose",
    "t", "t_", "permute", "expand", "expand_as", "flatten", "unflatten",
    "split", "split_with_sizes", "chunk", "unbind", "slice", "narrow", "select",
    "diagonal", "flip", "contiguous", "alias", "detach", "detach_", "lift_fresh",
    "resolve_conj", "resolve_neg", "empty", "empty_like", "empty_strided",
})

_UNARY_ELEMENTWISE_OPS = frozenset({
    "exp", "exp_", "log", "log_", "neg", "neg_", "abs", "abs_",
    "relu", "relu_", "sigmoid", "sigmoid_", "tanh", "tanh_",
    "sqrt", "sqrt_", "rsqrt", "rsqrt_", "gelu", "gelu_", "silu", "silu_",
    "mish", "mish_", "leaky_relu", "leaky_relu_", "elu", "elu_",
    "celu", "celu_", "selu", "selu_", "hardswish", "hardswish_",
    "hardsigmoid", "hardsigmoid_", "hardtanh", "hardtanh_", "softplus",
    "softshrink", "log_sigmoid_forward", "_prelu_kernel", "threshold",
    "threshold_", "clamp", "clamp_", "clamp_min", "clamp_min_",
    "clamp_max", "clamp_max_", "sin", "sin_", "cos", "cos_", "tan", "tan_",
    "asin", "asin_", "acos", "acos_", "atan", "atan_", "sinh", "sinh_",
    "cosh", "cosh_", "erf", "erf_", "erfc", "erfc_", "expm1", "expm1_",
    "log1p", "log1p_", "log2", "log2_", "log10", "log10_",
    "reciprocal", "reciprocal_", "square", "square_", "floor", "floor_",
    "ceil", "ceil_", "round", "round_", "trunc", "trunc_", "frac", "frac_",
    "sign", "sign_", "sgn", "sgn_", "logit", "logit_",
})

_BINARY_ELEMENTWISE_OPS = frozenset({
    "add", "add_", "sub", "sub_", "mul", "div", "pow", "pow_",
    "atan2", "atan2_", "xlogy", "xlogy_", "hypot", "hypot_",
    "maximum", "minimum", "fmax", "fmin",
})

_COMPLEX_ELEMENTWISE_OPS = frozenset({
    "addcmul", "addcmul_", "addcdiv", "addcdiv_",
})

_FOREACH_UNARY_OPS = frozenset({
    "_foreach_add", "_foreach_add_", "_foreach_sub", "_foreach_sub_",
    "_foreach_mul", "_foreach_mul_", "_foreach_div", "_foreach_div_",
    "_foreach_sqrt", "_foreach_sqrt_", "_foreach_exp", "_foreach_exp_",
    "_foreach_neg", "_foreach_neg_", "_foreach_maximum", "_foreach_maximum_",
    "_foreach_minimum", "_foreach_minimum_", "_foreach_pow", "_foreach_pow_",
    "_foreach_abs", "_foreach_abs_", "_foreach_reciprocal", "_foreach_reciprocal_",
    "_foreach_clamp_min", "_foreach_clamp_min_", "_foreach_clamp_max", "_foreach_clamp_max_",
})

_FOREACH_COMPLEX_OPS = frozenset({
    "_foreach_addcmul", "_foreach_addcmul_", "_foreach_addcdiv", "_foreach_addcdiv_",
})

_NORM_OPS = frozenset({
    "layer_norm", "native_layer_norm", "rms_norm", "_fused_rms_norm",
    "native_group_norm", "native_batch_norm", "_native_batch_norm_legit",
    "_native_batch_norm_legit_no_training", "cudnn_batch_norm",
    "miopen_batch_norm", "mkldnn_batch_norm",
})

_REDUCTION_SUM_OPS = frozenset({"sum", "prod", "amax", "amin"})

_POOL_OPS = frozenset({
    "max_pool1d", "max_pool2d_with_indices", "max_pool3d_with_indices",
    "avg_pool2d", "avg_pool3d", "adaptive_avg_pool1d", "adaptive_avg_pool2d",
    "adaptive_avg_pool3d", "adaptive_max_pool2d", "adaptive_max_pool3d",
})

_UPSAMPLE_AND_GRID_OPS = frozenset({
    "upsample_nearest1d", "_upsample_nearest_exact1d", "upsample_linear1d",
    "upsample_nearest2d", "_upsample_nearest_exact2d", "upsample_bilinear2d",
    "_upsample_bilinear2d_aa", "upsample_bicubic2d", "upsample_nearest3d",
    "_upsample_nearest_exact3d", "upsample_trilinear3d",
    "grid_sampler_2d", "grid_sampler_3d",
})

_SUPPORTED_OPERATORS = sorted(
    {
        f"aten::{op}"
        for op in (
            _UNARY_ELEMENTWISE_OPS
            | _BINARY_ELEMENTWISE_OPS
            | _COMPLEX_ELEMENTWISE_OPS
            | _FOREACH_UNARY_OPS
            | _FOREACH_COMPLEX_OPS
            | _NORM_OPS
            | _REDUCTION_SUM_OPS
            | _POOL_OPS
            | _UPSAMPLE_AND_GRID_OPS
            | {
                "mul_", "div_", "lerp", "lerp_", "glu",
                "_foreach_lerp", "_foreach_lerp_", "_foreach_norm",
                "_fused_adam", "_fused_adam_", "_fused_adamw", "_fused_adamw_",
                "_fused_sgd", "_fused_sgd_", "_fused_adagrad", "_fused_adagrad_",
                "_softmax", "_log_softmax",
                "mse_loss", "nll_loss_forward", "nll_loss2d_forward",
                "binary_cross_entropy", "smooth_l1_loss", "huber_loss",
                "embedding",
                "_scaled_dot_product_flash_attention",
                "_scaled_dot_product_efficient_attention",
                "_scaled_dot_product_flash_attention_for_cpu",
                "_scaled_dot_product_cudnn_attention",
                "scatter", "scatter_", "scatter_add", "scatter_add_",
                "scatter_reduce", "scatter_reduce_", "index_add", "index_add_",
                "index_select", "gather", "bincount",
                "topk", "sort", "argsort",
                "rnn_tanh", "rnn_relu", "gru", "lstm",
                "dot", "mv", "addmv", "addmv_", "addr", "addr_",
                "mm", "bmm", "baddbmm", "addmm", "_grouped_mm",
                "_cdist_forward", "_pdist_forward", "_convolution",
                "cat", "clone", "copy_", "masked_fill", "masked_fill_",
                "where", "native_dropout",
                "mean", "aminmax", "var", "std", "var_mean", "std_mean",
                "linalg_vector_norm", "cumsum", "cumprod", "max", "min",
            }
        )
    }
)


def _get_numel(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel())
    if isinstance(obj, (list, tuple)):
        return sum(_get_numel(item) for item in obj)
    return 0


def _get_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (list, tuple)):
        return sum(_get_bytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_get_bytes(item) for item in obj.values())
    return 0


def _get_first_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (list, tuple)):
        for item in obj:
            tensor = _get_first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(obj, dict):
        for item in obj.values():
            tensor = _get_first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _get_effective_bit_width(obj: Any) -> int:
    tensor = _get_first_tensor(obj)
    if tensor is None or not hasattr(tensor, "dtype"):
        return 32

    dtype = tensor.dtype
    if dtype in (torch.float64, torch.int64, torch.complex128):
        return 64
    if dtype in (torch.float32, torch.int32, torch.complex64):
        return 32
    if dtype in (torch.float16, torch.bfloat16, torch.int16):
        return 16
    if dtype in (torch.int8, torch.uint8, torch.qint8):
        return 8
    if str(dtype) in ("torch.quint4x2", "torch.int4"):
        return 4
    return 32


def _extract_base_op(func: Any) -> str:
    op_name = getattr(getattr(func, "overloadpacket", None), "__name__", None)
    if isinstance(op_name, str) and op_name:
        return op_name
    func_str = str(func).lower()
    if func_str.startswith("aten."):
        func_str = func_str[5:]
    return func_str.split(".", 1)[0]


def _estimate_recurrent_flops(base_op: str, args: tuple[Any, ...]) -> int:
    if len(args) < 9 or not isinstance(args[0], torch.Tensor):
        return 0
    x = args[0]
    params = args[2]
    has_biases = bool(args[3])
    num_layers = int(args[4])
    bidirectional = bool(args[7])
    batch_first = bool(args[8])
    if x.dim() != 3 or not isinstance(params, (list, tuple)) or num_layers <= 0:
        return 0

    batch = int(x.shape[0 if batch_first else 1])
    seq_len = int(x.shape[1 if batch_first else 0])
    batch_timesteps = batch * seq_len
    directions = 2 if bidirectional else 1
    blocks = num_layers * directions
    tensors_per_block = 4 if has_biases else 2
    if len(params) != blocks * tensors_per_block:
        return x.numel() * 8

    factor = 10 if base_op == "lstm" else (7 if base_op == "gru" else 2)
    total_flops = 0
    for block in range(blocks):
        offset = block * tensors_per_block
        w_ih = params[offset]
        w_hh = params[offset + 1]
        if not isinstance(w_ih, torch.Tensor) or not isinstance(w_hh, torch.Tensor):
            return 0
        block_flops = 2 * batch_timesteps * (w_ih.numel() + w_hh.numel())
        if has_biases:
            b_ih = params[offset + 2]
            b_hh = params[offset + 3]
            if isinstance(b_ih, torch.Tensor) and isinstance(b_hh, torch.Tensor):
                block_flops += batch_timesteps * (b_ih.numel() + b_hh.numel())
        hidden_size = int(w_hh.shape[1]) if w_hh.dim() >= 2 else 0
        block_flops += batch_timesteps * hidden_size * factor
        total_flops += block_flops
    return int(total_flops)


def _estimate_op_flops(base_op: str, args: tuple[Any, ...], out: Any) -> int:
    out_elements = _get_numel(out)
    in_elements = _get_numel(args[0]) if args else 0
    elements = out_elements if out_elements > 0 else in_elements

    if base_op in _UNARY_ELEMENTWISE_OPS or base_op in _BINARY_ELEMENTWISE_OPS or base_op in _FOREACH_UNARY_OPS:
        return elements

    if base_op in ("mul_", "div_"):
        first = args[0] if args else None
        if isinstance(first, torch.Tensor) and first.dim() == 0:
            return 0
        return elements

    if base_op in ("lerp", "lerp_", "_foreach_lerp", "_foreach_lerp_", "_foreach_norm"):
        return elements * 2

    if base_op == "glu":
        return in_elements

    if base_op in _COMPLEX_ELEMENTWISE_OPS or base_op in _FOREACH_COMPLEX_OPS:
        return elements * 3

    if base_op in ("_fused_adam", "_fused_adam_"):
        return in_elements * 10
    if base_op in ("_fused_adamw", "_fused_adamw_"):
        return in_elements * 11
    if base_op in ("_fused_sgd", "_fused_sgd_"):
        return in_elements * 3
    if base_op in ("_fused_adagrad", "_fused_adagrad_"):
        return in_elements * 8

    if base_op == "dot" and len(args) >= 2 and isinstance(args[0], torch.Tensor):
        return 2 * int(args[0].numel())

    if base_op == "mv" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and args[0].dim() == 2:
        return 2 * int(args[0].shape[0]) * int(args[0].shape[1])

    if base_op in ("addmv", "addmv_") and len(args) >= 3 and isinstance(args[1], torch.Tensor) and args[1].dim() == 2:
        rows, cols = int(args[1].shape[0]), int(args[1].shape[1])
        bias_flops = rows if isinstance(args[0], torch.Tensor) and args[0].numel() > 0 else 0
        return 2 * rows * cols + bias_flops

    if base_op in ("addr", "addr_") and len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
        out_elems = int(args[1].numel()) * int(args[2].numel())
        bias_flops = out_elems if isinstance(args[0], torch.Tensor) and args[0].numel() > 0 else 0
        return out_elems + bias_flops

    if base_op in ("mm", "addmm") and len(args) >= (3 if base_op == "addmm" else 2):
        mat1 = args[1] if base_op == "addmm" else args[0]
        mat2 = args[2] if base_op == "addmm" else args[1]
        if isinstance(mat1, torch.Tensor) and isinstance(mat2, torch.Tensor) and mat1.dim() == 2 and mat2.dim() == 2:
            m, k = int(mat1.shape[0]), int(mat1.shape[1])
            n = int(mat2.shape[1])
            bias_flops = (m * n) if (base_op == "addmm" and isinstance(args[0], torch.Tensor) and args[0].numel() > 0) else 0
            return 2 * m * n * k + bias_flops

    if base_op in ("bmm", "baddbmm") and len(args) >= (3 if base_op == "baddbmm" else 2):
        mat1 = args[1] if base_op == "baddbmm" else args[0]
        mat2 = args[2] if base_op == "baddbmm" else args[1]
        if isinstance(mat1, torch.Tensor) and isinstance(mat2, torch.Tensor) and mat1.dim() == 3 and mat2.dim() == 3:
            b, m, k = int(mat1.shape[0]), int(mat1.shape[1]), int(mat1.shape[2])
            n = int(mat2.shape[2])
            return 2 * b * m * n * k

    if base_op == "_grouped_mm" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
        a, b = args[0], args[1]
        if a.dim() == 2 and b.dim() == 3:
            return 2 * int(a.shape[0]) * int(a.shape[1]) * int(b.shape[2])
        if a.dim() == 3 and b.dim() == 2:
            return 2 * int(a.shape[1]) * int(a.shape[2]) * int(b.shape[1])
        if a.dim() == 2 and b.dim() == 2:
            return 2 * int(a.shape[0]) * int(a.shape[1]) * int(b.shape[1])
        if a.dim() == 3 and b.dim() == 3:
            return 2 * int(a.shape[0]) * int(a.shape[1]) * int(a.shape[2]) * int(b.shape[2])

    if base_op == "_cdist_forward" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and args[0].dim() >= 2:
        return 3 * out_elements * int(args[0].shape[-1])

    if base_op == "_pdist_forward" and args and isinstance(args[0], torch.Tensor) and args[0].dim() == 2:
        return 3 * out_elements * int(args[0].shape[1])

    if base_op == "embedding" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
        return int(args[1].numel()) * int(args[0].shape[-1])

    if base_op in _NORM_OPS and args and isinstance(args[0], torch.Tensor):
        return 4 * int(args[0].numel())

    if base_op in ("_softmax", "softmax", "_log_softmax", "log_softmax"):
        return 3 * in_elements

    if base_op in ("nll_loss_forward", "nll_loss2d_forward", "nll_loss", "cross_entropy_loss"):
        return in_elements

    if base_op == "mse_loss" and len(args) >= 3:
        reduction = int(args[2])
        return in_elements * 2 if reduction == 0 else (in_elements * 3 + (1 if reduction == 1 else 0))

    if base_op in ("smooth_l1_loss", "huber_loss") and len(args) >= 3:
        reduction = int(args[2])
        return in_elements * 3 if reduction == 0 else (in_elements * 4 + (1 if reduction == 1 else 0))

    if base_op == "binary_cross_entropy" and len(args) >= 4:
        reduction = int(args[3])
        return in_elements * 6 if reduction == 0 else (in_elements * 7 + (1 if reduction == 1 else 0))

    if base_op == "_convolution" and len(args) >= 9 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
        x, w = args[0], args[1]
        transposed = bool(args[6])
        groups = max(1, int(args[8]))
        bias = args[2]
        has_bias = isinstance(bias, torch.Tensor) and bias.numel() > 0
        if not transposed:
            flops = int(out_elements * 2 * (w.numel() / max(1, int(w.shape[0]))))
        else:
            flops = int(x.numel() * 2 * (w.numel() / max(1, int(w.shape[0]))))
        if groups > 1 and not transposed:
            # w.numel() / w.shape[0] already accounts for in_channels_per_group * kernel
            pass
        return flops + (out_elements if has_bias else 0)

    if "_scaled_dot_product" in base_op and len(args) >= 3:
        q, k, v = args[0], args[1], args[2]
        if isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and q.dim() == 4:
            b, h, lq, dq = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
            lk, dv = int(k.shape[2]), int(v.shape[3])
            scores = b * h * lq * lk
            return scores * (2 * dq + 3 + 2 * dv)

    if base_op in ("scatter", "scatter_", "scatter_add", "scatter_add_", "scatter_reduce", "scatter_reduce_", "index_add", "index_add_"):
        return in_elements

    if base_op in ("index_select", "gather"):
        if base_op == "gather" and len(args) >= 3 and isinstance(args[2], torch.Tensor):
            return int(args[2].numel())
        return out_elements

    if base_op == "bincount":
        return in_elements

    if base_op in _POOL_OPS:
        first_out = out[0] if isinstance(out, (tuple, list)) else out
        return _get_numel(first_out)

    if base_op in _UPSAMPLE_AND_GRID_OPS:
        return out_elements * 4

    if base_op in ("topk", "sort", "argsort"):
        if base_op == "topk" and args and isinstance(args[0], torch.Tensor):
            in_els = int(args[0].numel())
            return int(in_els * math.log2(max(2, in_els))) if in_els > 0 else 0
        if in_elements > 0:
            return int(in_elements * math.log2(max(2, in_elements)))
        return 0

    if base_op in ("lstm", "gru", "rnn_tanh", "rnn_relu"):
        return _estimate_recurrent_flops(base_op, args)

    if base_op in _REDUCTION_SUM_OPS:
        return max(0, in_elements - out_elements)

    if base_op in ("mean", "cumsum", "cumprod"):
        return in_elements

    if base_op == "aminmax":
        first_out = out[0] if isinstance(out, (tuple, list)) else out
        return max(0, in_elements - _get_numel(first_out)) * 2

    if base_op in ("var", "std", "var_mean", "std_mean"):
        return in_elements * 3

    if base_op == "linalg_vector_norm":
        return in_elements * 2

    if base_op in ("max", "min"):
        if len(args) >= 2 and isinstance(args[1], torch.Tensor):
            return elements
        first_out = out[0] if isinstance(out, (tuple, list)) else out
        return max(0, in_elements - _get_numel(first_out))

    return 0


class _DispatchCounterMode(TorchDispatchMode):
    def __init__(self, owner: PythonFallbackCounter) -> None:
        super().__init__()
        self._owner = owner

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        owner = self._owner
        if not owner.active or owner.paused:
            return out

        base_op = _extract_base_op(func)
        canon_op = f"aten::{base_op}"

        try:
            flops = _estimate_op_flops(base_op, args, out)
            if base_op not in _VIEW_OPS:
                bytes_read = sum(_get_bytes(a) for a in args) + sum(_get_bytes(v) for v in kwargs.values())
                bytes_written = _get_bytes(out)
                mem_bytes = bytes_read + bytes_written
            else:
                mem_bytes = 0

            bops = 0
            if flops > 0:
                ref = args if args else out
                bops = flops * _get_effective_bit_width(ref)

            owner._record_op(canon_op, flops, bops, mem_bytes)
        except Exception as exc:
            if owner.collect_diagnostics:
                owner._operator_errors[canon_op] = str(exc)

        return out


class PythonFallbackCounter:
    """
    Pure-Python TorchDispatchMode fallback matching the NativeCounter C++ interface.
    """

    def __init__(self, collect_diagnostics: bool = False) -> None:
        self._collect_diagnostics = bool(collect_diagnostics)
        self._active = False
        self._paused = False
        self._total_flops = 0
        self._total_bops = 0
        self._total_memory_bytes = 0
        self._event_count = 0
        self._operator_flops: dict[str, int] = {}
        self._operator_bops: dict[str, int] = {}
        self._operator_memory_bytes: dict[str, int] = {}
        self._operator_errors: dict[str, str] = {}
        self._mode: _DispatchCounterMode | None = None

    def _record_op(self, canon_op: str, flops: int, bops: int, mem_bytes: int) -> None:
        self._total_flops += int(flops)
        self._total_bops += int(bops)
        self._total_memory_bytes += int(mem_bytes)
        if self._collect_diagnostics:
            self._event_count += 1
            if flops > 0 or mem_bytes > 0:
                self._operator_flops[canon_op] = self._operator_flops.get(canon_op, 0) + int(flops)
                self._operator_bops[canon_op] = self._operator_bops.get(canon_op, 0) + int(bops)
                self._operator_memory_bytes[canon_op] = self._operator_memory_bytes.get(canon_op, 0) + int(mem_bytes)

    def start(self) -> None:
        if self._active:
            return
        self._paused = False
        self._mode = _DispatchCounterMode(self)
        self._mode.__enter__()
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        self._paused = False
        if self._mode is not None:
            try:
                self._mode.__exit__(None, None, None)
            finally:
                self._mode = None

    def reset(self) -> None:
        self._total_flops = 0
        self._total_bops = 0
        self._total_memory_bytes = 0
        self._event_count = 0
        self._operator_flops.clear()
        self._operator_bops.clear()
        self._operator_memory_bytes.clear()
        self._operator_errors.clear()

    def restart(self) -> None:
        if self._active:
            self.stop()
        self.reset()
        self.start()

    def stop_and_consume(self) -> tuple[int, int, int]:
        self.stop()
        return (self._total_flops, self._total_bops, self._total_memory_bytes)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def add_flops(self, value: int) -> None:
        self._total_flops += int(value)

    def add_bops(self, value: int) -> None:
        self._total_bops += int(value)

    def add_memory_bytes(self, value: int) -> None:
        self._total_memory_bytes += int(value)

    @property
    def total_flops(self) -> int:
        return self._total_flops

    @property
    def total_bops(self) -> int:
        return self._total_bops

    @property
    def total_memory_bytes(self) -> int:
        return self._total_memory_bytes

    @property
    def collect_diagnostics(self) -> bool:
        return self._collect_diagnostics

    @collect_diagnostics.setter
    def collect_diagnostics(self, value: bool) -> None:
        self._collect_diagnostics = bool(value)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def event_count(self) -> int:
        return self._event_count

    @property
    def operator_flops(self) -> dict[str, int]:
        return dict(self._operator_flops)

    @property
    def operator_bops(self) -> dict[str, int]:
        return dict(self._operator_bops)

    @property
    def operator_memory_bytes(self) -> dict[str, int]:
        return dict(self._operator_memory_bytes)

    @property
    def operator_errors(self) -> dict[str, str]:
        return dict(self._operator_errors)

    @property
    def supported_operators(self) -> list[str]:
        return list(_SUPPORTED_OPERATORS)
