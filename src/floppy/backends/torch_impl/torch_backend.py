from __future__ import annotations
import weakref
from ..base import BaseBackend
from .hooks.flop_counter import UniversalFlopCounter

import torch
import torch.nn as nn


def _output_requires_grad(obj) -> bool:
    if isinstance(obj, torch.Tensor):
        return bool(obj.requires_grad)

    if isinstance(obj, (tuple, list)):
        return any(_output_requires_grad(item) for item in obj)

    if isinstance(obj, dict):
        return any(_output_requires_grad(val) for val in obj.values())

    return False


class TorchBackend(BaseBackend):
    """
    Backend for PyTorch models.

    Responsibilities:
    - Handles DataParallel / DDP via .module
    - Counts model FLOPs, BOPs, and memory traffic using the native ATen counter (UniversalFlopCounter)
    - Handles quantized layers (BitsAndBytes 4-bit/8-bit) via an escape hatch
    """

    _ACTIVE_BACKENDS: weakref.WeakSet[TorchBackend] = weakref.WeakSet()
    _ORIGINAL_TENSOR_BACKWARD = None

    def __init__(self, model: nn.Module, logger=None):
        self._root_model = model
        if isinstance(model, (nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            model = model.module

        super().__init__(model, logger=logger)
        self._root_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._quant_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._shared_counter = UniversalFlopCounter()
        self._flop_counter: UniversalFlopCounter | None = None
        self._forward_depth = 0
        self._cached_param_info: tuple[tuple[torch.nn.Parameter, int], ...] = ()
        self._total_param_numel: int = 0
        self._has_activation_ckpt_attr: bool = False

        self.forward_flops_at_last_backward = 0
        self.forward_bops_at_last_backward = 0
        self.forward_bytes_at_last_backward = 0
        self._grad_forward_flop = 0
        self._grad_forward_bop = 0
        self._grad_forward_bytes = 0
        self.total_forward_memory_bytes = 0
        self.total_backward_memory_bytes = 0

    @classmethod
    def _ensure_backward_hook(cls) -> None:
        if cls._ORIGINAL_TENSOR_BACKWARD is not None:
            return

        orig_backward = torch.Tensor.backward
        cls._ORIGINAL_TENSOR_BACKWARD = orig_backward

        def _patched_backward(tensor_obj, *args, **kwargs):
            result = orig_backward(tensor_obj, *args, **kwargs)
            if getattr(tensor_obj, "requires_grad", False) or getattr(tensor_obj, "grad_fn", None) is not None:
                for backend in list(cls._ACTIVE_BACKENDS):
                    backend._record_backward_step()
            return result

        torch.Tensor.backward = _patched_backward

    @classmethod
    def _maybe_restore_backward_hook(cls) -> None:
        if cls._ORIGINAL_TENSOR_BACKWARD is not None and len(cls._ACTIVE_BACKENDS) == 0:
            torch.Tensor.backward = cls._ORIGINAL_TENSOR_BACKWARD
            cls._ORIGINAL_TENSOR_BACKWARD = None

    def _record_backward_step(self) -> None:
        current_grad_f = self._grad_forward_flop
        current_grad_b = self._grad_forward_bop
        current_grad_m = self._grad_forward_bytes

        step_forward_flops = current_grad_f - self.forward_flops_at_last_backward
        step_forward_bops = current_grad_b - self.forward_bops_at_last_backward
        step_forward_bytes = current_grad_m - self.forward_bytes_at_last_backward

        if step_forward_flops <= 0 and step_forward_bytes <= 0:
            return

        total_params = self._total_param_numel
        if total_params > 0:
            trainable_params = sum(n for p, n in self._cached_param_info if p.requires_grad)
            trainable_ratio = trainable_params / total_params
        else:
            trainable_ratio = 0.0
        backward_multiplier = 1.0 + trainable_ratio

        if self._has_activation_ckpt_attr:
            is_checkpointing = bool(self._root_model.is_activation_checkpointing)
        else:
            is_checkpointing = bool(getattr(self._root_model, "is_gradient_checkpointing", False))

        if is_checkpointing:
            backward_multiplier += 1.0

        flops_to_add = int(step_forward_flops * backward_multiplier)
        bops_to_add = int(step_forward_bops * backward_multiplier)
        bytes_to_add = int(step_forward_bytes * backward_multiplier)

        self.total_backward_flop += flops_to_add
        self.total_backward_bop += bops_to_add
        self.total_backward_memory_bytes += bytes_to_add

        self.total_model_backward_flop = getattr(self, "total_model_backward_flop", 0) + flops_to_add
        self.total_model_backward_bop = getattr(self, "total_model_backward_bop", 0) + bops_to_add

        self.forward_flops_at_last_backward = current_grad_f
        self.forward_bops_at_last_backward = current_grad_b
        self.forward_bytes_at_last_backward = current_grad_m

    # ------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------
    def start(self):
        """Attaches the root hooks and the quantized escape hatch hooks."""
        self._cached_param_info = tuple((p, p.numel()) for p in self._root_model.parameters())
        self._total_param_numel = sum(n for _, n in self._cached_param_info)
        self._has_activation_ckpt_attr = hasattr(self._root_model, "is_activation_checkpointing")

        # 1. Root hooks to delimit one complete model forward pass
        pre_handle = self._root_model.register_forward_pre_hook(self._on_forward_start)
        post_handle = self._root_model.register_forward_hook(self._on_forward_end)
        self._root_handles.extend([pre_handle, post_handle])

        # 2. Escape hatch hooks for quantized black-box layers
        quantized_classes = {
            "Linear4bit", "Linear8bitLt",  # BitsAndBytes
            "QuantLinear",  # AutoGPTQ
            "WQLinear", "WQLinear_GEMM",  # AutoAWQ
            "HQQLinear",  # HQQ
            "BitLinear"  # 1-bit / 1.58-bit models
        }
        for _, module in self._root_model.named_modules():
            if module.__class__.__name__ in quantized_classes:
                h_pre = module.register_forward_pre_hook(self._on_quant_pre)
                h_post = module.register_forward_hook(self._on_quant_post)
                self._quant_handles.extend([h_pre, h_post])

        # 3. Transparent backward tracking via shared WeakSet hook
        TorchBackend._ACTIVE_BACKENDS.add(self)
        TorchBackend._ensure_backward_hook()

        # 4. Transparent generate tracking for Hugging Face models
        if hasattr(self._root_model, "generate") and callable(getattr(self._root_model, "generate")):
            self._original_generate = self._root_model.generate
            def _patched_generate(*args, **kwargs):
                self._on_forward_start(self._root_model, args)
                try:
                    result = self._original_generate(*args, **kwargs)

                finally:
                    self._on_forward_end(self._root_model, args, None)

                return result

            self._root_model.generate = _patched_generate

    def stop(self):
        """Detaches all hooks and restores monkey-patched methods."""
        if self._flop_counter is not None:
            self._flop_counter.stop()

        self._shared_counter.stop()
        self._flop_counter = None
        self._forward_depth = 0

        for handle in self._root_handles:
            handle.remove()

        self._root_handles.clear()

        for handle in self._quant_handles:
            handle.remove()

        self._quant_handles.clear()

        TorchBackend._ACTIVE_BACKENDS.discard(self)
        TorchBackend._maybe_restore_backward_hook()
        if hasattr(self, "_original_generate") and self._original_generate is not None:
            self._root_model.generate = self._original_generate
            self._original_generate = None

    # ------------------------------------------------------------
    # Root forward hooks (NativeCounter Integration)
    # ------------------------------------------------------------

    def _on_forward_start(self, module, inputs):
        """Start the model FLOP/BOP/memory counter."""
        if self._forward_depth == 0:
            self._shared_counter.restart()
            self._flop_counter = self._shared_counter

        self._forward_depth += 1

    def _on_forward_end(self, module, inputs, output):
        """Stops the counter, extracts the metrics, and updates the global states."""
        self._forward_depth -= 1
        if self._forward_depth == 0:
            self._batch_idx += 1
            forward_flop = 0
            forward_bop = 0
            forward_bytes = 0

            if self._flop_counter is not None:
                forward_flop, forward_bop, forward_bytes = self._flop_counter.stop_and_consume()
                self._flop_counter = None

            # Update batch metrics
            self._last_batch_flop = forward_flop
            self._last_batch_bop = forward_bop
            # Update global accumulated metrics
            self.total_forward_flop += forward_flop
            self.total_forward_bop += forward_bop
            self.total_forward_memory_bytes += forward_bytes
            if torch.is_grad_enabled() and _output_requires_grad(output):
                self._grad_forward_flop += forward_flop
                self._grad_forward_bop += forward_bop
                self._grad_forward_bytes += forward_bytes

    # ------------------------------------------------------------
    # Quantized "Escape Hatch" hooks
    # ------------------------------------------------------------

    def _on_quant_pre(self, module, inputs):
        """Pauses the counter right before BitsAndBytes performs its custom computations."""
        if self._flop_counter is not None:
            self._flop_counter.pause()

    def _on_quant_post(self, module, inputs, output):
        """Calculates FLOPs/BOPs/memory manually, including dequantization overhead, and resumes."""
        if self._flop_counter is not None:
            x = inputs[0]
            if isinstance(x, torch.Tensor):
                in_f = module.in_features
                out_f = module.out_features
                # Dynamic calculation for any batch or sequence size
                batch_elements = x.numel() // in_f
                # 1. Pure Matrix Multiplication FLOPs (Algorithmic complexity)
                matmul_flops = 2 * batch_elements * in_f * out_f
                # 2. Dequantization Overhead (Hardware Just-In-Time unpacking)
                # Every weight in the matrix must be unpacked and scaled (approx. 1 FLOP per weight)
                num_weights = in_f * out_f
                dequant_flops = num_weights
                total_flops = matmul_flops + dequant_flops
                # 3. Calculate Bit Operations (BOPs)
                # The bit-width is 4 for Linear4bit and 8 for Linear8bitLt
                if hasattr(module, "bits"):
                    bit_width = getattr(module, "bits")

                elif module.__class__.__name__ == "Linear8bitLt":
                    bit_width = 8

                elif module.__class__.__name__ == "BitLinear":
                    bit_width = 1

                else:
                    bit_width = 4

                self._flop_counter.add_flops(total_flops)
                # BOPs heuristic:
                # The MatMul represents the algorithmic load scaled down by the reduced bit-width,
                # while the dequantization overhead itself is processed using standard 16-bit logic.
                self._flop_counter.add_bops((matmul_flops * bit_width) + (dequant_flops * 16))

                in_bytes = x.numel() * x.element_size()
                out_bytes = output.numel() * output.element_size() if isinstance(output, torch.Tensor) else 0
                weight_bytes = (num_weights * bit_width) // 8
                self._flop_counter.add_memory_bytes(in_bytes + weight_bytes + out_bytes)

            self._flop_counter.resume()
