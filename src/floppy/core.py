from __future__ import annotations
from contextlib import AbstractContextManager
from typing import Any, Dict, Optional
from .backends import create_backend
from .logging import create_logger
from .backends.torch_impl.hooks.training_hooks import TorchTrainingHooks
from .utils.tokenizer_ops import wrap_tokenizer
from .utils.wandb_configuration import WandbConfiguration


class Tracker(AbstractContextManager):
    """
    Tracker hook-only.

    Responsibilities:
    - Initialize backend and logger
    - Activate FLOP/BOP count of the model by backend
    - Activate the training hook (loss/optimizer) by TorchTrainingHooks
    - Maintain the final global counters
    - Generate the final summary for loggers and reports
    """

    def __init__(
        self,
        model,
        backend: str = "auto",
        export_path: Optional[str] = None,
        wandb_config: Optional[WandbConfiguration] = None,
        run_name: Optional[str] = None,
    ):
        self.logger = create_logger(export_path=export_path, wandb_config=wandb_config, run_name=run_name)
        self.backend = create_backend(model, backend, logger=self.logger)

        # Aggregate counters
        self._preproc_ops: int = 0

        # Loss FLOPs / BOPs
        self._loss_forward_flop: int = 0
        self._loss_forward_bop: int = 0
        self._loss_backward_flop: int = 0
        self._loss_backward_bop: int = 0

        # Optimizer FLOPs / BOPs
        self._optimizer_flop: int = 0
        self._optimizer_bop: int = 0

        # Training hooks
        self._hooks: Optional[TorchTrainingHooks] = None

        # Internal state for debug / future extensibility
        self._last_model_output: Any = None
        self._last_backward_seen: bool = False
        self._last_optimizer_step_seen: bool = False

    # ------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------
    def __enter__(self):
        self.backend.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._hooks is not None:
            self._hooks.uninstall()
            self._hooks = None

        self.backend.stop()

        if self.logger is not None and hasattr(self.logger, "log_summary"):
            self.logger.log_summary(self.build_summary_dict())

        if self.logger is not None:
            self.logger.close()

        return False

    # ------------------------------------------------------------
    # Final metrics - model
    # ------------------------------------------------------------

    @property
    def total_model_forward_flop(self) -> int:
        return int(self.backend.get_total_forward_flop())

    @property
    def total_model_forward_bop(self) -> int:
        return int(self.backend.get_total_forward_bop())

    @property
    def total_model_backward_flop(self) -> int:
        return int(self.backend.get_total_backward_flop())

    @property
    def total_model_backward_bop(self) -> int:
        return int(self.backend.get_total_backward_bop())

    # --- Memory Bytes ---
    @property
    def total_model_forward_memory_bytes(self) -> int:
        return int(getattr(self.backend, "total_forward_memory_bytes", 0))

    @property
    def total_model_backward_memory_bytes(self) -> int:
        return int(getattr(self.backend, "total_backward_memory_bytes", 0))

    # ------------------------------------------------------------
    # Final metrics - preprocessing
    # ------------------------------------------------------------

    @property
    def total_preproc_ops(self) -> int:
        return int(self._preproc_ops)

    # ------------------------------------------------------------
    # Final metrics - loss
    # ------------------------------------------------------------

    @property
    def total_loss_forward_flop(self) -> int:
        return int(self._loss_forward_flop)

    @property
    def total_loss_forward_bop(self) -> int:
        return int(self._loss_forward_bop)

    @property
    def total_loss_backward_flop(self) -> int:
        return int(self._loss_backward_flop)

    @property
    def total_loss_backward_bop(self) -> int:
        return int(self._loss_backward_bop)

    # ------------------------------------------------------------
    # Final metrics - optimizer
    # ------------------------------------------------------------

    @property
    def total_optimizer_flop(self) -> int:
        return int(self._optimizer_flop)

    @property
    def total_optimizer_bop(self) -> int:
        return int(self._optimizer_bop)

    # ------------------------------------------------------------
    # Final totals & Arithmetic Intensity
    # ------------------------------------------------------------

    @property
    def total_overall_flop(self) -> int:
        return (
                self.total_model_forward_flop
                + self.total_model_backward_flop
                + self.total_loss_forward_flop
                + self.total_loss_backward_flop
                + self.total_optimizer_flop
        )

    @property
    def total_overall_bop(self) -> int:
        return (
                self.total_model_forward_bop
                + self.total_model_backward_bop
                + self.total_loss_forward_bop
                + self.total_loss_backward_bop
                + self.total_optimizer_bop
        )

    @property
    def arithmetic_intensity(self) -> float:
        """
        Calculates the Arithmetic Intensity (FLOPs / Memory Bytes Transferred).
        Returns 0.0 if memory tracking is not supported by the current backend.
        """
        total_flops = self.total_model_forward_flop + self.total_model_backward_flop
        total_bytes = self.total_model_forward_memory_bytes + self.total_model_backward_memory_bytes

        if total_bytes > 0:
            return float(total_flops) / float(total_bytes)

        return 0.0

    # ------------------------------------------------------------
    # API preprocessing / tokenizer
    # ------------------------------------------------------------
    def add_preproc_ops(self, ops: int) -> None:
        if ops is None:
            return

        value = int(ops)
        if value > 0:
            self._preproc_ops += value

    def wrap_tokenizer(self, base_tokenizer, cost_model: str = "chars+tokens"):
        return wrap_tokenizer(
            base_tokenizer=base_tokenizer,
            tracker=self,
            cost_model=cost_model,
        )

    # ------------------------------------------------------------
    # API hooks (torch_impl)
    # ------------------------------------------------------------
    def attach_torch_hooks(self, model, loss_fn=None, optimizer=None, enable_debug_print: bool = False) -> None:
        """
        Installs PyTorch hooks for loss and optimizer.

        Note:
        - Model FLOPs/BOPs are counted by the backend.
        - Loss and optimizer FLOPs/BOPs are counted dynamically by TorchTrainingHooks.
        """
        if self._hooks is not None:
            self._hooks.uninstall()

        self._hooks = TorchTrainingHooks(self, enable_debug_print=enable_debug_print)
        self._hooks.install(model=model, loss_fn=loss_fn, optimizer=optimizer)

    # ------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------
    def build_summary_dict(self) -> Dict[str, Any]:
        return {
            "total_model_forward_flop": self.total_model_forward_flop,
            "total_model_forward_bop": self.total_model_forward_bop,
            "total_model_backward_flop": self.total_model_backward_flop,
            "total_model_backward_bop": self.total_model_backward_bop,
            "total_optimizer_flop": self.total_optimizer_flop,
            "total_optimizer_bop": self.total_optimizer_bop,
            "total_loss_forward_flop": self.total_loss_forward_flop,
            "total_loss_forward_bop": self.total_loss_forward_bop,
            "total_loss_backward_flop": self.total_loss_backward_flop,
            "total_loss_backward_bop": self.total_loss_backward_bop,
            "total_preproc_ops": self.total_preproc_ops,
            "total_overall_flop": self.total_overall_flop,
            "total_overall_bop": self.total_overall_bop,
            "total_forward_memory_bytes": self.total_model_forward_memory_bytes,
            "total_backward_memory_bytes": self.total_model_backward_memory_bytes,
            "arithmetic_intensity": self.arithmetic_intensity,
        }

    def build_progress_dict(self) -> Dict[str, Any]:
        """
        Returns the current accumulated FLOP/BOP/AI snapshot.
        Used for intermediate batch/epoch logging.
        """
        return self.build_summary_dict()
