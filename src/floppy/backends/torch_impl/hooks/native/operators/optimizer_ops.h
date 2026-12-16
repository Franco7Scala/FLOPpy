#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Element-wise in-place operations used by optimizers:
 * one FLOP per element.
 *
 * Used for aten::mul_ and aten::div_.
 */
OperatorCost calculate_optimizer_unary_inplace_flops(
    const at::RecordFunction& function
);

/**
 * Linear interpolation in-place:
 *
 * self = self + weight * (end - self)
 *
 * Convention:
 * 2 FLOP for element.
 */
OperatorCost calculate_lerp_inplace_flops(
    const at::RecordFunction& function
);

/**
 * Complex operations:
 *
 * addcmul_: self += value * tensor1 * tensor2
 * addcdiv_: self += value * tensor1 / tensor2
 *
 * Historical FLOPpy convention:
 * 3 FLOP for element.
 */
OperatorCost calculate_complex_optimizer_inplace_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_fused_adam_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_fused_sgd_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_fused_adagrad_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
