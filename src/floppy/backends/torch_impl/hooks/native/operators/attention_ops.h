#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Calculates the FLOPs and memory traffic of scaled dot-product attention kernels.
 *
 * The wrapper aten::scaled_dot_product_attention is not counted, to avoid duplicates.
 *
 * Decomposed math backends are still counted via bmm, softmax, and element-wise operators
 */
OperatorCost calculate_flash_attention_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
