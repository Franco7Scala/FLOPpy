#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Computes the FLOPs and memory traffic for the canonical aten::_convolution operator.
 *
 * Supports standard and transposed 1D, 2D, and 3D convolutions, including grouped and depthwise variants
 */
OperatorCost calculate_convolution_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
