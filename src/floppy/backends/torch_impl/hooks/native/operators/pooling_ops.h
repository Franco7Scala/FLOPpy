#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Legacy FLOPpy pooling cost:
 *
 * FLOP = number of output elements.
 */
OperatorCost calculate_pooling_flops(
    const at::RecordFunction& function
);

/**
 * Legacy FLOPpy cost for adaptive average pooling:
 *
 * FLOP = number of output elements.
 */
OperatorCost calculate_adaptive_avg_pooling_flops(
    const at::RecordFunction& function
);

/**
 * Computes cost for adaptive max pooling operations (output + indices).
 */
OperatorCost calculate_adaptive_max_pooling_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
