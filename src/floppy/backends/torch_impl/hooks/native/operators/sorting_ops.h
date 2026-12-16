#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Computes the legacy FLOPpy cost for topk, sort, and argsort.
 *
 * numel(input) * log2(max(2, numel(input)))
 */
OperatorCost calculate_sorting_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
