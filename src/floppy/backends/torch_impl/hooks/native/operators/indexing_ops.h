#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_destination_indexing_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_index_select_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_gather_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_bincount_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
