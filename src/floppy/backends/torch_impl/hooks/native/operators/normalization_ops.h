#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_native_layer_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_rms_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_batch_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_group_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_softmax_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
