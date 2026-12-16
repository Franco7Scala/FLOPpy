#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_mse_loss_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_nll_loss_forward_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_pointwise_loss_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_bce_loss_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
