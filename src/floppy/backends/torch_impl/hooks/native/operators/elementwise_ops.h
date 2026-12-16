#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_unary_elementwise_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_binary_elementwise_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_abs_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_add_inplace_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_inplace_elementwise_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_complex_elementwise_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_foreach_elementwise_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_foreach_complex_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_foreach_lerp_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_foreach_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_lerp_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_glu_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
