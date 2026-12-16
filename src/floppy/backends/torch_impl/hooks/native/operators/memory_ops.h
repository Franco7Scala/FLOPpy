#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_cat_memory_cost(
    const at::RecordFunction& function
);

OperatorCost calculate_clone_memory_cost(
    const at::RecordFunction& function
);

OperatorCost calculate_copy_memory_cost(
    const at::RecordFunction& function
);

OperatorCost calculate_same_shape_memory_cost(
    const at::RecordFunction& function
);

OperatorCost calculate_sum_prod_reduction_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_mean_reduction_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_aminmax_reduction_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_var_std_reduction_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_vector_norm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_cumulative_ops_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_max_min_ops_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
