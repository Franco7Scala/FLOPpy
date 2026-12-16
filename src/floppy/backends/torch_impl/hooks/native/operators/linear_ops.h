#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_dot_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_mv_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_mm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_bmm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_baddbmm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_addmm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_grouped_mm_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_addmv_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_addr_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_cdist_flops(
    const at::RecordFunction& function
);

OperatorCost calculate_pdist_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
