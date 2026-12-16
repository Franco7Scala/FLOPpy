#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

OperatorCost calculate_recurrent_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
