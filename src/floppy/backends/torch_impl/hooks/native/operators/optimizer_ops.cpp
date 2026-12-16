#include "optimizer_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <string_view>
#include <utility>

namespace floppy::native {

namespace {

const at::Tensor* first_tensor_input(
    const at::RecordFunction& function
) {
    for (const c10::IValue& value : function.inputs()) {
        if (value.isTensor()) {
            const at::Tensor& tensor = value.toTensor();

            if (tensor.defined()) {
                return &tensor;
            }
        }
    }

    return nullptr;
}

std::pair<std::uint64_t, std::uint64_t> param_list_stats(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensorList()) {
        return {0, 0};
    }

    std::uint64_t total_numel = 0;
    std::uint64_t total_bytes = 0;
    for (const at::Tensor& tensor : inputs[0].toTensorList()) {
        if (!tensor.defined()) {
            return {0, 0};
        }
        total_numel = checked_add(total_numel, tensor_numel(tensor));
        total_bytes = checked_add(total_bytes, tensor_bytes(tensor));
    }

    return {total_numel, total_bytes};
}

}  // namespace

OperatorCost calculate_optimizer_unary_inplace_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input =
        first_tensor_input(function);

    if (input == nullptr) {
        return {};
    }

    /*
     * Ignores in-place operations on scalar tensors.
     *
     * PyTorch uses div_ on scalars as an internal implementation detail of certain reductions,
     * such as MSELoss(mean). The reduction cost is already included in the canonical aten::mse_loss
     * calculator and must not be double counted.
     * Real optimizer operations observed on mul_ and div_, on the other hand, operate on parameter tensors.
     */
    if (input->dim() == 0) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(*input);
    return make_cost(function, flops, tensor_bytes(*input));
}

OperatorCost calculate_lerp_inplace_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input =
        first_tensor_input(function);

    if (input == nullptr) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(
        tensor_numel(*input),
        2
    );
    return make_cost(function, flops, tensor_bytes(*input));
}

OperatorCost calculate_complex_optimizer_inplace_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input =
        first_tensor_input(function);

    if (input == nullptr) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(
        tensor_numel(*input),
        3
    );
    return make_cost(function, flops, tensor_bytes(*input));
}

OperatorCost calculate_fused_adam_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, total_bytes] = param_list_stats(function);
    if (total_numel == 0 && total_bytes == 0) {
        return {};
    }

    const char* raw_name = function.name();
    const std::string_view op_name =
        raw_name != nullptr ? std::string_view(raw_name) : std::string_view();
    const std::uint64_t ops_per_param =
        op_name.find("adamw") != std::string_view::npos ? 11 : 10;

    const std::uint64_t flops = checked_multiply(total_numel, ops_per_param);
    const std::uint64_t output_bytes = checked_multiply(total_bytes, 3);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_fused_sgd_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, total_bytes] = param_list_stats(function);
    if (total_numel == 0 && total_bytes == 0) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(total_numel, 3);
    const std::uint64_t output_bytes = checked_multiply(total_bytes, 2);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_fused_adagrad_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, total_bytes] = param_list_stats(function);
    if (total_numel == 0 && total_bytes == 0) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(total_numel, 8);
    const std::uint64_t output_bytes = checked_multiply(total_bytes, 2);
    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
