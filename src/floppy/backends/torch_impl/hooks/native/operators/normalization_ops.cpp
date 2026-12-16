#include "normalization_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstdint>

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

OperatorCost scaled_input_cost(
    const at::RecordFunction& function,
    const std::uint64_t scale
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(tensor_numel(*input), scale);
    return make_cost(function, flops, tensor_bytes(*input));
}

}  // namespace

OperatorCost calculate_native_layer_norm_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t input_numel = tensor_numel(*input);
    const std::uint64_t elem_bytes = tensor_element_bytes(*input);
    const std::uint64_t flops = checked_multiply(input_numel, 4);
    std::uint64_t output_bytes = checked_multiply(input_numel, elem_bytes);

    const auto inputs = function.inputs();
    if (inputs.size() >= 2 && inputs[1].isIntList()) {
        std::uint64_t norm_elems = 1;
        for (const int64_t dim : inputs[1].toIntVector()) {
            norm_elems = checked_multiply(norm_elems, dimension_to_uint64(dim));
        }
        if (norm_elems > 0) {
            const std::uint64_t stats_elems = input_numel / norm_elems;
            const std::uint64_t stats_bytes = checked_multiply(
                checked_multiply(stats_elems, 2),
                elem_bytes
            );
            output_bytes = checked_add(output_bytes, stats_bytes);
        }
    }

    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_rms_norm_flops(
    const at::RecordFunction& function
) {
    return scaled_input_cost(function, 4);
}

OperatorCost calculate_batch_norm_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t input_numel = tensor_numel(*input);
    const std::uint64_t elem_bytes = tensor_element_bytes(*input);
    const std::uint64_t flops = checked_multiply(input_numel, 4);
    std::uint64_t output_bytes = checked_multiply(input_numel, elem_bytes);

    if (input->dim() >= 2) {
        const std::uint64_t channels = dimension_to_uint64(input->size(1));
        const std::uint64_t stats_bytes = checked_multiply(
            checked_multiply(channels, 2),
            elem_bytes
        );
        output_bytes = checked_add(output_bytes, stats_bytes);
    }

    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_group_norm_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t input_numel = tensor_numel(*input);
    const std::uint64_t elem_bytes = tensor_element_bytes(*input);
    const std::uint64_t flops = checked_multiply(input_numel, 4);
    std::uint64_t output_bytes = checked_multiply(input_numel, elem_bytes);

    const auto inputs = function.inputs();
    if (
        inputs.size() >= 7 &&
        inputs[3].isInt() &&
        inputs[6].isInt() &&
        inputs[3].toInt() > 0 &&
        inputs[6].toInt() > 0
    ) {
        const std::uint64_t batch = dimension_to_uint64(inputs[3].toInt());
        const std::uint64_t groups = dimension_to_uint64(inputs[6].toInt());
        const std::uint64_t stats_bytes = checked_multiply(
            checked_multiply(checked_multiply(batch, groups), 2),
            elem_bytes
        );
        output_bytes = checked_add(output_bytes, stats_bytes);
    }

    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_softmax_flops(
    const at::RecordFunction& function
) {
    return scaled_input_cost(function, 3);
}

}  // namespace floppy::native
