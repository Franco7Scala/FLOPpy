#include "elementwise_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace floppy::native {

namespace {

std::uint64_t broadcast_numel(
    const at::Tensor& first,
    const at::Tensor& second
) {
    if (!first.defined() || !second.defined()) {
        return 0;
    }

    const auto first_sizes = first.sizes();
    const auto second_sizes = second.sizes();

    const std::size_t first_rank =
        static_cast<std::size_t>(first_sizes.size());
    const std::size_t second_rank =
        static_cast<std::size_t>(second_sizes.size());
    const std::size_t output_rank =
        (std::max)(first_rank, second_rank);

    std::uint64_t elements = 1;

    for (std::size_t offset = 0; offset < output_rank; ++offset) {
        const int64_t first_dimension =
            offset < first_rank
                ? first_sizes[first_rank - 1 - offset]
                : 1;

        const int64_t second_dimension =
            offset < second_rank
                ? second_sizes[second_rank - 1 - offset]
                : 1;

        if (
            first_dimension != second_dimension &&
            first_dimension != 1 &&
            second_dimension != 1
        ) {
            return 0;
        }

        elements = checked_multiply(
            elements,
            dimension_to_uint64(
                (std::max)(first_dimension, second_dimension)
            )
        );
    }

    return elements;
}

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

std::pair<std::uint64_t, std::uint64_t> first_tensor_list_stats(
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

        const std::uint64_t numel = tensor_numel(tensor);
        total_numel = checked_add(total_numel, numel);
        total_bytes = checked_add(
            total_bytes,
            checked_multiply(numel, tensor_element_bytes(tensor))
        );
    }

    return {total_numel, total_bytes};
}

}  // namespace

OperatorCost calculate_unary_elementwise_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(*input);
    const std::uint64_t output_bytes = checked_multiply(
        flops,
        tensor_element_bytes(*input)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_binary_elementwise_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& first = inputs[0].toTensor();

    if (!first.defined()) {
        return {};
    }

    std::uint64_t elements = 0;
    std::uint64_t out_elem_bytes = tensor_element_bytes(first);

    if (inputs.size() >= 2 && inputs[1].isTensor()) {
        const at::Tensor& second = inputs[1].toTensor();
        if (!second.defined()) {
            return {};
        }
        elements = broadcast_numel(first, second);
        out_elem_bytes = (std::max)(out_elem_bytes, tensor_element_bytes(second));
    }
    else {
        elements = tensor_numel(first);
    }

    if (elements == 0) {
        return {};
    }

    const std::uint64_t output_bytes = checked_multiply(elements, out_elem_bytes);
    return make_cost(function, elements, output_bytes);
}

OperatorCost calculate_abs_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() != 1 || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    if (!input.defined()) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(input);
    return make_cost(function, flops, tensor_bytes(input));
}

OperatorCost calculate_add_inplace_flops(
    const at::RecordFunction& function
) {
    return calculate_inplace_elementwise_flops(function);
}

OperatorCost calculate_inplace_elementwise_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    if (!self.defined()) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(self);
    return make_cost(function, flops, tensor_bytes(self));
}

OperatorCost calculate_complex_elementwise_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    if (!self.defined()) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(tensor_numel(self), 3);
    return make_cost(function, flops, tensor_bytes(self));
}

OperatorCost calculate_foreach_elementwise_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, output_bytes] = first_tensor_list_stats(function);
    if (total_numel == 0 && output_bytes == 0) {
        return {};
    }

    return make_cost(function, total_numel, output_bytes);
}

OperatorCost calculate_foreach_complex_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, output_bytes] = first_tensor_list_stats(function);
    if (total_numel == 0 && output_bytes == 0) {
        return {};
    }

    return make_cost(function, checked_multiply(total_numel, 3), output_bytes);
}

OperatorCost calculate_foreach_lerp_flops(
    const at::RecordFunction& function
) {
    const auto [total_numel, output_bytes] = first_tensor_list_stats(function);
    if (total_numel == 0 && output_bytes == 0) {
        return {};
    }

    return make_cost(function, checked_multiply(total_numel, 2), output_bytes);
}

OperatorCost calculate_foreach_norm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensorList()) {
        return {};
    }

    std::uint64_t total_numel = 0;
    std::uint64_t output_bytes = 0;
    for (const at::Tensor& tensor : inputs[0].toTensorList()) {
        if (!tensor.defined()) {
            return {};
        }
        total_numel = checked_add(total_numel, tensor_numel(tensor));
        output_bytes = checked_add(output_bytes, tensor_element_bytes(tensor));
    }

    if (total_numel == 0) {
        return {};
    }

    return make_cost(function, checked_multiply(total_numel, 2), output_bytes);
}

OperatorCost calculate_lerp_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& first = inputs[0].toTensor();
    const at::Tensor& second = inputs[1].toTensor();
    if (!first.defined() || !second.defined()) {
        return {};
    }

    std::uint64_t elements = broadcast_numel(first, second);
    std::uint64_t out_elem_bytes = (std::max)(
        tensor_element_bytes(first),
        tensor_element_bytes(second)
    );

    if (inputs.size() >= 3 && inputs[2].isTensor()) {
        const at::Tensor& weight = inputs[2].toTensor();
        if (!weight.defined()) {
            return {};
        }
        const std::uint64_t w_bcast_1 = broadcast_numel(first, weight);
        const std::uint64_t w_bcast_2 = broadcast_numel(second, weight);
        if (w_bcast_1 == 0 || w_bcast_2 == 0) {
            return {};
        }
        elements = (std::max)(elements, (std::max)(w_bcast_1, w_bcast_2));
        out_elem_bytes = (std::max)(out_elem_bytes, tensor_element_bytes(weight));
    }

    if (elements == 0) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(elements, 2);
    const std::uint64_t output_bytes = checked_multiply(elements, out_elem_bytes);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_glu_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_tensor_input(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t in_numel = tensor_numel(*input);
    const std::uint64_t out_elements = in_numel / 2;
    const std::uint64_t output_bytes = checked_multiply(
        out_elements,
        tensor_element_bytes(*input)
    );
    return make_cost(function, in_numel, output_bytes);
}

}  // namespace floppy::native
