#include "memory_ops.h"

#include "elementwise_ops.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace floppy::native {

namespace {

const at::Tensor* first_defined_tensor(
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

struct ReductionStats {
    bool valid = false;
    std::uint64_t in_numel = 0;
    std::uint64_t out_elements = 0;
    std::uint64_t elem_bytes = 0;
};

ReductionStats compute_reduction_stats(
    const at::RecordFunction& function,
    const std::size_t dims_arg_index
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    if (!input.defined()) {
        return {};
    }

    const std::uint64_t in_numel = tensor_numel(input);
    const std::uint64_t elem_bytes = tensor_element_bytes(input);
    std::uint64_t out_elements = 1;

    if (inputs.size() > dims_arg_index) {
        const c10::IValue& dim_arg = inputs[dims_arg_index];
        const int64_t rank = input.dim();

        if (dim_arg.isIntList()) {
            const auto dims = dim_arg.toIntVector();
            if (!dims.empty()) {
                out_elements = in_numel;
                for (int64_t dim : dims) {
                    if (dim < 0) {
                        dim += rank;
                    }
                    if (dim >= 0 && dim < rank) {
                        const std::uint64_t dim_size = dimension_to_uint64(input.size(dim));
                        if (dim_size > 0) {
                            out_elements /= dim_size;
                        }
                    }
                }
            }
        }
        else if (dim_arg.isInt()) {
            int64_t dim = dim_arg.toInt();
            if (dim < 0) {
                dim += rank;
            }
            if (dim >= 0 && dim < rank) {
                const std::uint64_t dim_size = dimension_to_uint64(input.size(dim));
                out_elements = dim_size > 0 ? (in_numel / dim_size) : 0;
            }
        }
    }

    return ReductionStats{true, in_numel, out_elements, elem_bytes};
}

}  // namespace

OperatorCost calculate_cat_memory_cost(
    const at::RecordFunction& function
) {
    const std::uint64_t input_bytes = sum_input_tensor_bytes(function);
    if (input_bytes == 0) {
        return {};
    }

    return OperatorCost{0, checked_multiply(input_bytes, 2)};
}

OperatorCost calculate_clone_memory_cost(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_defined_tensor(function);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t bytes = tensor_bytes(*input);
    return OperatorCost{0, checked_multiply(bytes, 2)};
}

OperatorCost calculate_copy_memory_cost(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& dst = inputs[0].toTensor();
    if (!dst.defined()) {
        return {};
    }

    return make_cost(function, 0, tensor_bytes(dst));
}

OperatorCost calculate_same_shape_memory_cost(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_defined_tensor(function);
    if (input == nullptr) {
        return {};
    }

    return make_cost(function, 0, tensor_bytes(*input));
}

OperatorCost calculate_sum_prod_reduction_flops(
    const at::RecordFunction& function
) {
    const ReductionStats stats = compute_reduction_stats(function, 1);
    if (!stats.valid) {
        return {};
    }

    const std::uint64_t flops =
        stats.in_numel > stats.out_elements ? (stats.in_numel - stats.out_elements) : 0;
    const std::uint64_t output_bytes = checked_multiply(stats.out_elements, stats.elem_bytes);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_mean_reduction_flops(
    const at::RecordFunction& function
) {
    const ReductionStats stats = compute_reduction_stats(function, 1);
    if (!stats.valid) {
        return {};
    }

    const std::uint64_t flops = stats.in_numel;
    const std::uint64_t output_bytes = checked_multiply(stats.out_elements, stats.elem_bytes);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_aminmax_reduction_flops(
    const at::RecordFunction& function
) {
    const ReductionStats stats = compute_reduction_stats(function, 1);
    if (!stats.valid) {
        return {};
    }

    const std::uint64_t diff =
        stats.in_numel > stats.out_elements ? (stats.in_numel - stats.out_elements) : 0;
    const std::uint64_t flops = checked_multiply(diff, 2);
    const std::uint64_t output_bytes = checked_multiply(
        stats.out_elements,
        checked_multiply(stats.elem_bytes, 2)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_var_std_reduction_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const ReductionStats stats = (inputs.size() >= 2 && inputs[1].isIntList())
        ? compute_reduction_stats(function, 1)
        : compute_reduction_stats(function, inputs.size());
    if (!stats.valid) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(stats.in_numel, 3);
    std::uint64_t output_bytes = checked_multiply(stats.out_elements, stats.elem_bytes);

    const char* raw_name = function.name();
    const std::string_view op_name =
        raw_name != nullptr ? std::string_view(raw_name) : std::string_view();
    if (op_name.find("_mean") != std::string_view::npos) {
        output_bytes = checked_multiply(output_bytes, 2);
    }

    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_vector_norm_flops(
    const at::RecordFunction& function
) {
    const ReductionStats stats = compute_reduction_stats(function, 2);
    if (!stats.valid) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(stats.in_numel, 2);
    const std::uint64_t output_bytes = checked_multiply(stats.out_elements, stats.elem_bytes);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_cumulative_ops_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = first_defined_tensor(function);
    if (input == nullptr) {
        return {};
    }

    return make_cost(function, tensor_numel(*input), tensor_bytes(*input));
}

OperatorCost calculate_max_min_ops_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    if (inputs.size() >= 2 && inputs[1].isTensor()) {
        return calculate_binary_elementwise_flops(function);
    }

    const at::Tensor& input = inputs[0].toTensor();
    if (!input.defined()) {
        return {};
    }

    const std::uint64_t in_numel = tensor_numel(input);
    const std::uint64_t elem_bytes = tensor_element_bytes(input);

    if (inputs.size() >= 2 && inputs[1].isInt()) {
        const ReductionStats stats = compute_reduction_stats(function, 1);
        const std::uint64_t flops =
            stats.in_numel > stats.out_elements ? (stats.in_numel - stats.out_elements) : 0;
        const std::uint64_t out_elem_bytes = checked_add(
            elem_bytes,
            static_cast<std::uint64_t>(sizeof(int64_t))
        );
        const std::uint64_t output_bytes = checked_multiply(stats.out_elements, out_elem_bytes);
        return make_cost(function, flops, output_bytes);
    }

    const std::uint64_t flops = in_numel > 1 ? (in_numel - 1) : 0;
    return make_cost(function, flops, elem_bytes);
}

}  // namespace floppy::native
