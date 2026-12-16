#include "pooling_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace floppy::native {

namespace {

std::uint64_t calculate_output_dimension(
    const int64_t input_size,
    const int64_t kernel_size,
    const int64_t stride,
    const int64_t padding,
    const int64_t dilation,
    const bool ceil_mode
) {
    if (
        input_size < 0 ||
        kernel_size <= 0 ||
        stride <= 0 ||
        padding < 0 ||
        dilation <= 0
    ) {
        throw std::runtime_error(
            "Invalid pooling dimension parameters."
        );
    }

    const int64_t effective_kernel =
        dilation * (kernel_size - 1) + 1;

    const int64_t numerator =
        input_size
        + 2 * padding
        - effective_kernel;

    if (numerator < 0) {
        return 0;
    }

    int64_t output_size = 0;

    if (ceil_mode) {
        output_size =
            (numerator + stride - 1) / stride + 1;
    }
    else {
        output_size =
            numerator / stride + 1;
    }

    if (
        ceil_mode &&
        (output_size - 1) * stride >= input_size + padding
    ) {
        --output_size;
    }

    if (output_size < 0) {
        return 0;
    }

    return dimension_to_uint64(output_size);
}

std::vector<int64_t> normalized_int_list(
    const c10::IValue& value,
    const std::size_t dimensions,
    const int64_t default_value
) {
    if (!value.isIntList()) {
        return {};
    }

    std::vector<int64_t> values =
        value.toIntVector();

    if (values.empty()) {
        values.assign(
            dimensions,
            default_value
        );
    }
    else if (values.size() == 1 && dimensions > 1) {
        values.assign(
            dimensions,
            values[0]
        );
    }

    return values;
}

std::size_t infer_spatial_dimensions(
    const std::string_view operator_name,
    const int64_t input_dim
) {
    if (operator_name.find("1d") != std::string_view::npos) {
        return 1;
    }
    if (operator_name.find("2d") != std::string_view::npos) {
        return 2;
    }
    if (operator_name.find("3d") != std::string_view::npos) {
        return 3;
    }
    return input_dim >= 2 ? static_cast<std::size_t>(input_dim - 2) : 0;
}

OperatorCost calculate_adaptive_pooling_impl(
    const at::RecordFunction& function,
    const bool with_indices
) {
    const auto inputs = function.inputs();

    if (
        inputs.size() < 2 ||
        !inputs[0].isTensor() ||
        !inputs[1].isIntList()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    if (!input.defined() || input.dim() < 2) {
        return {};
    }

    const char* raw_name = function.name();
    const std::string_view operator_name =
        raw_name != nullptr ? std::string_view(raw_name) : std::string_view();

    const std::size_t spatial_dimensions =
        infer_spatial_dimensions(operator_name, input.dim());

    const std::size_t input_dim = static_cast<std::size_t>(input.dim());
    if (
        spatial_dimensions == 0 ||
        input_dim < spatial_dimensions + 1 ||
        input_dim > spatial_dimensions + 2
    ) {
        return {};
    }

    const std::vector<int64_t> output_size = inputs[1].toIntVector();
    if (output_size.size() != spatial_dimensions) {
        return {};
    }

    const std::size_t leading_dims = input_dim - spatial_dimensions;
    std::uint64_t output_elements = 1;
    for (std::size_t d = 0; d < leading_dims; ++d) {
        output_elements = checked_multiply(
            output_elements,
            dimension_to_uint64(input.size(static_cast<int64_t>(d)))
        );
    }

    for (const int64_t dimension : output_size) {
        output_elements = checked_multiply(
            output_elements,
            dimension_to_uint64(dimension)
        );
    }

    const std::uint64_t elem_bytes = with_indices
        ? checked_add(
              tensor_element_bytes(input),
              static_cast<std::uint64_t>(sizeof(int64_t))
          )
        : tensor_element_bytes(input);

    const std::uint64_t output_bytes = checked_multiply(output_elements, elem_bytes);
    return make_cost(function, output_elements, output_bytes);
}

}  // namespace

OperatorCost calculate_pooling_flops(
    const at::RecordFunction& function
) {
    /*
     * Supported signatures
     *
     * max_pool1d
     * max_pool2d_with_indices
     * max_pool3d_with_indices
     * avg_pool2d
     * avg_pool3d
     *
     * Layout comune:
     * 0: input
     * 1: kernel_size
     * 2: stride
     * 3: padding
     *
     * Per max pool:
     * 4: dilation
     * 5: ceil_mode
     *
     * Per avg pool:
     * 4: ceil_mode
     * 5: count_include_pad
     * 6: divisor_override (2D/3D)
     */
    const auto inputs = function.inputs();

    if (
        inputs.size() < 5 ||
        !inputs[0].isTensor() ||
        !inputs[1].isIntList() ||
        !inputs[2].isIntList() ||
        !inputs[3].isIntList()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    if (!input.defined() || input.dim() < 2) {
        return {};
    }

    const char* raw_name = function.name();
    const std::string_view operator_name =
        raw_name != nullptr ? std::string_view(raw_name) : std::string_view();

    const std::size_t spatial_dimensions =
        infer_spatial_dimensions(operator_name, input.dim());

    const std::size_t input_dim = static_cast<std::size_t>(input.dim());
    if (
        spatial_dimensions == 0 ||
        input_dim < spatial_dimensions + 1 ||
        input_dim > spatial_dimensions + 2
    ) {
        return {};
    }

    const std::vector<int64_t> kernel =
        normalized_int_list(inputs[1], spatial_dimensions, 1);

    const std::vector<int64_t> raw_stride = inputs[2].toIntVector();
    const std::vector<int64_t> stride = raw_stride.empty()
        ? kernel
        : normalized_int_list(inputs[2], spatial_dimensions, 0);

    const std::vector<int64_t> padding =
        normalized_int_list(inputs[3], spatial_dimensions, 0);

    if (
        kernel.size() != spatial_dimensions ||
        stride.size() != spatial_dimensions ||
        padding.size() != spatial_dimensions
    ) {
        return {};
    }

    const bool is_max_pool =
        operator_name.find("max_pool") != std::string_view::npos;

    const bool with_indices =
        operator_name.find("with_indices") != std::string_view::npos;

    std::vector<int64_t> dilation(spatial_dimensions, 1);
    bool ceil_mode = false;

    if (is_max_pool) {
        if (
            inputs.size() < 6 ||
            !inputs[4].isIntList() ||
            !inputs[5].isBool()
        ) {
            return {};
        }

        dilation = normalized_int_list(inputs[4], spatial_dimensions, 1);
        ceil_mode = inputs[5].toBool();
    }
    else {
        if (!inputs[4].isBool()) {
            return {};
        }

        ceil_mode = inputs[4].toBool();
    }

    if (dilation.size() != spatial_dimensions) {
        return {};
    }

    const std::size_t leading_dims = input_dim - spatial_dimensions;
    std::uint64_t output_elements = 1;
    for (std::size_t d = 0; d < leading_dims; ++d) {
        output_elements = checked_multiply(
            output_elements,
            dimension_to_uint64(input.size(static_cast<int64_t>(d)))
        );
    }

    for (
        std::size_t dimension = 0;
        dimension < spatial_dimensions;
        ++dimension
    ) {
        output_elements = checked_multiply(
            output_elements,
            calculate_output_dimension(
                input.size(static_cast<int64_t>(leading_dims + dimension)),
                kernel[dimension],
                stride[dimension],
                padding[dimension],
                dilation[dimension],
                ceil_mode
            )
        );
    }

    const std::uint64_t elem_bytes = with_indices
        ? checked_add(tensor_element_bytes(input), static_cast<std::uint64_t>(sizeof(int64_t)))
        : tensor_element_bytes(input);

    const std::uint64_t output_bytes = checked_multiply(output_elements, elem_bytes);
    return make_cost(function, output_elements, output_bytes);
}

OperatorCost calculate_adaptive_avg_pooling_flops(
    const at::RecordFunction& function
) {
    return calculate_adaptive_pooling_impl(function, false);
}

OperatorCost calculate_adaptive_max_pooling_flops(
    const at::RecordFunction& function
) {
    return calculate_adaptive_pooling_impl(function, true);
}

}  // namespace floppy::native
