#include "linear_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace floppy::native {

namespace {

std::uint64_t matrix_product_flops(
    const std::uint64_t batch,
    const std::uint64_t rows,
    const std::uint64_t columns,
    const std::uint64_t inner_dimension
) {
    std::uint64_t flops = 2;
    flops = checked_multiply(flops, batch);
    flops = checked_multiply(flops, rows);
    flops = checked_multiply(flops, columns);
    flops = checked_multiply(flops, inner_dimension);
    return flops;
}

}  // namespace

OperatorCost calculate_dot_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& first = inputs[0].toTensor();
    const at::Tensor& second = inputs[1].toTensor();

    if (
        !first.defined() ||
        !second.defined() ||
        first.dim() != 1 ||
        second.dim() != 1 ||
        first.size(0) != second.size(0)
    ) {
        return {};
    }

    const std::uint64_t flops = checked_multiply(2, dimension_to_uint64(first.size(0)));
    return make_cost(function, flops, tensor_element_bytes(first));
}

OperatorCost calculate_mv_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& matrix = inputs[0].toTensor();
    const at::Tensor& vector = inputs[1].toTensor();

    if (
        !matrix.defined() ||
        !vector.defined() ||
        matrix.dim() != 2 ||
        vector.dim() != 1 ||
        matrix.size(1) != vector.size(0)
    ) {
        return {};
    }

    const std::uint64_t rows = dimension_to_uint64(matrix.size(0));
    const std::uint64_t flops = matrix_product_flops(
        1,
        rows,
        1,
        dimension_to_uint64(matrix.size(1))
    );
    const std::uint64_t output_bytes = checked_multiply(rows, tensor_element_bytes(matrix));
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_mm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& first = inputs[0].toTensor();
    const at::Tensor& second = inputs[1].toTensor();

    if (
        !first.defined() ||
        !second.defined() ||
        first.dim() != 2 ||
        second.dim() != 2 ||
        first.size(1) != second.size(0)
    ) {
        return {};
    }

    const std::uint64_t rows = dimension_to_uint64(first.size(0));
    const std::uint64_t columns = dimension_to_uint64(second.size(1));
    const std::uint64_t flops = matrix_product_flops(
        1,
        rows,
        columns,
        dimension_to_uint64(first.size(1))
    );
    const std::uint64_t output_bytes = checked_multiply(
        checked_multiply(rows, columns),
        tensor_element_bytes(first)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_bmm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& first = inputs[0].toTensor();
    const at::Tensor& second = inputs[1].toTensor();

    if (
        !first.defined() ||
        !second.defined() ||
        first.dim() != 3 ||
        second.dim() != 3 ||
        first.size(0) != second.size(0) ||
        first.size(2) != second.size(1)
    ) {
        return {};
    }

    const std::uint64_t batch = dimension_to_uint64(first.size(0));
    const std::uint64_t rows = dimension_to_uint64(first.size(1));
    const std::uint64_t columns = dimension_to_uint64(second.size(2));
    const std::uint64_t flops = matrix_product_flops(
        batch,
        rows,
        columns,
        dimension_to_uint64(first.size(2))
    );
    const std::uint64_t output_bytes = checked_multiply(
        checked_multiply(checked_multiply(batch, rows), columns),
        tensor_element_bytes(first)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_baddbmm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 3 || !inputs[1].isTensor() || !inputs[2].isTensor()) {
        return {};
    }

    const at::Tensor& batch1 = inputs[1].toTensor();
    const at::Tensor& batch2 = inputs[2].toTensor();

    if (
        !batch1.defined() ||
        !batch2.defined() ||
        batch1.dim() != 3 ||
        batch2.dim() != 3 ||
        batch1.size(0) != batch2.size(0) ||
        batch1.size(2) != batch2.size(1)
    ) {
        return {};
    }

    const std::uint64_t batch = dimension_to_uint64(batch1.size(0));
    const std::uint64_t rows = dimension_to_uint64(batch1.size(1));
    const std::uint64_t columns = dimension_to_uint64(batch2.size(2));
    const std::uint64_t flops = matrix_product_flops(
        batch,
        rows,
        columns,
        dimension_to_uint64(batch1.size(2))
    );
    const std::uint64_t output_bytes = checked_multiply(
        checked_multiply(checked_multiply(batch, rows), columns),
        tensor_element_bytes(batch1)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_addmm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (
        inputs.size() < 3 ||
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[2].isTensor()
    ) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    const at::Tensor& mat1 = inputs[1].toTensor();
    const at::Tensor& mat2 = inputs[2].toTensor();

    if (
        !mat1.defined() ||
        !mat2.defined() ||
        mat1.dim() != 2 ||
        mat2.dim() != 2 ||
        mat1.size(1) != mat2.size(0)
    ) {
        return {};
    }

    const std::uint64_t rows = dimension_to_uint64(mat1.size(0));
    const std::uint64_t columns = dimension_to_uint64(mat2.size(1));

    const std::uint64_t matrix_flops = matrix_product_flops(
        1,
        rows,
        columns,
        dimension_to_uint64(mat1.size(1))
    );

    const std::uint64_t out_elements = checked_multiply(rows, columns);

    const std::uint64_t addition_flops =
        self.defined() && tensor_numel(self) > 0
            ? out_elements
            : 0;

    const std::uint64_t total_flops = checked_add(matrix_flops, addition_flops);
    const std::uint64_t output_bytes = checked_multiply(
        out_elements,
        tensor_element_bytes(mat1)
    );
    return make_cost(function, total_flops, output_bytes);
}

OperatorCost calculate_grouped_mm_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    const at::Tensor& mat2 = inputs[1].toTensor();
    if (!self.defined() || !mat2.defined()) {
        return {};
    }

    std::uint64_t flops = 0;
    std::uint64_t out_elements = 0;

    if (self.dim() == 2 && mat2.dim() == 3) {
        if (self.size(1) != mat2.size(1)) {
            return {};
        }
        const std::uint64_t total_m = dimension_to_uint64(self.size(0));
        const std::uint64_t k = dimension_to_uint64(self.size(1));
        const std::uint64_t n = dimension_to_uint64(mat2.size(2));
        flops = matrix_product_flops(1, total_m, n, k);
        out_elements = checked_multiply(total_m, n);
    }
    else if (self.dim() == 3 && mat2.dim() == 2) {
        if (self.size(2) != mat2.size(0)) {
            return {};
        }
        const std::uint64_t m = dimension_to_uint64(self.size(1));
        const std::uint64_t total_k = dimension_to_uint64(self.size(2));
        const std::uint64_t n = dimension_to_uint64(mat2.size(1));
        flops = matrix_product_flops(1, m, n, total_k);
        out_elements = checked_multiply(m, n);
    }
    else if (self.dim() == 2 && mat2.dim() == 2) {
        if (self.size(1) != mat2.size(0)) {
            return {};
        }
        std::uint64_t groups = 1;
        if (inputs.size() >= 3 && inputs[2].isTensor()) {
            const at::Tensor& offs = inputs[2].toTensor();
            if (offs.defined() && offs.dim() == 1) {
                groups = dimension_to_uint64(offs.size(0));
            }
        }
        const std::uint64_t m = dimension_to_uint64(self.size(0));
        const std::uint64_t total_k = dimension_to_uint64(self.size(1));
        const std::uint64_t n = dimension_to_uint64(mat2.size(1));
        flops = matrix_product_flops(1, m, n, total_k);
        out_elements = checked_multiply(checked_multiply(groups, m), n);
    }
    else if (self.dim() == 3 && mat2.dim() == 3) {
        if (self.size(0) != mat2.size(0) || self.size(2) != mat2.size(1)) {
            return {};
        }
        const std::uint64_t g = dimension_to_uint64(self.size(0));
        const std::uint64_t m = dimension_to_uint64(self.size(1));
        const std::uint64_t k = dimension_to_uint64(self.size(2));
        const std::uint64_t n = dimension_to_uint64(mat2.size(2));
        flops = matrix_product_flops(g, m, n, k);
        out_elements = checked_multiply(checked_multiply(g, m), n);
    }
    else {
        return {};
    }

    if (inputs.size() >= 4 && inputs[3].isTensor()) {
        const at::Tensor& bias = inputs[3].toTensor();
        if (bias.defined() && tensor_numel(bias) > 0) {
            flops = checked_add(flops, out_elements);
        }
    }

    const std::uint64_t output_bytes = checked_multiply(
        out_elements,
        tensor_element_bytes(self)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_addmv_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (
        inputs.size() < 3 ||
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[2].isTensor()
    ) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    const at::Tensor& mat = inputs[1].toTensor();
    const at::Tensor& vec = inputs[2].toTensor();

    if (
        !mat.defined() ||
        !vec.defined() ||
        mat.dim() != 2 ||
        vec.dim() != 1 ||
        mat.size(1) != vec.size(0)
    ) {
        return {};
    }

    const std::uint64_t rows = dimension_to_uint64(mat.size(0));
    const std::uint64_t cols = dimension_to_uint64(mat.size(1));
    const std::uint64_t matrix_flops = matrix_product_flops(1, rows, 1, cols);
    const std::uint64_t addition_flops =
        (self.defined() && tensor_numel(self) > 0) ? rows : 0;
    const std::uint64_t flops = checked_add(matrix_flops, addition_flops);
    const std::uint64_t output_bytes = checked_multiply(rows, tensor_element_bytes(mat));
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_addr_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (
        inputs.size() < 3 ||
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[2].isTensor()
    ) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    const at::Tensor& vec1 = inputs[1].toTensor();
    const at::Tensor& vec2 = inputs[2].toTensor();

    if (
        !vec1.defined() ||
        !vec2.defined() ||
        vec1.dim() != 1 ||
        vec2.dim() != 1
    ) {
        return {};
    }

    const std::uint64_t m = dimension_to_uint64(vec1.size(0));
    const std::uint64_t n = dimension_to_uint64(vec2.size(0));
    const std::uint64_t out_elements = checked_multiply(m, n);
    const std::uint64_t addition_flops =
        (self.defined() && tensor_numel(self) > 0) ? out_elements : 0;
    const std::uint64_t flops = checked_add(out_elements, addition_flops);
    const std::uint64_t output_bytes = checked_multiply(
        out_elements,
        tensor_element_bytes(vec1)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_cdist_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& x1 = inputs[0].toTensor();
    const at::Tensor& x2 = inputs[1].toTensor();

    if (
        !x1.defined() ||
        !x2.defined() ||
        x1.dim() < 2 ||
        x2.dim() < 2 ||
        x1.size(-1) != x2.size(-1)
    ) {
        return {};
    }

    const std::size_t b1 = static_cast<std::size_t>(x1.dim() - 2);
    const std::size_t b2 = static_cast<std::size_t>(x2.dim() - 2);
    const std::size_t b_out = (std::max)(b1, b2);
    std::uint64_t batch = 1;

    for (std::size_t offset = 0; offset < b_out; ++offset) {
        const int64_t d1 = offset < b1 ? x1.size(static_cast<int64_t>(b1 - 1 - offset)) : 1;
        const int64_t d2 = offset < b2 ? x2.size(static_cast<int64_t>(b2 - 1 - offset)) : 1;
        if (d1 != d2 && d1 != 1 && d2 != 1) {
            return {};
        }
        batch = checked_multiply(batch, dimension_to_uint64((std::max)(d1, d2)));
    }

    const std::uint64_t p = dimension_to_uint64(x1.size(-2));
    const std::uint64_t r = dimension_to_uint64(x2.size(-2));
    const std::uint64_t m = dimension_to_uint64(x1.size(-1));

    const std::uint64_t out_elements = checked_multiply(checked_multiply(batch, p), r);
    const std::uint64_t flops = checked_multiply(checked_multiply(out_elements, m), 3);
    const std::uint64_t output_bytes = checked_multiply(
        out_elements,
        tensor_element_bytes(x1)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_pdist_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (inputs.empty() || !inputs[0].isTensor()) {
        return {};
    }

    const at::Tensor& self = inputs[0].toTensor();
    if (!self.defined() || self.dim() != 2) {
        return {};
    }

    const std::uint64_t n = dimension_to_uint64(self.size(0));
    const std::uint64_t m = dimension_to_uint64(self.size(1));
    const std::uint64_t pairs = n >= 2 ? (checked_multiply(n, n - 1) / 2) : 0;
    const std::uint64_t flops = checked_multiply(checked_multiply(pairs, m), 3);
    const std::uint64_t output_bytes = checked_multiply(pairs, tensor_element_bytes(self));
    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
