/*
 * cortex_m_linear_fix.cpp — a fixed copy of ExecuTorch release/1.2's
 * backends/cortex_m/ops/op_quantized_linear.cpp, for Cortex-M4.
 *
 * The bug: the lowering pass (convert_to_cortex_m_pass.py) folds the bias
 * and the input zero point into one precomputed vector,
 *     kernel_sum[i] = input_offset * sum_j(w[i][j] + filter_offset) + bias[i],
 * passes it to the kernel as `kernel_sum`, and passes NO bias. The upstream
 * kernel hands kernel_sum to CMSIS-NN in ctx.buf. CMSIS-NN only reads
 * ctx.buf on Cortex-M55/M85 (the Helium build). On a Cortex-M4 (the DSP
 * build) arm_nn_vec_mat_mult_t_s8() ignores it, adds input_offset to every
 * input itself, and starts each accumulator from `bias` -- which is NULL.
 * So every int8 linear layer runs without its bias, and nothing reports an
 * error. Upstream tests run on a Cortex-M55 simulator, where it's correct.
 *
 * The fix: on the DSP build, pass kernel_sum as the bias and 0 as the
 * input offset. Then each accumulator is
 *     kernel_sum[i] + sum_j x[j] * (w[i][j] + filter_offset)
 *   = sum_j (x[j] + input_offset) * (w[i][j] + filter_offset) + bias[i],
 * exactly what the Helium build computes.
 *
 * It replaces the original the same way cortex_m_avgpool_fix.cpp does: this
 * file defines cortex_m::native::quantized_linear_out, so the linker never
 * pulls op_quantized_linear.cpp.obj out of libcortex_m_kernels.a.
 */

#include "cortex_m_ops_common.h"

extern "C" {
#include "arm_nnfunctions.h"
}

namespace cortex_m {
namespace native {
using KernelRuntimeContext = torch::executor::KernelRuntimeContext;

Tensor& quantized_linear_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const torch::executor::optional<Tensor>& bias,
    const torch::executor::optional<Tensor>& kernel_sum,
    const int64_t input_offset,
    const int64_t filter_offset,
    const int64_t output_offset,
    const Int64ArrayRef requantize_multipliers,
    const Int64ArrayRef requantize_shifts,
    const int64_t activation_max,
    const int64_t activation_min,
    Tensor& out) {
  const int8_t* input_data = input.const_data_ptr<int8_t>();
  const int8_t* weight_data = weights.const_data_ptr<int8_t>();
  const int32_t* bias_data =
      bias.has_value() ? bias.value().const_data_ptr<int32_t>() : nullptr;
  int32_t* kernel_sum_data =
      kernel_sum.has_value() ? kernel_sum.value().data_ptr<int32_t>() : nullptr;
  int8_t* output_data = out.mutable_data_ptr<int8_t>();

  cmsis_nn_context ctx;
  ctx.size = 0;
  ctx.buf = kernel_sum_data;

  cmsis_nn_fc_params fc_params;
  fc_params.input_offset = static_cast<int32_t>(input_offset);
  fc_params.filter_offset = static_cast<int32_t>(filter_offset);
  fc_params.output_offset = static_cast<int32_t>(output_offset);
  fc_params.activation.min = static_cast<int32_t>(activation_min);
  fc_params.activation.max = static_cast<int32_t>(activation_max);

#if !defined(ARM_MATH_MVEI)
  /* The fix: the DSP and pure-C builds read `bias`, not ctx.buf. */
  if (kernel_sum_data != nullptr) {
    if (bias_data != nullptr) {
      /* Not produced by release/1.2's lowering; refuse rather than guess. */
      ET_LOG(Error, "quantized_linear_out: both bias and kernel_sum given");
      context.fail(Error::NotSupported);
      return out;
    }
    bias_data = kernel_sum_data;
    fc_params.input_offset = 0;
  }
#endif

  cmsis_nn_per_tensor_quant_params per_tensor_quant_params;
  per_tensor_quant_params.multiplier =
      static_cast<int32_t>(requantize_multipliers.at(0));
  per_tensor_quant_params.shift = static_cast<int32_t>(requantize_shifts.at(0));

  auto in_feat = input.size(input.dim() - 1);
  auto out_feat = out.size(out.dim() - 1);
  int32_t batches = 1;
  for (size_t i = 0; i < input.dim() - 1; i++) {
    batches *= input.size(i);
  }
  cmsis_nn_dims input_dims = {batches, 1, 1, static_cast<int32_t>(in_feat)};
  cmsis_nn_dims filter_dims = {static_cast<int32_t>(in_feat), 1, 1, static_cast<int32_t>(out_feat)};
  cmsis_nn_dims bias_dims = {1, 1, 1, static_cast<int32_t>(out_feat)};
  cmsis_nn_dims output_dims = {batches, 1, 1, static_cast<int32_t>(out_feat)};

  arm_cmsis_nn_status status = arm_fully_connected_s8(
      &ctx, &fc_params, &per_tensor_quant_params,
      &input_dims, input_data,
      &filter_dims, weight_data,
      &bias_dims, bias_data,
      &output_dims, output_data);

  if (status != ARM_CMSIS_NN_SUCCESS) {
    ET_LOG(Error, "quantized_linear_out: CMSIS-NN failed with status [%d]", status);
    context.fail(Error::Internal);
  }
  return out;
}

} // namespace native
} // namespace cortex_m
