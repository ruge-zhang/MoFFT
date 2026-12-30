#include "mofft.h"
#include <arm_sme.h>

/* Linux AArch64 private-ZA streaming entry wrappers using Arm ACLE so the
 * compiler manages AAPCS64 streaming transitions and lazy-save state. */
void mofft_execute_streaming_body_f32(const mofft_plan_f32 *plan,
                                      const mofft_complex_f32 *input,
                                      mofft_complex_f32 *output)
    __arm_streaming __arm_inout("za");
void mofft_execute_streaming_body_f64(const mofft_plan_f64 *plan,
                                      const mofft_complex_f64 *input,
                                      mofft_complex_f64 *output)
    __arm_streaming __arm_inout("za");

__attribute__((target("sme")))
__arm_new("za") __arm_locally_streaming
void mofft_streaming_entry_f32(const mofft_plan_f32 *plan,
                               const mofft_complex_f32 *input,
                               mofft_complex_f32 *output) {
  mofft_execute_streaming_body_f32(plan, input, output);
}

__attribute__((target("sme")))
__arm_new("za") __arm_locally_streaming
void mofft_streaming_entry_f64(const mofft_plan_f64 *plan,
                               const mofft_complex_f64 *input,
                               mofft_complex_f64 *output) {
  mofft_execute_streaming_body_f64(plan, input, output);
}
