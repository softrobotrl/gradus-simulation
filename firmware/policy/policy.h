/* Policy for the Gradus single leg: 120 inputs -> 4 servo actions.  See TEENSY.md. */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
#include "policy_params.h"

/* obs: POLICY_N_IN floats, the last POLICY_HISTORY frames oldest first (TEENSY.md).
   act: POLICY_N_OUT floats written, each clipped to [-1, 1]. */
void policy_act(const float *obs, float *act);

#ifdef __cplusplus
}
#endif
