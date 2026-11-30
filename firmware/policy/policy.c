/* Runs the exported MLP exactly as training did: normalize with the training
   statistics, clip to +-POLICY_OBS_CLIP, then Linear-ELU-Linear-ELU-Linear. */
#include <math.h>
#include "policy.h"

static void dense(const float *w, const float *b, const float *x, float *y, int n_in, int n_out, int elu) {
    for (int o = 0; o < n_out; o++) {
        const float *row = w + (long)o * n_in;
        float s = b[o];
        for (int i = 0; i < n_in; i++) s += row[i] * x[i];
        y[o] = (elu && s < 0.0f) ? expm1f(s) : s;
    }
}

void policy_act(const float *obs, float *act) {
    static float x[POLICY_N_IN], h1[POLICY_N_HIDDEN], h2[POLICY_N_HIDDEN];
    for (int i = 0; i < POLICY_N_IN; i++) {
        float v = (obs[i] - POLICY_OBS_MEAN[i]) / (POLICY_OBS_STD[i] + POLICY_OBS_EPS);
        x[i] = v > POLICY_OBS_CLIP ? POLICY_OBS_CLIP : (v < -POLICY_OBS_CLIP ? -POLICY_OBS_CLIP : v);
    }
    dense(POLICY_W0, POLICY_B0, x, h1, POLICY_N_IN, POLICY_N_HIDDEN, 1);
    dense(POLICY_W1, POLICY_B1, h1, h2, POLICY_N_HIDDEN, POLICY_N_HIDDEN, 1);
    dense(POLICY_W2, POLICY_B2, h2, act, POLICY_N_HIDDEN, POLICY_N_OUT, 0);
    for (int o = 0; o < POLICY_N_OUT; o++) act[o] = act[o] > 1.0f ? 1.0f : (act[o] < -1.0f ? -1.0f : act[o]);
}
