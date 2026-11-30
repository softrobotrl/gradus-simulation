# GPU training container for the single leg (MJX + Brax PPO).  See single_leg_demo/MJX.md.
#
# Build once per code change; start it as often as you like with different
# settings, passed as environment variables (never built in):
#   EXPERIMENT      experiment name, e.g. aligned_leg/v5 (single_leg_demo/experiments)
#   SEED            0, 1, 2, ...
#   WANDB_API_KEY   secret; when set, the run logs to W&B project $WANDB_PROJECT (team gradus-rl)
#   RUN_TESTS=1     first run the MJX-vs-CPU agreement test (a few minutes)
#
# JAX's CUDA libraries come with the pip wheels, so a plain Python base is
# enough; the GPU driver comes from the host.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Versions as tested (JAX 0.10 hangs running MJX; brax 0.13 matches JAX 0.6.2).
# Torch is CPU-only: the CPU env uses it for tensors, training runs on JAX.  It is
# installed first, so tensordict / rsl-rl don't pull the multi-GB CUDA build of torch.
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir "jax[cuda12]==0.6.2" jaxlib==0.6.2 mujoco==3.14.0 mujoco-mjx==3.14.0 \
        brax==0.13.0 flax==0.11.2 optax==0.2.9 orbax-checkpoint==0.12.12 \
        numpy==2.4.6 ml_dtypes==0.6.0 scipy==1.17.1 PyYAML==6.0.3 wandb==0.31.2 \
        tensordict==0.10.0 rsl-rl-lib==5.5.1 imageio==2.38.1 pillow==11.3.0

WORKDIR /app
COPY . /app

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    EXPERIMENT=aligned_leg/smoke \
    SEED=0 \
    WANDB_PROJECT=single-leg \
    RUN_TESTS=0

CMD ["sh", "-c", "python -c 'import jax; print(\"JAX devices:\", jax.devices())' && \
     if [ \"$RUN_TESTS\" = 1 ]; then python -m unittest tests.test_mjx_env || exit 1; fi && \
     exec python -m single_leg_demo.train_mjx --experiment \"$EXPERIMENT\" --seed \"$SEED\" \
          ${WANDB_API_KEY:+--wandb \"$WANDB_PROJECT\"}"]
