# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ----- PARAMETERS -----
# WANDB_API_KEY, HF_TOKEN, EXP_NAME, NUM_ACTOR_NODES, NUM_SLURM_NODES (optional), REPO_LOCATION, CONTAINER_IMAGE_PATH, SLURM_ACCOUNT, SLURM_PARTITION

set -euo pipefail

required_env_vars=(
    EXP_NAME
    NUM_ACTOR_NODES
    REPO_LOCATION
    CONTAINER_IMAGE_PATH
    SLURM_ACCOUNT
    SLURM_PARTITION
)
for var_name in "${required_env_vars[@]}"; do
    if [ -z "${!var_name:-}" ]; then
        echo "Missing required environment variable: ${var_name}" >&2
        exit 1
    fi
done

NEMO_GYM_CONFIG_PATH="${NEMO_GYM_CONFIG_PATH:-examples/nemo_gym/grpo_workplace_assistant_nemotron_nano_v2_9b.yaml}"

if [ ! -f "${REPO_LOCATION}/${NEMO_GYM_CONFIG_PATH}" ]; then
    echo "NeMo Gym config not found: ${REPO_LOCATION}/${NEMO_GYM_CONFIG_PATH}" >&2
    exit 1
fi

# ray.sub needs to be launched from the NeMo-RL root directory
cd "$REPO_LOCATION"

# Construct the command
read -r -d '' COMMAND <<EOF
cd ${REPO_LOCATION}

HF_HOME=$PWD/.cache/ \
HF_TOKEN=${HF_TOKEN:-} \
WANDB_API_KEY=${WANDB_API_KEY:-} \
uv run python examples/nemo_gym/run_grpo_nemo_gym.py \
    --config ${NEMO_GYM_CONFIG_PATH} \
    ++cluster.num_nodes=$NUM_ACTOR_NODES \
    ++logger.wandb.name=$EXP_NAME \
    ++logger.log_dir=results/$EXP_NAME \
    ++checkpointing.checkpoint_dir=results/$EXP_NAME \
    $@
EOF

echo -e "Running command:\n$COMMAND"

mount=$(findmnt -n -o TARGET --target .)

FINAL_NUM_SLURM_NODES="${NUM_SLURM_NODES:-$NUM_ACTOR_NODES}"

COMMAND=$COMMAND \
CONTAINER=$CONTAINER_IMAGE_PATH \
MOUNTS=$mount:$mount \
sbatch \
    --nodes=$FINAL_NUM_SLURM_NODES \
    --account=$SLURM_ACCOUNT \
    --partition=$SLURM_PARTITION \
    --time=4:0:0 \
    --job-name=$EXP_NAME \
    --gres=gpu:8 \
    ray.sub
