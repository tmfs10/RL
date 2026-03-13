# On-policy Distillation

We provide an example on-policy distillation experiment using the [DeepScaler dataset](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).

> [!NOTE]
> Distillation currently supports the DTensor and vLLM generation backend. Megatron generation/training paths are not supported yet.

> [!NOTE]
> Distillation now supports teacher/student tokenizer mismatch via GOLD-style alignment (`distillation.tokenizer_alignment_mode=auto`, default).  
> By default this uses the KL mismatch path (`loss_fn.kl_type=forward` required).
> Set `loss_fn.use_uld_loss=true` to enable TRL GOLD ULD loss.

> [!NOTE]
> Self-distillation is available via `distillation.self_distillation=true`.
> In this mode, teacher logits are computed from the student model by conditioning on:
> `user("{prompt}\\n\\nGround truth solution:\\n{gold_solution}") + assistant(generated_response)`.
> The gold-solution field defaults to `extra_env_info["gold_solution"]` and can be changed with `distillation.gold_solution_key`.
> Optional auxiliary teacher loss can be enabled with `distillation.aux_weight>0`.
> This requires self-distillation and binary `total_reward` values (0/1): reward=1 pulls teacher/student logits together, reward=0 pushes them apart.
> GOLD ULD mode can also be enabled in self-distillation with `loss_fn.use_uld_loss=true`.

## On-policy Distillation Single Node

To run on-policy distillation on a single GPU using `Qwen/Qwen3-1.7B-Base` as the student and `Qwen/Qwen3-4B` as the teacher:

```sh
uv run python examples/run_distillation.py
```

Customize parameters with command-line overrides. For example:

```sh
uv run python examples/run_distillation.py \
  policy.model_name="Qwen/Qwen3-1.7B-Base" \
  teacher.model_name="Qwen/Qwen3-4B" \
  cluster.gpus_per_node=8
```

Run self-distillation (student-as-teacher) with:

```sh
uv run python examples/run_distillation.py \
  distillation.self_distillation=true \
  distillation.gold_solution_key="gold_solution"

# Enable auxiliary teacher loss in self-distillation (binary rewards only)
uv run python examples/run_distillation.py \
  distillation.self_distillation=true \
  distillation.aux_weight=0.1
```

Run TRL GOLD ULD distillation with tokenizer alignment using:

```sh
uv run python examples/run_distillation.py \
  distillation.tokenizer_alignment_mode=auto \
  loss_fn.use_uld_loss=true \
  loss_fn.use_extended_uld=true \
  loss_fn.uld_use_hybrid_loss=true \
  loss_fn.cross_entropy_weight=1.0 \
  loss_fn.distillation_weight=1.0
```

## On-policy Distillation Multi-node

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_distillation.py --config examples/configs/distillation_math.yaml cluster.num_nodes=2 cluster.gpus_per_node=8 checkpointing.checkpoint_dir='results/distill_2nodes' logger.wandb_enabled=True logger.wandb.name='distill-2nodes'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.
