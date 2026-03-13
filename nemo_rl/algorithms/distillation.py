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
# See the License for the specific language governing permissions and limitations.
# limitations under the License.
import os
import warnings
from pathlib import Path
from typing import Any, NotRequired, Optional, TypedDict, TypeVar, cast

import numpy as np
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoConfig, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_rl.algorithms.grpo import _should_use_async_rollouts, refit_policy_generation
from nemo_rl.algorithms.loss_functions import (
    DistillationLossConfig,
    DistillationLossDataDict,
    DistillationLossFn,
)
from nemo_rl.algorithms.tokenizer_alignment import TokenizerAlignment
from nemo_rl.algorithms.utils import get_tokenizer, set_seed
from nemo_rl.data import DataConfig
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.datasets import AllTaskProcessedDataset
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.llm_message_utils import (
    batched_message_log_to_flat_message,
    get_keys_from_message_log,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import (
    ClusterConfig,
    RayVirtualCluster,
)
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.experience.rollouts import (
    run_async_multi_turn_rollout,
    run_multi_turn_rollout,
)
from nemo_rl.models.generation.interfaces import (
    GenerationInterface,
)
from nemo_rl.models.generation.vllm import VllmConfig, VllmGeneration
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.interfaces import ColocatablePolicyInterface
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.utils.checkpoint import CheckpointingConfig, CheckpointManager
from nemo_rl.utils.logger import (
    Logger,
    LoggerConfig,
    print_message_log_samples,
)
from nemo_rl.utils.nsys import maybe_gpu_profile_step
from nemo_rl.utils.timer import TimeoutChecker, Timer

# ===============================================================================
# Configuration
# ===============================================================================
TokenizerType = TypeVar("TokenizerType", bound=PreTrainedTokenizerBase)


class DistillationConfig(TypedDict):
    # Training configuration
    num_prompts_per_step: int
    num_generations_per_prompt: int
    max_rollout_turns: int  # for multi-turn rollouts. Math Environments just have 1 turn (answering the question)
    max_num_steps: int  # maximum number of steps to train for
    max_num_epochs: int  # maximum number of epochs to train for
    val_batch_size: int
    val_period: int
    val_at_start: bool
    # Whether to run validation on the last training step. Setting this to True ensures the
    # final checkpoint has validation metrics, which is required for get_best_checkpoint_path().
    val_at_end: bool
    max_val_samples: int
    topk_logits_k: int
    seed: int
    self_distillation: NotRequired[bool]
    gold_solution_key: NotRequired[str]
    tokenizer_alignment_mode: NotRequired[str]
    tokenizer_alignment_unmatched_floor_logprob: NotRequired[float]
    aux_weight: NotRequired[float]
    _tokenizer_alignment_enabled: NotRequired[bool]


class DistillationSaveState(TypedDict):
    total_steps: int  # Track total number of steps across all epochs
    current_epoch: int  # Track current epoch
    current_step: int  # Track step within current epoch
    val_reward: NotRequired[
        float
    ]  # Can be any metric. Setted to 'accuracy' by default in validation.
    consumed_samples: int
    total_valid_tokens: int  # Track total number of non-padding tokens during training


def _default_distillation_save_state() -> DistillationSaveState:
    return {
        "current_epoch": 0,
        "current_step": 0,
        "total_steps": 0,
        "val_reward": -99999999.0,  # Aligned with GRPO
        "consumed_samples": 0,
        "total_valid_tokens": 0,
    }


class MasterConfig(TypedDict):
    """Main configuration structure."""

    policy: PolicyConfig  # Student model configuration
    teacher: PolicyConfig  # Teacher model configuration
    loss_fn: DistillationLossConfig  # Loss function configuration
    env: dict[str, Any]  # Environment configuration
    data: DataConfig  # Data configuration
    distillation: DistillationConfig  # Distillation configuration
    logger: LoggerConfig  # Logger configuration
    cluster: ClusterConfig  # Cluster configuration
    checkpointing: CheckpointingConfig  # Checkpointing configuration


# ===============================================================================
# Setup & Initialization
# ===============================================================================
def check_vocab_equality(
    tokenizer: TokenizerType, student_model_name: str, teacher_model_name: str
) -> None:
    """Check if the vocab of the tokenizer (student) and the teacher tokenizer are equal."""
    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)

    skip_hint = "Set NRL_SKIP_DISTILLATION_TOKENIZER_CHECK=true to skip this check."

    # 1) Exact token->id mapping equality
    vocab_a = tokenizer.get_vocab()
    vocab_b = teacher_tokenizer.get_vocab()
    assert vocab_a == vocab_b, (
        f"Token->ID mapping differs between student and teacher. {skip_hint}"
    )

    # 2) Size consistency (sanity checks)
    assert len(tokenizer) == len(teacher_tokenizer), (
        f"Effective vocab sizes differ between student and teacher. {skip_hint}"
    )

    # 3) Chech model.config.vocab_size to guarantee the last dimension of the logits is the same
    student_config = AutoConfig.from_pretrained(student_model_name)
    teacher_config = AutoConfig.from_pretrained(teacher_model_name)
    assert student_config.vocab_size == teacher_config.vocab_size, (
        f"Model config vocab sizes differ between student and teacher. {skip_hint}"
    )


def _tokenizers_have_same_vocab(
    student_tokenizer: TokenizerType, teacher_tokenizer: TokenizerType
) -> bool:
    return (student_tokenizer.get_vocab() == teacher_tokenizer.get_vocab()) and (
        len(student_tokenizer) == len(teacher_tokenizer)
    )


def _get_teacher_tokenizer_from_config(
    teacher_config: PolicyConfig,
) -> TokenizerType:
    tokenizer_cfg = teacher_config.get(
        "tokenizer", {"name": teacher_config["model_name"]}
    )
    return cast(TokenizerType, get_tokenizer(tokenizer_cfg))


def _retokenize_message_logs_for_teacher(
    message_log_batch: list[list[dict[str, Any]]],
    student_tokenizer: TokenizerType,
    teacher_tokenizer: TokenizerType,
    teacher_make_sequence_length_divisible_by: int,
) -> BatchedDataDict[DatumSpec]:
    """Build a teacher-space training batch from the current message logs."""
    teacher_message_logs: list[list[dict[str, Any]]] = []
    for message_log in message_log_batch:
        teacher_message_log: list[dict[str, Any]] = []
        for message in message_log:
            source_token_ids = cast(torch.Tensor, message["token_ids"])
            token_text = student_tokenizer.decode(
                source_token_ids.tolist(),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            teacher_token_ids = teacher_tokenizer(
                token_text,
                return_tensors="pt",
                add_special_tokens=False,
            )["input_ids"][0]

            new_message = {
                "role": message.get("role", "assistant"),
                "content": message.get("content", ""),
                "token_ids": teacher_token_ids.to(torch.int64),
            }
            teacher_message_log.append(new_message)
        teacher_message_logs.append(teacher_message_log)

    teacher_flat_messages, teacher_input_lengths = batched_message_log_to_flat_message(
        teacher_message_logs,
        pad_value_dict={"token_ids": teacher_tokenizer.pad_token_id},
        make_sequence_length_divisible_by=teacher_make_sequence_length_divisible_by,
    )
    teacher_train_data: BatchedDataDict[DatumSpec] = BatchedDataDict(
        {
            "input_ids": teacher_flat_messages["token_ids"],
            "input_lengths": teacher_input_lengths,
        }
    )
    teacher_train_data.update(
        teacher_flat_messages.get_multimodal_dict(as_tensors=False)
    )
    teacher_train_data.to("cpu")
    return teacher_train_data


def _is_generated_assistant_message(message: dict[str, Any]) -> bool:
    return message.get("role") == "assistant" and "generation_logprobs" in message


def _extract_gold_solution(
    extra_env_info: Any, gold_solution_key: str, sample_idx: int
) -> str:
    if not isinstance(extra_env_info, dict):
        raise ValueError(
            f"Sample {sample_idx} has invalid extra_env_info={type(extra_env_info)}. "
            "Expected a dict so self-distillation can read the gold solution."
        )
    if gold_solution_key not in extra_env_info:
        raise ValueError(
            f"Sample {sample_idx} is missing required key '{gold_solution_key}' in extra_env_info. "
            "Set distillation.gold_solution_key to the correct field name or add this key in data processing."
        )
    gold_solution = str(extra_env_info[gold_solution_key]).strip()
    if len(gold_solution) == 0:
        raise ValueError(
            f"Sample {sample_idx} has empty gold solution for key '{gold_solution_key}'."
        )
    return gold_solution


def _build_self_distillation_teacher_batch(
    message_logs: list[list[dict[str, Any]]],
    extra_env_infos: list[Any],
    tokenizer: TokenizerType,
    make_sequence_length_divisible_by: int,
    gold_solution_key: str,
) -> tuple[BatchedDataDict[DatumSpec], torch.Tensor]:
    """Build student-as-teacher batch for self-distillation.

    For each sample, this creates a user prompt:
      "{x}\\n\\nGround truth solution:\\n{g}"
    and appends the generated assistant response token IDs unchanged.
    """
    self_message_logs: list[list[dict[str, Any]]] = []

    for sample_idx, message_log in enumerate(message_logs):
        generated_messages: list[dict[str, Any]] = [
            message for message in message_log if _is_generated_assistant_message(message)
        ]
        if len(generated_messages) == 0:
            raise ValueError(
                f"Sample {sample_idx} has no generated assistant response. "
                "Self-distillation expects at least one generated assistant message."
            )
        if len(generated_messages) > 1:
            raise ValueError(
                f"Sample {sample_idx} has {len(generated_messages)} generated assistant responses. "
                "Self-distillation currently supports exactly one generated assistant response per sample."
            )

        first_generated_idx = next(
            i for i, message in enumerate(message_log) if _is_generated_assistant_message(message)
        )
        prompt_prefix = message_log[:first_generated_idx]
        user_prompt_chunks: list[str] = []
        system_messages: list[dict[str, str]] = []
        for message in prompt_prefix:
            role = message.get("role")
            content = message.get("content", "")
            if not isinstance(content, str):
                raise ValueError(
                    f"Sample {sample_idx} has non-string prompt content for role={role}. "
                    "Self-distillation currently supports text-only prompts."
                )
            if role == "system":
                system_messages.append({"role": "system", "content": content})
            elif role == "user":
                user_prompt_chunks.append(content)

        if len(user_prompt_chunks) == 0:
            raise ValueError(
                f"Sample {sample_idx} has no user prompt content before generated response."
            )

        prompt_text = "\n".join(user_prompt_chunks)
        gold_solution = _extract_gold_solution(
            extra_env_infos[sample_idx], gold_solution_key, sample_idx
        )
        conditioned_user_prompt = (
            f"{prompt_text}\n\nGround truth solution:\n{gold_solution}"
        )

        prompt_messages_for_template: list[dict[str, str]] = [
            *system_messages,
            {"role": "user", "content": conditioned_user_prompt},
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            prompt_messages_for_template,
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        prompt_token_ids = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0].to(torch.int64)

        generated_message = generated_messages[0]
        generated_content = generated_message.get("content", "")
        if not isinstance(generated_content, str):
            raise ValueError(
                f"Sample {sample_idx} has non-string generated assistant content. "
                "Self-distillation currently supports text-only responses."
            )
        generated_token_ids = cast(torch.Tensor, generated_message["token_ids"]).to(
            torch.int64
        )

        self_message_logs.append(
            [
                {
                    "role": "user",
                    "content": conditioned_user_prompt,
                    "token_ids": prompt_token_ids,
                    "token_loss_mask": torch.zeros_like(prompt_token_ids),
                },
                {
                    "role": "assistant",
                    "content": generated_content,
                    "token_ids": generated_token_ids,
                    "token_loss_mask": torch.ones_like(generated_token_ids),
                },
            ]
        )

    self_flat_messages, self_input_lengths = batched_message_log_to_flat_message(
        self_message_logs,
        pad_value_dict={"token_ids": tokenizer.pad_token_id},
        make_sequence_length_divisible_by=make_sequence_length_divisible_by,
    )
    self_teacher_train_data: BatchedDataDict[DatumSpec] = BatchedDataDict(
        {
            "input_ids": self_flat_messages["token_ids"],
            "input_lengths": self_input_lengths,
        }
    )
    self_teacher_train_data.update(
        self_flat_messages.get_multimodal_dict(as_tensors=False)
    )
    self_teacher_train_data.to("cpu")

    self_teacher_token_mask = cast(torch.Tensor, self_flat_messages["token_loss_mask"])
    return self_teacher_train_data, self_teacher_token_mask


def _align_self_teacher_topk_to_train_mask(
    teacher_topk_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    self_teacher_token_mask: torch.Tensor,
    train_token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map self-distillation top-k rows onto student train-data token positions."""
    assert teacher_topk_logits.shape == teacher_topk_indices.shape, (
        "teacher_topk_logits and teacher_topk_indices must have matching shapes"
    )
    batch_size, _, topk_k = teacher_topk_logits.shape
    train_seq_len = train_token_mask.shape[1]
    aligned_logits = torch.zeros(
        (batch_size, train_seq_len, topk_k),
        dtype=teacher_topk_logits.dtype,
        device=teacher_topk_logits.device,
    )
    aligned_indices = torch.zeros(
        (batch_size, train_seq_len, topk_k),
        dtype=teacher_topk_indices.dtype,
        device=teacher_topk_indices.device,
    )

    teacher_next_token_logits = teacher_topk_logits[:, :-1, :]
    teacher_next_token_indices = teacher_topk_indices[:, :-1, :]
    self_mask_next = self_teacher_token_mask[:, 1:]
    train_mask_next = train_token_mask[:, 1:]

    for sample_idx in range(batch_size):
        src_positions = torch.where(self_mask_next[sample_idx] > 0)[0]
        dst_positions = torch.where(train_mask_next[sample_idx] > 0)[0]
        if src_positions.numel() == 0:
            raise ValueError(
                f"Sample {sample_idx} has no generated tokens in self-distillation teacher input."
            )
        if src_positions.numel() != dst_positions.numel():
            raise ValueError(
                f"Generated-token count mismatch for sample {sample_idx}: "
                f"self-teacher count={src_positions.numel()} vs train-data count={dst_positions.numel()}."
            )

        src_positions_dev = src_positions.to(device=teacher_next_token_logits.device)
        dst_positions_dev = dst_positions.to(device=aligned_logits.device)
        aligned_logits[sample_idx, dst_positions_dev, :] = teacher_next_token_logits[
            sample_idx
        ].index_select(0, src_positions_dev)
        aligned_indices[sample_idx, dst_positions_dev, :] = teacher_next_token_indices[
            sample_idx
        ].index_select(0, src_positions_dev)

    return aligned_logits, aligned_indices


def _pad_sequence_tensor_to_length(
    tensor: torch.Tensor,
    target_seq_len: int,
    pad_value: int | float = 0,
) -> torch.Tensor:
    """Right-pad a tensor on sequence dimension 1 to target_seq_len."""
    if tensor.ndim < 2:
        raise ValueError(
            f"Expected tensor with rank >= 2 for sequence padding, got shape {tuple(tensor.shape)}."
        )
    current_seq_len = int(tensor.shape[1])
    if current_seq_len > target_seq_len:
        raise ValueError(
            f"Cannot pad tensor from seq_len={current_seq_len} down to target_seq_len={target_seq_len}."
        )
    if current_seq_len == target_seq_len:
        return tensor

    pad_shape = list(tensor.shape)
    pad_shape[1] = target_seq_len - current_seq_len
    pad_tensor = torch.full(
        pad_shape,
        pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, pad_tensor], dim=1)


def setup(
    master_config: MasterConfig,
    tokenizer: TokenizerType,
    train_dataset: AllTaskProcessedDataset,
    val_dataset: Optional[AllTaskProcessedDataset],
) -> tuple[
    ColocatablePolicyInterface,  # student_policy
    Optional[ColocatablePolicyInterface],  # teacher_policy
    Optional[GenerationInterface],  # student_generation
    StatefulDataLoader,
    Optional[StatefulDataLoader],
    DistillationLossFn,
    Logger,
    CheckpointManager,
    DistillationSaveState,
    MasterConfig,
]:
    """Main entry point for distillation algorithm.

    Returns:
        tuple of student_policy, teacher_policy, student_generation,
        train_dataloader, val_dataloader,
        loss_fn, logger, checkpointer, distillation_save_state, master_config
    """
    # Extract configuration
    policy_config = master_config["policy"]
    teacher_config = master_config["teacher"]
    generation_config = master_config["policy"]["generation"]
    loss_config = cast(DistillationLossConfig, dict(master_config["loss_fn"]))
    distillation_config = master_config["distillation"]
    self_distillation = distillation_config.get("self_distillation", False)
    aux_weight = float(distillation_config.get("aux_weight", 0.0))
    data_config = master_config["data"]
    logger_config = master_config["logger"]
    cluster_config = master_config["cluster"]

    assert generation_config is not None, (
        "A generation config in the PolicyConfig is required for distillation"
    )
    if aux_weight < 0:
        raise ValueError("distillation.aux_weight must be >= 0.")
    if aux_weight > 0 and not self_distillation:
        raise ValueError(
            "distillation.aux_weight>0 requires distillation.self_distillation=true."
        )
    loss_fn_aux_weight = float(getattr(loss_fn, "aux_teacher_loss_weight", 0.0))
    if aux_weight > 0 and loss_fn_aux_weight <= 0:
        raise ValueError(
            "distillation.aux_weight>0 requires loss_fn.aux_teacher_loss_weight>0. "
            "Use setup(...) or pass a DistillationLossFn configured with aux_teacher_loss_weight."
        )

    # Disallow SP + packing for dtensor path
    cfgs_to_check = [(policy_config, "student")]
    if not self_distillation:
        cfgs_to_check.append((teacher_config, "teacher"))
    for cfg, who in cfgs_to_check:
        # DTensor sequence parallel is supported; ensure CP and SP are not enabled together
        # This incompatibility is enforced in DTensor workers during initialization.
        # Additionally, SP may not be compatible with sequence packing for some models.
        # Refer to https://github.com/NVIDIA-NeMo/RL/issues/1178 for more details.
        # Therefore, we disable SP + packing for distillation.
        dtensor_enabled = cfg["dtensor_cfg"]["enabled"]
        sequence_packing_enabled = (
            "sequence_packing" in cfg and cfg["sequence_packing"]["enabled"]
        )
        sequence_parallel_enabled = (
            "sequence_parallel" in cfg["dtensor_cfg"]
            and cfg["dtensor_cfg"]["sequence_parallel"]
        )

        if dtensor_enabled and sequence_packing_enabled and sequence_parallel_enabled:
            raise AssertionError(
                f"Distillation does not support DTensor sequence parallel + sequence packing ({who} policy). "
                "Please refer to https://github.com/NVIDIA-NeMo/RL/issues/1178 for more details."
            )

    # Set random seed
    set_seed(distillation_config["seed"])

    # ==========================
    #         Logger
    # ==========================
    logger = Logger(logger_config)
    logger.log_hyperparams(master_config)

    # ==========================
    #      Checkpointing
    # ==========================
    checkpointer = CheckpointManager(master_config["checkpointing"])
    last_checkpoint_path = checkpointer.get_latest_checkpoint_path()
    distillation_save_state: Optional[DistillationSaveState] = cast(
        Optional[DistillationSaveState],
        checkpointer.load_training_info(last_checkpoint_path),
    )
    if distillation_save_state is None:
        distillation_save_state = _default_distillation_save_state()

    # ==========================
    #           Data
    # ==========================
    dataloader = StatefulDataLoader(
        train_dataset,
        batch_size=distillation_config["num_prompts_per_step"],
        shuffle=data_config["shuffle"],
        collate_fn=rl_collate_fn,
        drop_last=True,
    )

    if last_checkpoint_path:
        dataloader_state_dict = torch.load(
            os.path.join(last_checkpoint_path, "train_dataloader.pt")
        )
        dataloader.load_state_dict(dataloader_state_dict)

    print(
        f"  ✓ Training dataloader loaded with {len(train_dataset)} samples", flush=True
    )

    # Load validation dataset if provided
    val_dataloader: Optional[StatefulDataLoader] = None
    # If validation is enabled, load the validation dataloader
    if (
        distillation_config["val_period"] > 0
        or distillation_config["val_at_start"]
        or distillation_config["val_at_end"]
    ):
        assert val_dataset is not None, (
            "Validation dataset is required if validation is enabled"
        )
        val_dataloader = StatefulDataLoader(
            val_dataset,
            batch_size=distillation_config["val_batch_size"],
            shuffle=False,
            collate_fn=rl_collate_fn,
        )
        print(
            f"  ✓ Validation dataloader loaded with {len(val_dataset)} samples",
            flush=True,
        )

    # ==========================
    #          Cluster
    # ==========================
    print("\n▶ Setting up compute cluster...", flush=True)
    colocated_inference = generation_config["colocated"]["enabled"]

    if colocated_inference:
        cluster = RayVirtualCluster(
            name="distillation_cluster",
            bundle_ct_per_node_list=[cluster_config["gpus_per_node"]]
            * cluster_config["num_nodes"],
            use_gpus=True,
            num_gpus_per_node=cluster_config["gpus_per_node"],
            max_colocated_worker_groups=1
            if generation_config["backend"] == "megatron"
            else 3,
        )
        train_cluster = cluster
        inference_cluster = cluster
        print(
            f"  ✓ Ray cluster initialized with {cluster_config['num_nodes']} nodes",
            flush=True,
        )
    else:
        assert generation_config["backend"] != "megatron", (
            "Non-colocated inference is not supported for Megatron generation backends. "
            "Please use vLLM backend for generation."
        )

        # train resources will be updated through overall and inference resources below
        train_gpus_per_node = cluster_config["gpus_per_node"]
        train_nodes = cluster_config["num_nodes"]

        inference_resources = generation_config["colocated"]["resources"]
        inference_gpus_per_node = inference_resources["gpus_per_node"]
        inference_nodes = inference_resources["num_nodes"]

        # validate and configure resources
        if cluster_config["num_nodes"] == 1:
            assert (
                inference_gpus_per_node is not None and inference_gpus_per_node > 0
            ), (
                "policy.generation.colocated.resources.gpus_per_node must be explicitly set to a value > 0 "
                "when cluster.num_nodes = 1 and inference is non-colocated, "
                f"but got {inference_gpus_per_node}."
            )
            assert inference_nodes is None or inference_nodes == 1, (
                "policy.generation.colocated.resources.num_nodes must be 1 or set to null "
                "when cluster.num_nodes = 1 and inference is non-colocated, "
                f"but got {inference_nodes}."
            )
            inference_nodes = 1
            train_gpus_per_node -= inference_gpus_per_node
        else:
            assert inference_nodes > 0, (
                "policy.generation.colocated.resources.num_nodes must be > 0 "
                "when cluster.num_nodes > 1 and inference is non-colocated, "
                f"but got {inference_nodes}."
            )
            assert (
                inference_gpus_per_node is not None
                and inference_gpus_per_node == cluster_config["gpus_per_node"]
            ), (
                "policy.generation.colocated.resources.gpus_per_node must be explicitly set and equal to cluster.gpus_per_node "
                "when cluster.num_nodes > 1 and inference is non-colocated, "
                f"but got inference_gpus_per_node={inference_gpus_per_node}, cluster.gpus_per_node={cluster_config['gpus_per_node']}."
            )
            train_nodes -= inference_nodes

        # create clusters
        train_cluster = RayVirtualCluster(
            name="distillation_train_cluster",
            bundle_ct_per_node_list=[train_gpus_per_node] * train_nodes,
            use_gpus=True,
            num_gpus_per_node=train_gpus_per_node,
            max_colocated_worker_groups=3,
        )
        inference_cluster = RayVirtualCluster(
            name="distillation_inference_cluster",
            bundle_ct_per_node_list=[inference_gpus_per_node] * inference_nodes,
            use_gpus=True,
            num_gpus_per_node=inference_gpus_per_node,
            max_colocated_worker_groups=3,
        )
        print(
            f"  ✓ Separate clusters created: train={train_nodes}x{train_gpus_per_node}GPUs, inference={inference_nodes}x{inference_gpus_per_node}GPUs",
            flush=True,
        )

    # ==========================
    #      Teacher Policy
    # ==========================
    print("\n▶ Setting up teacher policy...", flush=True)
    # Checkpoint paths
    weights_path = None
    optimizer_path = None

    tokenizer_alignment_mode = distillation_config.get("tokenizer_alignment_mode", "auto")
    if tokenizer_alignment_mode not in {"auto", "legacy"}:
        raise ValueError(
            f"Unknown tokenizer alignment mode: {tokenizer_alignment_mode}. "
            "Expected one of ['auto', 'legacy']."
        )

    teacher_policy: Optional[ColocatablePolicyInterface] = None
    teacher_tokenizer: TokenizerType = tokenizer
    use_tokenizer_alignment = False

    if self_distillation:
        print(
            "  ✓ Self-distillation enabled. Teacher logits will be computed with the student model.",
            flush=True,
        )
    else:
        skip_tokenizer_check = bool(
            os.getenv("NRL_SKIP_DISTILLATION_TOKENIZER_CHECK", False)
        )
        if skip_tokenizer_check:
            print(
                "  ⚠️ Skipping distillation tokenizer check due to "
                "NRL_SKIP_DISTILLATION_TOKENIZER_CHECK.",
                flush=True,
            )
        else:
            teacher_tokenizer = _get_teacher_tokenizer_from_config(teacher_config)
            if tokenizer_alignment_mode == "legacy":
                check_vocab_equality(
                    tokenizer, policy_config["model_name"], teacher_config["model_name"]
                )
            else:
                if _tokenizers_have_same_vocab(tokenizer, teacher_tokenizer):
                    check_vocab_equality(
                        tokenizer,
                        policy_config["model_name"],
                        teacher_config["model_name"],
                    )
                else:
                    use_tokenizer_alignment = True
                    print(
                        "  ✓ Detected tokenizer mismatch. Enabling GOLD-style "
                        "distillation alignment.",
                        flush=True,
                    )

        if "megatron_cfg" in teacher_config and teacher_config["megatron_cfg"]["enabled"]:
            ## NOTE: this is equal to the total number of scheduler steps
            total_train_iters = min(
                distillation_config["max_num_steps"],
                distillation_config["max_num_epochs"] * len(dataloader),
            )
            teacher_config["megatron_cfg"]["train_iters"] = total_train_iters

        teacher_policy = Policy(
            name_prefix="teacher",
            cluster=train_cluster,
            config=teacher_config,
            tokenizer=teacher_tokenizer,
            weights_path=weights_path,
            optimizer_path=optimizer_path,
            init_optimizer=False,
            init_reference_model=False,
        )
        teacher_policy.offload_after_refit()

    distillation_config["_tokenizer_alignment_enabled"] = use_tokenizer_alignment
    use_uld_loss = bool(loss_config.get("use_uld_loss", False))
    if use_tokenizer_alignment and not use_uld_loss:
        assert loss_config["kl_type"] == "forward", (
            "Tokenizer-mismatch distillation currently supports forward KL only. "
            "Please set loss_fn.kl_type=forward."
        )
    loss_config["use_gold_hybrid"] = use_tokenizer_alignment and (not use_uld_loss)
    if use_tokenizer_alignment and (not use_uld_loss):
        loss_config["unmatched_floor_logprob"] = distillation_config.get(
            "tokenizer_alignment_unmatched_floor_logprob", -100.0
        )
    loss_config["aux_teacher_loss_weight"] = aux_weight

    # ==========================
    #    Student Generation Interface
    # ==========================
    backend = generation_config["backend"]
    generation_config["model_name"] = policy_config["model_name"]  # Needed for vLLM

    if backend == "megatron":
        student_generation = None
    elif backend == "vllm":
        generation_config = cast(VllmConfig, generation_config)
        if "vllm_cfg" in generation_config:
            ## make vllm hf overrides match the training policy
            generation_config["vllm_cfg"]["hf_overrides"] = policy_config.get(
                "hf_config_overrides", {}
            )
        student_generation = VllmGeneration(
            cluster=inference_cluster, config=generation_config
        )
        student_generation.finish_generation()
        print(
            f"  ✓ Using vLLM backend for generation with {policy_config['model_name']}",
            flush=True,
        )

    # ==========================
    #      Student Policy
    # ==========================
    print("\n▶ Setting up student policy...", flush=True)

    # Checkpoint paths
    if last_checkpoint_path:
        weights_path = Path(last_checkpoint_path) / "policy" / "weights"
        optimizer_path = Path(last_checkpoint_path) / "policy" / "optimizer"
    else:
        weights_path = None
        optimizer_path = None

    if "megatron_cfg" in policy_config and policy_config["megatron_cfg"]["enabled"]:
        ## NOTE: this is equal to the total number of scheduler steps
        total_train_iters = min(
            distillation_config["max_num_steps"],
            distillation_config["max_num_epochs"] * len(dataloader),
        )
        policy_config["megatron_cfg"]["train_iters"] = total_train_iters

    student_policy = Policy(
        name_prefix="student",
        cluster=train_cluster,
        config=policy_config,
        tokenizer=tokenizer,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        init_reference_model=False,
    )

    if student_generation is not None:
        state_dict_info = student_policy.prepare_refit_info()
        student_generation.prepare_refit_info(state_dict_info)

    # if it is not colocated inference, initialize collective communication for update weights
    if not colocated_inference:
        ip, port = train_cluster.get_master_address_and_port()
        print(f"Using ip: {ip}, port: {port} for collective communication", flush=True)
        train_world_size = train_cluster.world_size()
        # inference cluster + head node of the train cluster
        world_size = train_world_size + inference_nodes * inference_gpus_per_node
        # init collective
        futures_train = student_policy.init_collective(
            ip, port, world_size, train_world_size=train_world_size
        )
        futures_inference = student_generation.init_collective(
            ip, port, world_size, train_world_size=train_world_size
        )  # type: ignore
        # wait for all futures to complete
        ray.get(futures_train + futures_inference)

    loss_fn = DistillationLossFn(loss_config)

    print("\n" + "=" * 60)
    print(" " * 18 + "SETUP COMPLETE")
    print("=" * 60 + "\n", flush=True)

    return (
        student_policy,
        teacher_policy,
        student_generation,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        distillation_save_state,
        master_config,
    )


# ===============================================================================
# Training & Validation
# ===============================================================================


def distillation_train(
    student_policy: ColocatablePolicyInterface,
    teacher_policy: Optional[ColocatablePolicyInterface],
    student_generation: Optional[GenerationInterface],
    dataloader: StatefulDataLoader,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer: TokenizerType,
    loss_fn: DistillationLossFn,
    task_to_env: dict[str, EnvironmentInterface],
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    logger: Logger,
    checkpointer: CheckpointManager,
    distillation_save_state: DistillationSaveState,
    master_config: MasterConfig,
) -> None:
    """Run Distillation training algorithm."""
    timer = Timer()
    timeout = TimeoutChecker(
        timeout=master_config["checkpointing"]["checkpoint_must_save_by"],
        fit_last_save_time=True,
    )
    timeout.start_iterations()

    NEED_REFIT = True
    # If student_generation is None, use the student_policy as the generation interface (megatron framework backend)
    if student_generation is None:
        student_generation = student_policy  # type: ignore
        NEED_REFIT = False
    POLICY_GENERATION_STALE = True  # tracks if generation needs a refit before running
    assert student_generation is not None  # for mypy type check

    # common config/state items
    current_epoch = distillation_save_state["current_epoch"]  # current epoch
    current_step = distillation_save_state[
        "current_step"
    ]  # current step within current epoch
    total_steps = distillation_save_state[
        "total_steps"
    ]  # total number of steps across all epochs
    consumed_samples = distillation_save_state["consumed_samples"]
    total_valid_tokens = distillation_save_state["total_valid_tokens"]
    val_period = master_config["distillation"]["val_period"]
    val_at_start = master_config["distillation"]["val_at_start"]
    val_at_end = master_config["distillation"]["val_at_end"]
    colocated_inference = master_config["policy"]["generation"]["colocated"]["enabled"]
    max_epochs = master_config["distillation"][
        "max_num_epochs"
    ]  # max number of epochs to train for
    max_steps = master_config["distillation"][
        "max_num_steps"
    ]  # max number of steps to train for
    use_tokenizer_alignment = master_config["distillation"].get(
        "_tokenizer_alignment_enabled", False
    )
    use_uld_loss = master_config["loss_fn"].get("use_uld_loss", False)
    self_distillation = master_config["distillation"].get("self_distillation", False)
    aux_weight = float(master_config["distillation"].get("aux_weight", 0.0))
    gold_solution_key = master_config["distillation"].get(
        "gold_solution_key", "gold_solution"
    )
    if aux_weight < 0:
        raise ValueError("distillation.aux_weight must be >= 0.")
    if aux_weight > 0 and not self_distillation:
        raise ValueError(
            "distillation.aux_weight>0 requires distillation.self_distillation=true."
        )
    teacher_tokenizer: Optional[TokenizerType] = None
    tokenizer_alignment: Optional[TokenizerAlignment] = None
    if use_tokenizer_alignment:
        if self_distillation:
            raise AssertionError(
                "Tokenizer alignment cannot be enabled together with self-distillation."
            )
        teacher_tokenizer = _get_teacher_tokenizer_from_config(master_config["teacher"])
        tokenizer_alignment = TokenizerAlignment(
            student_tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
        )
        print("▶ Tokenizer alignment enabled for teacher top-k projection.", flush=True)

    # Run validation at the start if configured
    if val_at_start and total_steps == 0:
        print("\n🔍 Running initial validation...", flush=True)
        if NEED_REFIT and POLICY_GENERATION_STALE:
            refit_policy_generation(
                student_policy, student_generation, colocated_inference
            )
            POLICY_GENERATION_STALE = False
        else:
            student_generation.prepare_for_generation()
        val_metrics, validation_timings = validate(
            student_generation,
            val_dataloader,
            tokenizer,
            val_task_to_env,
            step=total_steps,
            master_config=master_config,
        )
        student_generation.finish_generation()
        logger.log_metrics(val_metrics, total_steps, prefix="validation")
        logger.log_metrics(validation_timings, total_steps, prefix="timing/validation")

    # Run distillation training (multi-epoch until reaching max_num_steps or max_num_epochs)
    batch: BatchedDataDict[DatumSpec]

    while total_steps < max_steps and current_epoch < max_epochs:
        print(
            f"\n{'=' * 25} Epoch {current_epoch + 1}/{max_epochs} {'=' * 25}",
            flush=True,
        )

        for batch in dataloader:
            print(
                f"\n{'=' * 25} Step {current_step + 1}/{min(len(dataloader), max_steps)} {'=' * 25}",
                flush=True,
            )
            maybe_gpu_profile_step(student_policy, total_steps + 1)
            if student_policy != student_generation:
                maybe_gpu_profile_step(student_generation, total_steps + 1)
            val_metrics, validation_timings = None, None

            with timer.time("total_step_time"):
                # Prepare batch
                print("▶ Preparing batch...", flush=True)
                with timer.time("data_processing"):
                    # Repeat batch items
                    repeated_batch: BatchedDataDict[DatumSpec] = (
                        batch.repeat_interleave(
                            master_config["distillation"]["num_generations_per_prompt"]
                        )
                    )

                # Generate responses - this updates the LLMMessageLogType in repeated_batch
                print(
                    f"▶ Generating responses for batch of size {repeated_batch.size}...",
                    flush=True,
                )
                with timer.time("prepare_for_generation"):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            student_policy,
                            student_generation,
                            colocated_inference,
                            timer=timer,
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        student_generation.prepare_for_generation()

                with timer.time("generation"):
                    # Use async rollouts if vLLM async engine is enabled
                    if _should_use_async_rollouts(master_config):
                        (
                            repeated_batch,
                            rollout_metrics,
                        ) = run_async_multi_turn_rollout(
                            policy_generation=student_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=master_config["policy"][
                                "max_total_sequence_length"
                            ],
                            max_rollout_turns=master_config["distillation"][
                                "max_rollout_turns"
                            ],
                            greedy=False,
                        )
                    else:
                        repeated_batch, rollout_metrics = run_multi_turn_rollout(
                            policy_generation=student_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=master_config["policy"][
                                "max_total_sequence_length"
                            ],
                            max_rollout_turns=master_config["distillation"][
                                "max_rollout_turns"
                            ],
                            greedy=False,
                        )
                    student_generation.finish_generation()

                with timer.time("data_processing"):
                    # Add loss mask and advantages to each message in LLMMessageLogType
                    for message_log in repeated_batch["message_log"]:
                        for message in message_log:
                            if _is_generated_assistant_message(message):
                                message["token_loss_mask"] = torch.ones_like(
                                    message["token_ids"]
                                )
                            else:
                                message["token_loss_mask"] = torch.zeros_like(
                                    message["token_ids"]
                                )

                    # Convert updated LLMMessageLogType to FlatMessagesType for training
                    flat_messages, input_lengths = batched_message_log_to_flat_message(
                        repeated_batch["message_log"],
                        pad_value_dict={"token_ids": tokenizer.pad_token_id},
                        make_sequence_length_divisible_by=master_config["policy"][
                            "make_sequence_length_divisible_by"
                        ],
                    )

                    # Create training data from flattened messages
                    train_data = BatchedDataDict[DistillationLossDataDict](
                        {
                            "input_ids": flat_messages["token_ids"],
                            "input_lengths": input_lengths,
                            "token_mask": flat_messages["token_loss_mask"],
                            "sample_mask": repeated_batch["loss_multiplier"],
                        }
                    )
                    # this will be mini-batched inside the policy, so maintain the packed multimodal structure
                    train_data.update(
                        flat_messages.get_multimodal_dict(as_tensors=False)
                    )
                    train_data.to("cpu")

                print("▶ Preparing for teacher logprob inference...", flush=True)
                with timer.time("teacher_logprob_inference_prep"):
                    teacher_for_logits = (
                        student_policy if self_distillation else teacher_policy
                    )
                    assert teacher_for_logits is not None, (
                        "teacher_policy must be initialized when self-distillation is disabled."
                    )
                    teacher_for_logits.prepare_for_lp_inference()

                print("▶ Computing teacher logprobs...", flush=True)
                with timer.time("teacher_logprob_inference"):
                    teacher_topk: BatchedDataDict[Any]
                    teacher_topk_k = master_config["distillation"]["topk_logits_k"]
                    if use_uld_loss:
                        if use_tokenizer_alignment and (not self_distillation):
                            assert teacher_tokenizer is not None
                            teacher_topk_k = len(teacher_tokenizer)
                        else:
                            teacher_topk_k = len(tokenizer)

                    if self_distillation:
                        (
                            self_teacher_train_data,
                            self_teacher_token_mask,
                        ) = _build_self_distillation_teacher_batch(
                            message_logs=repeated_batch["message_log"],
                            extra_env_infos=repeated_batch["extra_env_info"],
                            tokenizer=tokenizer,
                            make_sequence_length_divisible_by=master_config["policy"].get(
                                "make_sequence_length_divisible_by", 1
                            ),
                            gold_solution_key=gold_solution_key,
                        )
                        teacher_topk = teacher_for_logits.get_topk_logits(
                            self_teacher_train_data,
                            k=teacher_topk_k,
                            timer=timer,
                        )
                        if (
                            use_uld_loss
                            and teacher_topk["topk_logits"].shape[-1] != teacher_topk_k
                        ):
                            raise ValueError(
                                "ULD loss requires full-vocab teacher support. "
                                f"Expected k={teacher_topk_k}, got "
                                f"{teacher_topk['topk_logits'].shape[-1]}."
                            )
                        (
                            aligned_teacher_topk_logits,
                            aligned_teacher_topk_indices,
                        ) = _align_self_teacher_topk_to_train_mask(
                            teacher_topk_logits=teacher_topk["topk_logits"],
                            teacher_topk_indices=teacher_topk["topk_indices"],
                            self_teacher_token_mask=self_teacher_token_mask,
                            train_token_mask=train_data["token_mask"],
                        )

                        if aux_weight > 0:
                            required_train_keys = {
                                "input_ids",
                                "input_lengths",
                                "token_mask",
                                "sample_mask",
                            }
                            required_teacher_keys = {"input_ids", "input_lengths"}
                            unexpected_train_keys = sorted(
                                [k for k in train_data.keys() if k not in required_train_keys]
                            )
                            unexpected_teacher_keys = sorted(
                                [
                                    k
                                    for k in self_teacher_train_data.keys()
                                    if k not in required_teacher_keys
                                ]
                            )
                            if unexpected_train_keys or unexpected_teacher_keys:
                                raise NotImplementedError(
                                    "distillation.aux_weight>0 currently supports text-only self-distillation batches. "
                                    f"Unexpected student keys={unexpected_train_keys}, "
                                    f"teacher keys={unexpected_teacher_keys}."
                                )

                            if "total_reward" not in repeated_batch:
                                raise ValueError(
                                    "distillation.aux_weight>0 requires rollout batch field "
                                    "'total_reward' for verification rewards."
                                )

                            raw_rewards = repeated_batch["total_reward"]
                            rewards = (
                                raw_rewards
                                if torch.is_tensor(raw_rewards)
                                else torch.as_tensor(raw_rewards)
                            ).to(dtype=torch.float32)

                            student_sample_mask = cast(torch.Tensor, train_data["sample_mask"])
                            if rewards.ndim != 1 or rewards.shape[0] != student_sample_mask.shape[0]:
                                raise ValueError(
                                    "distillation.aux_weight>0 requires total_reward shape "
                                    f"[B]. Got rewards shape={tuple(rewards.shape)} and "
                                    f"batch size={int(student_sample_mask.shape[0])}."
                                )

                            rewards_is_binary = (rewards == 0) | (rewards == 1)
                            if not torch.all(rewards_is_binary):
                                bad_values = rewards[~rewards_is_binary][:8].tolist()
                                raise ValueError(
                                    "distillation.aux_weight>0 currently supports only binary "
                                    f"verification rewards in total_reward. Found values={bad_values}."
                                )

                            student_input_ids = cast(torch.Tensor, train_data["input_ids"])
                            student_input_lengths = cast(
                                torch.Tensor, train_data["input_lengths"]
                            )
                            student_token_mask = cast(torch.Tensor, train_data["token_mask"])
                            teacher_input_ids = cast(
                                torch.Tensor, self_teacher_train_data["input_ids"]
                            )
                            teacher_input_lengths = cast(
                                torch.Tensor, self_teacher_train_data["input_lengths"]
                            )
                            target_seq_len = max(
                                int(student_input_ids.shape[1]),
                                int(teacher_input_ids.shape[1]),
                            )

                            student_input_ids = _pad_sequence_tensor_to_length(
                                student_input_ids, target_seq_len, tokenizer.pad_token_id
                            )
                            teacher_input_ids = _pad_sequence_tensor_to_length(
                                teacher_input_ids, target_seq_len, tokenizer.pad_token_id
                            )
                            student_token_mask = _pad_sequence_tensor_to_length(
                                student_token_mask, target_seq_len, 0
                            )
                            self_teacher_token_mask = _pad_sequence_tensor_to_length(
                                self_teacher_token_mask, target_seq_len, 0
                            )

                            teacher_sample_mask = torch.zeros_like(student_sample_mask)
                            pair_ids = torch.arange(
                                student_sample_mask.shape[0], dtype=torch.int64
                            )
                            pair_is_teacher = torch.cat(
                                [
                                    torch.zeros_like(pair_ids),
                                    torch.ones_like(pair_ids),
                                ],
                                dim=0,
                            )
                            pair_rewards = torch.cat([rewards, rewards], dim=0)
                            pair_weights = torch.cat(
                                [
                                    student_sample_mask.to(torch.float32),
                                    student_sample_mask.to(torch.float32),
                                ],
                                dim=0,
                            )

                            train_data = BatchedDataDict[DistillationLossDataDict](
                                {
                                    "input_ids": torch.cat(
                                        [student_input_ids, teacher_input_ids], dim=0
                                    ),
                                    "input_lengths": torch.cat(
                                        [student_input_lengths, teacher_input_lengths], dim=0
                                    ),
                                    "token_mask": torch.cat(
                                        [student_token_mask, self_teacher_token_mask], dim=0
                                    ),
                                    "sample_mask": torch.cat(
                                        [student_sample_mask, teacher_sample_mask], dim=0
                                    ),
                                    "aux_pair_id": torch.cat([pair_ids, pair_ids], dim=0),
                                    "aux_is_teacher": pair_is_teacher,
                                    "aux_pair_reward": pair_rewards,
                                    "aux_pair_weight": pair_weights,
                                }
                            )

                            topk_device = train_data["input_ids"].device
                            aligned_teacher_topk_logits = aligned_teacher_topk_logits.to(
                                topk_device
                            )
                            aligned_teacher_topk_indices = aligned_teacher_topk_indices.to(
                                topk_device
                            )
                            topk_k = aligned_teacher_topk_logits.shape[-1]
                            combined_seq_len = int(train_data["input_ids"].shape[1])

                            padded_student_topk_logits = _pad_sequence_tensor_to_length(
                                aligned_teacher_topk_logits, combined_seq_len, 0
                            )
                            padded_student_topk_indices = _pad_sequence_tensor_to_length(
                                aligned_teacher_topk_indices, combined_seq_len, 0
                            )

                            combined_topk_logits = torch.zeros(
                                (train_data.size, combined_seq_len, topk_k),
                                dtype=padded_student_topk_logits.dtype,
                                device=padded_student_topk_logits.device,
                            )
                            combined_topk_indices = torch.zeros(
                                (train_data.size, combined_seq_len, topk_k),
                                dtype=padded_student_topk_indices.dtype,
                                device=padded_student_topk_indices.device,
                            )
                            combined_topk_logits[: padded_student_topk_logits.shape[0]] = (
                                padded_student_topk_logits
                            )
                            combined_topk_indices[
                                : padded_student_topk_indices.shape[0]
                            ] = padded_student_topk_indices
                            train_data["teacher_topk_logits"] = combined_topk_logits
                            train_data["teacher_topk_indices"] = combined_topk_indices

                            if use_uld_loss:
                                aligned_teacher_topk_probs = torch.softmax(
                                    aligned_teacher_topk_logits.to(torch.float32),
                                    dim=-1,
                                )
                                aligned_teacher_fallback_indices = (
                                    aligned_teacher_topk_indices[..., 0]
                                )
                                padded_student_topk_probs = _pad_sequence_tensor_to_length(
                                    aligned_teacher_topk_probs, combined_seq_len, 0
                                )
                                padded_student_fallback_indices = (
                                    _pad_sequence_tensor_to_length(
                                        aligned_teacher_fallback_indices,
                                        combined_seq_len,
                                        0,
                                    )
                                )
                                combined_topk_probs = torch.zeros(
                                    (train_data.size, combined_seq_len, topk_k),
                                    dtype=padded_student_topk_probs.dtype,
                                    device=padded_student_topk_probs.device,
                                )
                                combined_fallback_indices = torch.zeros(
                                    (train_data.size, combined_seq_len),
                                    dtype=padded_student_fallback_indices.dtype,
                                    device=padded_student_fallback_indices.device,
                                )
                                combined_topk_probs[
                                    : padded_student_topk_probs.shape[0]
                                ] = padded_student_topk_probs
                                combined_topk_probs[
                                    padded_student_topk_probs.shape[0] :, :, 0
                                ] = 1.0
                                combined_fallback_indices[
                                    : padded_student_fallback_indices.shape[0]
                                ] = padded_student_fallback_indices
                                train_data["teacher_topk_probs"] = combined_topk_probs
                                train_data["teacher_fallback_indices"] = (
                                    combined_fallback_indices
                                )

                            permutation = torch.randperm(train_data.size)
                            train_data = cast(
                                BatchedDataDict[DistillationLossDataDict],
                                train_data.select_indices(permutation),
                            )
                        else:
                            train_data["teacher_topk_logits"] = (
                                aligned_teacher_topk_logits
                            )
                            train_data["teacher_topk_indices"] = (
                                aligned_teacher_topk_indices
                            )
                            if use_uld_loss:
                                train_data["teacher_topk_probs"] = torch.softmax(
                                    train_data["teacher_topk_logits"].to(torch.float32),
                                    dim=-1,
                                )
                                train_data["teacher_fallback_indices"] = train_data[
                                    "teacher_topk_indices"
                                ][..., 0]
                    else:
                        teacher_train_data: BatchedDataDict[Any]
                        if use_tokenizer_alignment:
                            assert teacher_tokenizer is not None
                            teacher_train_data = _retokenize_message_logs_for_teacher(
                                repeated_batch["message_log"],
                                student_tokenizer=tokenizer,
                                teacher_tokenizer=teacher_tokenizer,
                                teacher_make_sequence_length_divisible_by=master_config[
                                    "teacher"
                                ].get("make_sequence_length_divisible_by", 1),
                            )
                        else:
                            teacher_train_data = train_data

                        teacher_topk = teacher_for_logits.get_topk_logits(
                            teacher_train_data,
                            k=teacher_topk_k,
                            timer=timer,
                        )
                        if (
                            use_uld_loss
                            and teacher_topk["topk_logits"].shape[-1] != teacher_topk_k
                        ):
                            raise ValueError(
                                "ULD loss requires full-vocab teacher support. "
                                f"Expected k={teacher_topk_k}, got "
                                f"{teacher_topk['topk_logits'].shape[-1]}."
                            )
                        if use_tokenizer_alignment:
                            assert tokenizer_alignment is not None
                            if use_uld_loss:
                                if (
                                    teacher_topk["topk_logits"].shape[1]
                                    != train_data["input_ids"].shape[1]
                                ):
                                    raise ValueError(
                                        "Tokenizer-mismatch ULD currently requires "
                                        "teacher/student sequence lengths to match. "
                                        f"Got teacher={teacher_topk['topk_logits'].shape[1]} "
                                        f"and student={train_data['input_ids'].shape[1]}."
                                    )
                                aligned_teacher_topk_uld = (
                                    tokenizer_alignment.project_teacher_topk_for_uld(
                                        teacher_topk_logits=teacher_topk["topk_logits"],
                                        teacher_topk_indices=teacher_topk[
                                            "topk_indices"
                                        ],
                                    )
                                )
                                train_data["teacher_topk_logits"] = teacher_topk[
                                    "topk_logits"
                                ]
                                train_data["teacher_topk_indices"] = (
                                    aligned_teacher_topk_uld["mapped_indices"]
                                )
                                train_data["teacher_topk_probs"] = (
                                    aligned_teacher_topk_uld["topk_probs"]
                                )
                                train_data["teacher_fallback_indices"] = (
                                    aligned_teacher_topk_uld["fallback_indices"]
                                )
                            else:
                                aligned_teacher_topk = (
                                    tokenizer_alignment.project_teacher_topk(
                                        teacher_topk_logits=teacher_topk[
                                            "topk_logits"
                                        ],
                                        teacher_topk_indices=teacher_topk[
                                            "topk_indices"
                                        ],
                                    )
                                )
                                train_data["teacher_topk_logits"] = teacher_topk[
                                    "topk_logits"
                                ]
                                train_data["teacher_topk_indices"] = (
                                    aligned_teacher_topk["topk_indices"]
                                )
                                train_data["teacher_topk_probs"] = (
                                    aligned_teacher_topk["topk_probs"]
                                )
                                train_data["teacher_unmatched_prob"] = (
                                    aligned_teacher_topk["unmatched_prob"]
                                )
                        else:
                            train_data["teacher_topk_logits"] = teacher_topk[
                                "topk_logits"
                            ]
                            train_data["teacher_topk_indices"] = teacher_topk[
                                "topk_indices"
                            ]
                            if use_uld_loss:
                                train_data["teacher_topk_probs"] = torch.softmax(
                                    teacher_topk["topk_logits"].to(torch.float32),
                                    dim=-1,
                                )
                                train_data["teacher_fallback_indices"] = teacher_topk[
                                    "topk_indices"
                                ][..., 0]

                print("▶ Preparing for training...", flush=True)
                with timer.time("training_prep"):
                    if teacher_policy is not None:
                        teacher_policy.offload_after_refit()
                    student_policy.prepare_for_training()  # set model train and reload optim to GPU
                    POLICY_GENERATION_STALE = True

                print("▶ Training policy...", flush=True)
                with timer.time("policy_training"):
                    train_results = student_policy.train(
                        train_data,
                        loss_fn,
                        timer=timer,
                    )

                is_last_step = (total_steps + 1 >= max_steps) or (
                    (current_epoch + 1 == max_epochs)
                    and (current_step + 1 == len(dataloader))
                )

                # Run validation if it's a validation step or last step with val_at_end
                if (val_period > 0 and (total_steps + 1) % val_period == 0) or (
                    val_at_end and is_last_step
                ):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            student_policy, student_generation, colocated_inference
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        student_generation.prepare_for_generation()
                    val_metrics, validation_timings = validate(
                        student_generation,
                        val_dataloader,
                        tokenizer,
                        val_task_to_env,
                        step=total_steps + 1,
                        master_config=master_config,
                    )
                    student_generation.finish_generation()
                    logger.log_metrics(
                        validation_timings, total_steps + 1, prefix="timing/validation"
                    )
                    logger.log_metrics(
                        val_metrics, total_steps + 1, prefix="validation"
                    )

                metrics = {
                    "loss": train_results["loss"].numpy(),
                    "grad_norm": train_results["grad_norm"].numpy(),
                    "mean_prompt_length": repeated_batch["length"].numpy(),
                    "total_num_tokens": input_lengths.numpy(),
                }
                metrics.update(train_results["all_mb_metrics"])
                for k, v in metrics.items():
                    if k in {
                        "lr",
                        "wd",
                        "global_valid_seqs",
                        "global_valid_toks",
                        "mean_prompt_length",
                    }:
                        metrics[k] = np.mean(v).item()
                    else:
                        metrics[k] = np.sum(v).item()
                metrics.update(rollout_metrics)
                total_valid_tokens += metrics["global_valid_toks"]

                ## Checkpointing
                consumed_samples += master_config["distillation"][
                    "num_prompts_per_step"
                ]
                timeout.mark_iteration()

                should_save_by_step = (
                    is_last_step
                    or (total_steps + 1) % master_config["checkpointing"]["save_period"]
                    == 0
                )
                # +1 because total_steps is 0-indexed
                # Check if timeout-based checkpointing is enabled in config.
                should_save_by_timeout = timeout.check_save()

                if master_config["checkpointing"]["enabled"] and (
                    should_save_by_step or should_save_by_timeout
                ):
                    student_policy.prepare_for_training()

                    distillation_save_state["current_epoch"] = current_epoch
                    distillation_save_state["current_step"] = current_step + 1
                    distillation_save_state["total_steps"] = total_steps + 1
                    distillation_save_state["total_valid_tokens"] = total_valid_tokens
                    if val_metrics is not None:
                        distillation_save_state["val_reward"] = val_metrics["accuracy"]
                    elif "val_reward" in distillation_save_state:
                        del distillation_save_state["val_reward"]
                    distillation_save_state["consumed_samples"] = consumed_samples

                    full_metric_name = master_config["checkpointing"]["metric_name"]
                    if full_metric_name is not None:
                        assert full_metric_name.startswith(
                            "train:"
                        ) or full_metric_name.startswith("val:"), (
                            f"metric_name={full_metric_name} must start with 'val:' or 'train:',\n"
                            f'followed by the corresponding name in the "val" or "train" metrics dictionary.'
                            f"  If you are using an old config, please updated checkpointing.metric_name to the new format, "
                            f" e.g. 'val_reward --> 'val:accuracy'"
                        )
                        prefix, metric_name = full_metric_name.split(":", 1)
                        metrics_source = metrics if prefix == "train" else val_metrics
                        if not metrics_source:
                            warnings.warn(
                                f"You asked to save checkpoints based on {metric_name} but no {prefix} metrics were collected. "
                                "This checkpoint will not be saved as top-k.",
                                stacklevel=2,
                            )
                            if full_metric_name in distillation_save_state:
                                del distillation_save_state[full_metric_name]
                        elif metric_name not in metrics_source:
                            raise ValueError(
                                f"Metric {metric_name} not found in {prefix} metrics"
                            )
                        else:
                            distillation_save_state[full_metric_name] = metrics_source[
                                metric_name
                            ]

                    with timer.time("checkpointing"):
                        print(
                            f"Saving checkpoint for step {total_steps + 1}...",
                            flush=True,
                        )
                        checkpoint_path = checkpointer.init_tmp_checkpoint(
                            total_steps + 1, distillation_save_state, master_config
                        )
                        student_policy.save_checkpoint(
                            weights_path=os.path.join(
                                checkpoint_path, "policy", "weights"
                            ),
                            optimizer_path=os.path.join(
                                checkpoint_path, "policy", "optimizer"
                            ),
                            tokenizer_path=os.path.join(
                                checkpoint_path, "policy", "tokenizer"
                            ),
                            checkpointing_cfg=master_config["checkpointing"],
                        )
                        torch.save(
                            dataloader.state_dict(),
                            os.path.join(checkpoint_path, "train_dataloader.pt"),
                        )
                        checkpointer.finalize_checkpoint(checkpoint_path)

            # Logging
            # Log training data
            log_data = {"content": flat_messages["content"]}
            log_data["input_lengths"] = input_lengths.tolist()
            logger.log_batched_dict_as_jsonl(
                log_data, f"train_data_step{total_steps + 1}.jsonl"
            )

            timing_metrics: dict[str, float] = timer.get_timing_metrics(
                reduction_op="sum"
            )  # type: ignore

            print("\n📊 Training Results:")

            print(f"  • Loss: {metrics['loss']:.4f}")
            print(
                f"  • Mean Generation Length: {rollout_metrics['mean_gen_tokens_per_sample']:.4f}"
            )
            if "total_flops" in train_results:
                total_tflops = (
                    train_results["total_flops"]
                    / timing_metrics["policy_training"]
                    / 1e12
                )
                num_ranks = train_results["num_ranks"]
                print(
                    f"  • Training FLOPS: {total_tflops:.2f} TFLOPS ({total_tflops / num_ranks:.2f} TFLOPS per rank)",
                    flush=True,
                )
                if "theoretical_tflops" in train_results:
                    theoretical_tflops = train_results["theoretical_tflops"]
                    print(
                        f"  • Training Model Floating Point Utilization: {100 * total_tflops / theoretical_tflops:.2f}%",
                        flush=True,
                    )
                    metrics["train_fp_utilization"] = total_tflops / theoretical_tflops

            print("\n⏱️  Timing:", flush=True)
            # Display total time first, separately
            total_time = timing_metrics.get("total_step_time", 0)

            total_num_gpus = (
                master_config["cluster"]["num_nodes"]
                * master_config["cluster"]["gpus_per_node"]
            )
            metrics.update(
                {
                    "tokens_per_sec_per_gpu": metrics["total_num_tokens"]
                    / total_time
                    / total_num_gpus
                }
            )

            print(f"  • Total step time: {total_time:.2f}s", flush=True)

            # Display all other timing metrics
            for k, v in sorted(
                timing_metrics.items(), key=lambda item: item[1], reverse=True
            ):
                if k != "total_step_time":
                    percent = (v / total_time * 100) if total_time > 0 else 0
                    print(f"  • {k}: {v:.2f}s ({percent:.1f}%)", flush=True)

            timing_metrics["valid_tokens_per_sec_per_gpu"] = (
                metrics["global_valid_toks"] / total_time / total_num_gpus
            )
            logger.log_metrics(metrics, total_steps + 1, prefix="train")
            logger.log_metrics(timing_metrics, total_steps + 1, prefix="timing/train")

            timer.reset()
            current_step += 1
            total_steps += 1
            if should_save_by_timeout:
                print("Timeout has been reached, stopping training early", flush=True)
                return
            if total_steps >= max_steps:
                print(
                    "Max number of steps has been reached, stopping training early",
                    flush=True,
                )
                return

        # End of epoch
        current_epoch += 1
        current_step = 0  # Reset step counter for new epoch


def validate(
    policy_generation: GenerationInterface,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer,
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    step: int,
    master_config: MasterConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run validation on the validation dataset."""
    if val_dataloader is None:
        print("  ⚠️ No validation dataloader provided, skipping validation", flush=True)
        return {}, {}

    if val_task_to_env is None:
        print(
            "  ⚠️ No validation task to environment mapping provided, skipping validation",
            flush=True,
        )
        return {}, {}

    timer = Timer()
    with timer.time("total_validation_time"):
        print(f"▶ Starting validation at step {step}...", flush=True)

        total_rewards = []  # Can be any metric. Setted to 'accuracy' by default.
        total_lengths = []
        all_message_logs = []  # Collect all message logs

        max_batches = (
            master_config["distillation"]["max_val_samples"]
            // master_config["distillation"]["val_batch_size"]
        )
        for batch_idx, val_batch in enumerate(val_dataloader):
            if batch_idx >= max_batches:
                break

            # Generate responses (updates the LLMMessageLogType in batch_with_msg_logs)
            # Use async rollouts if vLLM async engine is enabled
            if _should_use_async_rollouts(master_config):
                val_batch, gen_metrics = run_async_multi_turn_rollout(
                    policy_generation,
                    val_batch,
                    tokenizer,
                    val_task_to_env,
                    max_seq_len=master_config["policy"]["max_total_sequence_length"],
                    max_rollout_turns=master_config["distillation"][
                        "max_rollout_turns"
                    ],
                    greedy=False,
                )
            else:
                val_batch, gen_metrics = run_multi_turn_rollout(
                    policy_generation,
                    val_batch,
                    tokenizer,
                    val_task_to_env,
                    max_seq_len=master_config["policy"]["max_total_sequence_length"],
                    max_rollout_turns=master_config["distillation"][
                        "max_rollout_turns"
                    ],
                    greedy=False,
                )
            rewards = val_batch["total_reward"]

            total_rewards.extend(rewards.tolist())
            total_lengths.append(gen_metrics["mean_gen_tokens_per_sample"])

            # Collect message logs for later display
            to_env = [
                get_keys_from_message_log(
                    val_batch["message_log"][i], ["role", "content"]
                )
                for i in range(len(val_batch["message_log"]))
            ]

            all_message_logs.extend(to_env)

        # Calculate validation metrics
        accuracy = (
            sum(total_rewards) / len(total_rewards) if len(total_rewards) > 0 else 0
        )
        avg_length = (
            sum(total_lengths) / len(total_lengths) if len(total_lengths) > 0 else 0
        )

        val_metrics = {
            "accuracy": accuracy,
            "avg_length": avg_length,
        }

        # Print sample conversations only once at the end of validation
        try:
            print_message_log_samples(
                all_message_logs,
                total_rewards,
                num_samples=min(
                    master_config["logger"]["num_val_samples_to_print"],
                    len(all_message_logs),
                ),
                step=step,
            )
        except Exception as e:
            print(f"\n  ⚠️ Error displaying message samples: {str(e)}")
            print("  ⚠️ Continuing validation without displaying samples...", flush=True)

    # Get timing metrics
    timing_metrics = timer.get_timing_metrics(reduction_op="sum")
    validation_time = timing_metrics.get("total_validation_time", 0)

    # Print summary of validation results
    print("\n📊 Validation Results:")
    print(f"    • Accuracy: {accuracy:.4f}")
    print(f"    • Average response length: {avg_length:.1f} tokens")
    print(f"    • Samples processed: {len(total_rewards)}", flush=True)

    # Print timing information
    print("\n  ⏱️  Validation Timing:")
    validation_time = timing_metrics.get("total_validation_time", 0)
    print(f"    • Total validation time: {validation_time:.2f}s", flush=True)

    # Make sure to reset the timer after validation
    timer.reset()

    return val_metrics, timing_metrics
