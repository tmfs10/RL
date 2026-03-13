#!/usr/bin/env python3

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from nemo_skills.pipeline.utils import (
    add_task,
    get_cluster_config,
    get_exp,
    run_exp,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(THIS_DIR)

from grpo import grpo_nemo_rl

from nemo_utils import (
    check_remote_path_exists,
    cluster_config_existence_checks,
    convert_to_mounted_path,
    extract_cluster_login,
    get_model_max_position_embeddings,
    get_lustre_home_fullpath,
    get_model_expname,
    get_unmounted_remote_path,
    parse_len_k_arg,
    process_partition,
    run_ssh_command,
    set_cluster_job_dir_from_log_dir,
    wrap_arguments,
)
from cluster_jobs_status.cluster_jobs_tracker import record_job_set_from_experiment


def sanitize_expname_component(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in value).strip("._-")
    return cleaned or "job"


REQUIRED_GYM_EXTENSION_DIRS = (
    "resources_servers",
    "responses_api_agents",
    "responses_api_models",
)
GYM_RUNTIME_ROOT_CANDIDATES = (
    "/opt/NeMo-RL/3rdparty/Gym-workspace/Gym",
    "/opt/NeMo-RL/3rdparty/Penguin-workspace/Penguin",
    "/workspace/nemo-rl-internal/3rdparty/Gym-workspace/Gym",
    "/workspace/nemo-rl-internal/3rdparty/Penguin-workspace/Penguin",
    "/nemo_run/code/3rdparty/Gym-workspace/Gym",
    "/nemo_run/code/3rdparty/Penguin-workspace/Penguin",
)


DEFAULT_MEGATRON_LR_WARMUP_ITERS = 13
AIDER_SANDBOX_CONTAINER = "~/lustre/containers/aider_gym_v1.sqsh"

LEGACY_FLAG_REPLACEMENTS = {
    "--model": "--actor_model",
    "--hf_model": "--actor_model",
    "--train_data": "--prompt_data_path",
    "--training_data": "--prompt_data_path",
    "--val_data": "--eval_data_path",
    "--validation_data": "--eval_data_path",
    "--gpus_per_node": "--gpus",
    "--num_gpus": "--gpus",
    "--output_dir": "--output_base_dir",
    "--suffix": "--expname_suffix",
    "--disable_wandb": "--enable_wandb",
}

UNSUPPORTED_SKILLS_FLAGS = {
    "--clip_ae",
    "--H",
    "--val_T",
    "--val_top_p",
    "--n_val_samples",
    "--max_tokens_per_gpu",
    "--infer_server",
}


def _extract_cli_flag_name(token: str) -> str | None:
    if not token.startswith("--"):
        return None
    return token.split("=", 1)[0]


def fail_on_disallowed_cli_flags(argv: list[str]) -> None:
    for token in argv:
        flag = _extract_cli_flag_name(token)
        if flag is None:
            continue
        if flag in LEGACY_FLAG_REPLACEMENTS:
            replacement = LEGACY_FLAG_REPLACEMENTS[flag]
            raise ValueError(f"{flag} is no longer supported in this wrapper. Use {replacement}.")
        if flag in UNSUPPORTED_SKILLS_FLAGS:
            raise ValueError(
                f"{flag} is not supported in this NeMo-RL wrapper because there is no exact mapping."
            )


def parse_extra_args_overrides(extra_args: str) -> list[str]:
    stripped = extra_args.strip()
    if not stripped:
        return []
    return shlex.split(stripped)


def canonical_hydra_key(key: str) -> str:
    return key.lstrip("+").strip()


def add_explicit_override(
    overrides: list[str],
    explicit_values: dict[str, str],
    explicit_sources: dict[str, str],
    *,
    key: str,
    value: object,
    source: str,
) -> None:
    canonical_key = canonical_hydra_key(key)
    formatted_value = format_hydra_value(value)
    existing_value = explicit_values.get(canonical_key)
    if existing_value is not None and existing_value != formatted_value:
        existing_source = explicit_sources[canonical_key]
        raise ValueError(
            "Conflicting explicit settings for "
            f"{canonical_key}: {existing_source}={existing_value} vs {source}={formatted_value}"
        )
    if existing_value is None:
        explicit_values[canonical_key] = formatted_value
        explicit_sources[canonical_key] = source
        overrides.append(f"{key}={formatted_value}")


def assert_no_raw_override_conflicts(
    explicit_values: dict[str, str],
    explicit_sources: dict[str, str],
    raw_overrides: list[str],
) -> None:
    raw_override_map = _parse_hydra_override_map(raw_overrides)
    for key, explicit_value in explicit_values.items():
        raw_value = raw_override_map.get(key)
        if raw_value is None:
            continue
        if raw_value != explicit_value:
            raise ValueError(
                f"Conflicting overrides for {key}: explicit {explicit_sources[key]} sets {explicit_value}, "
                f"but raw overrides set {raw_value}."
            )


def assert_no_penguin_overrides_when_gym_sync(
    raw_overrides: list[str],
    *,
    gym_config_paths_relative: list[str],
) -> None:
    if not gym_config_paths_relative:
        return

    raw_override_map = _parse_hydra_override_map(raw_overrides)
    offending = sorted(
        key
        for key in raw_override_map
        if key == "env.should_use_penguin" or key.startswith("env.penguin.")
    )
    if offending:
        joined = ", ".join(offending)
        raise ValueError(
            "When --gym_config_paths is provided, this wrapper enforces clean NeMo-Gym mode and forbids "
            f"Penguin env overrides. Remove these raw overrides: {joined}"
        )


def resolve_remote_path(path: str, project_root: str | None) -> str:
    candidate = path.strip()
    if not candidate:
        raise ValueError("Expected a non-empty path")
    if candidate.startswith("/"):
        return candidate
    if project_root is None:
        return candidate
    return f"{project_root.rstrip('/')}/{candidate}"


def parse_csv_values(raw_value: str, *, arg_name: str) -> list[str]:
    value = raw_value.strip()
    if not value:
        return []

    raw_parts = raw_value.split(",")
    values: list[str] = []
    for i, raw_part in enumerate(raw_parts):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"{arg_name} contains an empty CSV element at index {i}")
        values.append(part)

    if not values:
        raise ValueError(f"{arg_name} was provided but no valid values were parsed")
    return values


def is_aider_gym_config_paths(paths: list[str]) -> bool:
    for path in paths:
        normalized = path.replace('\\', '/').strip()
        if 'resources_servers/aider_benchmark/' in normalized:
            return True
        if 'responses_api_agents/aider_benchmark' in normalized:
            return True
    return False


def normalize_local_dirpath(path_value: str, *, arg_name: str) -> str:
    candidate = path_value.strip()
    if not candidate:
        raise ValueError(f"{arg_name} was provided but is empty")

    resolved = Path(os.path.expanduser(candidate)).resolve()
    if not resolved.exists():
        raise ValueError(f"{arg_name} does not exist: {resolved}")
    if not resolved.is_dir():
        raise ValueError(f"{arg_name} is not a directory: {resolved}")
    return str(resolved)


def resolve_existing_local_filepath(path_value: str | None) -> str | None:
    if path_value is None:
        return None
    candidate = path_value.strip()
    if not candidate:
        return None

    expanded = Path(os.path.expanduser(candidate))
    if not expanded.is_file():
        return None
    return str(expanded.resolve())


def resolve_relative_paths_under_root(relative_paths: list[str], root_dir: str, *, arg_name: str) -> tuple[list[str], list[str]]:
    root_path = Path(root_dir).resolve()
    normalized_relative_paths: list[str] = []
    absolute_paths: list[str] = []

    for rel_path in relative_paths:
        rel_path = rel_path.strip()
        if os.path.isabs(rel_path):
            raise ValueError(
                f"{arg_name} must contain paths relative to --local_gym_root; received absolute path: {rel_path}"
            )

        candidate = (root_path / rel_path).resolve()
        try:
            relative_from_root = candidate.relative_to(root_path)
        except ValueError as exc:
            raise ValueError(
                f"{arg_name} entry escapes --local_gym_root: {rel_path} (resolved to {candidate})"
            ) from exc

        if not candidate.is_file():
            raise ValueError(
                f"{arg_name} entry does not exist as a file under --local_gym_root: {rel_path} (resolved to {candidate})"
            )

        normalized_relative_paths.append(relative_from_root.as_posix())
        absolute_paths.append(str(candidate))

    return normalized_relative_paths, absolute_paths


def validate_local_gym_extension_dirs(local_gym_root: str) -> list[str]:
    missing_dirs: list[str] = []
    for dirname in REQUIRED_GYM_EXTENSION_DIRS:
        dirpath = Path(local_gym_root) / dirname
        if not dirpath.is_dir():
            missing_dirs.append(str(dirpath))

    if missing_dirs:
        missing = ", ".join(missing_dirs)
        raise ValueError(
            "Missing required Gym extension directories under --local_gym_root: "
            f"{missing}. Expected: {', '.join(REQUIRED_GYM_EXTENSION_DIRS)}"
        )

    return [str(Path(local_gym_root) / dirname) for dirname in REQUIRED_GYM_EXTENSION_DIRS]


def reset_remote_dir(remote_dir: str, *, host_login: str, identity_file: str, port: int | None) -> None:
    q_remote_dir = shlex.quote(remote_dir)
    cmd = f"set -euo pipefail; mkdir -p {q_remote_dir}; find {q_remote_dir} -mindepth 1 -delete"
    output, success = run_ssh_command(cmd, host_login, identity_file, port=port)
    if not success:
        raise RuntimeError(
            f"Failed to reset remote directory '{remote_dir}' on cluster host '{host_login}'. Details: {output}"
        )


def build_rsync_command(
    *,
    local_dir: str,
    remote_dir: str,
    host_login: str,
    identity_file: str,
    port: int | None,
) -> list[str]:
    local_dir_with_slash = local_dir if local_dir.endswith(os.sep) else f"{local_dir}{os.sep}"
    remote_dir_with_slash = remote_dir if remote_dir.endswith("/") else f"{remote_dir}/"

    ssh_cmd = f"ssh -i {shlex.quote(identity_file)}"
    if port is not None:
        ssh_cmd += f" -p {port}"

    return [
        "rsync",
        "-az",
        "--delete",
        "--exclude",
        ".git/",
        "-e",
        ssh_cmd,
        local_dir_with_slash,
        f"{host_login}:{remote_dir_with_slash}",
    ]


def build_rsync_file_to_remote_dir_command(
    *,
    local_file: str,
    remote_dir: str,
    host_login: str,
    identity_file: str,
    port: int | None,
) -> list[str]:
    remote_dir_with_slash = remote_dir if remote_dir.endswith("/") else f"{remote_dir}/"

    ssh_cmd = f"ssh -i {shlex.quote(identity_file)}"
    if port is not None:
        ssh_cmd += f" -p {port}"

    return [
        "rsync",
        "-az",
        "-e",
        ssh_cmd,
        local_file,
        f"{host_login}:{remote_dir_with_slash}",
    ]


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(token) for token in cmd)


def run_local_command(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Local command failed with exit code {exc.returncode}: {format_command(cmd)}") from exc


def build_gym_overlay_installation_command(container_gym_sync_dir: str) -> str:
    extension_dirs = " ".join(shlex.quote(dirname) for dirname in REQUIRED_GYM_EXTENSION_DIRS)
    candidate_roots = " ".join(shlex.quote(root) for root in GYM_RUNTIME_ROOT_CANDIDATES)
    return (
        "set -euo pipefail; "
        f"SYNC_GYM_ROOT={shlex.quote(container_gym_sync_dir)}; "
        '[ -d "${SYNC_GYM_ROOT}/nemo_gym" ] || { echo "Missing synced Gym root package dir: ${SYNC_GYM_ROOT}/nemo_gym" >&2; exit 1; }; '
        'export PYTHONPATH="${SYNC_GYM_ROOT}:${PYTHONPATH:-}"; '
        'FOUND_ROOT=0; '
        f"for gym_root in {candidate_roots}; do "
        '[ -d "${gym_root}" ] || continue; '
        'echo "Using Gym runtime root: ${gym_root}"; '
        f"for d in {extension_dirs}; do "
        'src="${SYNC_GYM_ROOT}/${d}"; '
        'dst="${gym_root}/${d}"; '
        '[ -d "${src}" ] || { echo "Missing synced Gym extension dir: ${src}" >&2; exit 1; }; '
        'rm -rf "${dst}"; '
        'ln -sfn "${src}" "${dst}"; '
        "done; "
        'FOUND_ROOT=1; '
        "done; "
        '[ "${FOUND_ROOT}" -eq 1 ] || { '
        f'echo "Could not resolve any Gym runtime root. Checked candidates: {candidate_roots}" >&2; '
        'exit 1; '
        '}'
    )


def combine_installation_commands(primary: str | None, secondary: str | None) -> str | None:
    first = primary.strip() if primary else ""
    second = secondary.strip() if secondary else ""
    if first and second:
        return f"{first} && {second}"
    if first:
        return first
    if second:
        return second
    return None


def resolve_num_gpus(cluster: str, partition: str, gpus: int | None) -> int:
    if gpus is not None:
        if gpus < 0:
            raise ValueError("--gpus must be >= 0")
        if "cpu" in partition and gpus != 0:
            raise ValueError(
                f"Partition '{partition}' is CPU-only but --gpus={gpus}; set --gpus=0"
            )
        return gpus

    if "cpu" in partition:
        return 0
    if "hsg" in cluster:
        return 4
    return 8


def format_hydra_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def add_hydra_override(overrides: list[str], key: str, value: object) -> None:
    overrides.append(f"{key}={format_hydra_value(value)}")


def require_nonempty_if_set(name: str, value: str | None) -> None:
    if value is not None and not value.strip():
        raise ValueError(f"{name} was provided but is empty")


def require_positive_if_set(name: str, value: int | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be > 0")


def _strip_matching_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"\"", "'"}:
        return value[1:-1].strip()
    return value


def _parse_hydra_override_map(overrides: list[str]) -> dict[str, str]:
    override_map: dict[str, str] = {}
    for raw_override in overrides:
        override = raw_override.strip()
        if not override:
            raise ValueError("Found an empty hydra override")

        tokens = shlex.split(override)
        i = 0
        while i < len(tokens):
            token = tokens[i]

            assignment = None
            if "=" in token:
                assignment = token
            elif i + 2 < len(tokens) and tokens[i + 1] == "=":
                assignment = f"{token}={tokens[i + 2]}"
                i += 2

            if assignment is not None:
                raw_key, raw_value = assignment.split("=", 1)
                key = _strip_matching_quotes(raw_key).lstrip("+").strip()
                value = _strip_matching_quotes(raw_value)
                if key:
                    override_map[key] = value

            i += 1

    return override_map


def _parse_positive_int_override(*, key: str, value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(
            f"Hydra override '{key}={value}' must use an integer value in this submission wrapper"
        ) from exc

    if parsed <= 0:
        raise ValueError(f"Hydra override '{key}={value}' must be > 0")
    return parsed


def validate_grpo_megatron_scheduler_or_raise(
    overrides: list[str], *, backend: str, run_conversion_only: bool
) -> None:
    if backend != "megatron" or run_conversion_only:
        return

    override_map = _parse_hydra_override_map(overrides)
    max_steps_value = override_map.get("grpo.max_num_steps")
    if max_steps_value is None:
        return

    max_steps = _parse_positive_int_override(
        key="grpo.max_num_steps", value=max_steps_value
    )

    warmup_value = override_map.get("policy.megatron_cfg.scheduler.lr_warmup_iters")
    if warmup_value is None:
        warmup_iters = DEFAULT_MEGATRON_LR_WARMUP_ITERS
    else:
        warmup_iters = _parse_positive_int_override(
            key="policy.megatron_cfg.scheduler.lr_warmup_iters",
            value=warmup_value,
        )

    if max_steps <= warmup_iters:
        raise ValueError(
            "Invalid Megatron scheduler configuration: grpo.max_num_steps "
            f"({max_steps}) must be strictly greater than "
            f"policy.megatron_cfg.scheduler.lr_warmup_iters ({warmup_iters}). "
            "Increase --max_steps (or grpo.max_num_steps) or lower warmup with "
            "--hydra_override ++policy.megatron_cfg.scheduler.lr_warmup_iters=<int>."
        )


def _is_path_under_container_mount(path: str, mounts: list[str]) -> bool:
    for mount in mounts:
        parts = mount.split(":", 1)
        if len(parts) != 2:
            continue
        container_path = parts[1].rstrip("/")
        if not container_path:
            continue
        if path == container_path or path.startswith(f"{container_path}/"):
            return True
    return False


def check_remote_if_absolute(
    path: str | None,
    *,
    host_login: str,
    identity_file: str,
    mounts: list[str],
    port: int | None,
) -> None:
    if path is None:
        return
    if path.startswith("/"):
        if _is_path_under_container_mount(path, mounts):
            check_remote_path_exists(path, host_login, identity_file, mounts=mounts, port=port)
        else:
            print(
                "Skipping remote host existence check for container-internal absolute path: "
                f"{path}"
            )


def check_remote_paths_if_absolute(
    paths: list[str],
    *,
    host_login: str,
    identity_file: str,
    mounts: list[str],
    port: int | None,
) -> None:
    absolute_paths = [path for path in paths if path.startswith("/")]
    if absolute_paths:
        checkable_paths: list[str] = []
        for path in absolute_paths:
            if _is_path_under_container_mount(path, mounts):
                checkable_paths.append(path)
            else:
                print(
                    "Skipping remote host existence check for container-internal absolute path: "
                    f"{path}"
                )
        if checkable_paths:
            check_remote_path_exists(checkable_paths, host_login, identity_file, mounts=mounts, port=port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit NeMo-RL jobs (GRPO or Distillation)")

    parser.add_argument("--mode", choices=["grpo", "distill"], default="grpo")
    parser.add_argument("--cluster", type=str, required=True)
    parser.add_argument(
        "--project_root",
        type=str,
        default=None,
        help=(
            "Optional remote project root. If omitted, relative paths are used as-is and "
            "the container default path/runtime is used."
        ),
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="~/workspace/scripts/nemo_configs/cluster/codegen",
        help="Cluster config directory",
    )
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--add_interactive", action="store_true")
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--actor_cp", type=int, default=1)
    parser.add_argument(
        "--no-sp",
        dest="actor_sp",
        action="store_false",
        default=True,
        help="Disable Megatron sequence parallelism (enabled by default).",
    )
    parser.add_argument("--output_base_dir", type=str, required=True)
    parser.add_argument("--expname", type=str, default=None)
    parser.add_argument("--expname_suffix", type=str, default=None)
    parser.add_argument("--account", type=str, choices=["skills", "super"], default="skills")
    parser.add_argument("--num_training_jobs", type=int, default=1)
    parser.add_argument("--installation_command", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")

    # Shared override passthroughs.
    parser.add_argument("--hydra_override", action="append", default=[])
    parser.add_argument("--extra_args", type=str, default="")

    # Skills-style GRPO args.
    parser.add_argument("--actor_model", type=str, default=None)
    parser.add_argument("--prompt_data_path", type=str, default=None)
    parser.add_argument("--eval_data_path", type=str, default=None)
    parser.add_argument("--enable_wandb", action="store_true")

    # Additional skills-style training knobs with clean NeMo-RL mappings.
    parser.add_argument("--actor_lr", type=float, default=None)
    parser.add_argument("--n_prompts", type=int, default=None)
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--num_ppo_iter", type=int, default=1)
    parser.add_argument("--T", type=float, default=None)
    parser.add_argument("--max_len", type=str, default=None)
    parser.add_argument("--max_prompt_len", type=str, default=None)
    parser.add_argument("--test_freq", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val_batch_size", type=int, default=None)
    parser.add_argument("--kl_coef", type=float, default=None)

    # Existing NeMo-RL-specific GRPO args.
    parser.add_argument("--backend", choices=["fsdp", "megatron"], default="megatron")
    parser.add_argument("--save_freq", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--conversion_step", type=str, default="last")
    parser.add_argument("--average_steps", type=str, default=None)
    parser.add_argument("--remove_checkpoints_after_average", action="store_true")
    parser.add_argument("--run_conversion_only", action="store_true")
    parser.add_argument("--max_position_embeddings", type=int, default=None)
    parser.add_argument("--final_hf_path", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--with_sandbox", action="store_true")
    parser.add_argument("--local_gym_root", type=str, default=None)
    parser.add_argument(
        "--local_nemo_rl_root",
        type=str,
        default=None,
        help=(
            "Optional local NeMo-RL source tree to rsync to the cluster and mount at "
            "/opt/NeMo-RL inside the container."
        ),
    )
    parser.add_argument(
        "--gym_config_paths",
        type=str,
        default="",
        help="Comma-separated config paths relative to --local_gym_root",
    )
    parser.add_argument(
        "--grpo_entry_script",
        type=str,
        default="/opt/NeMo-RL/examples/nemo_gym/run_grpo_nemo_gym.py",
    )
    parser.add_argument(
        "--grpo_config",
        type=str,
        default="/opt/NeMo-RL/examples/nemo_gym/grpo_workplace_assistant_qwen3_0_6b.yaml",
    )

    # GRPO on-policy KL / OPD-like knobs from nemo_rl_opd/examples/configs/grpo_math_1B.yaml.
    parser.add_argument("--opd_num_prompts_per_step", type=int, default=None)
    parser.add_argument("--opd_num_generations_per_prompt", type=int, default=None)
    parser.add_argument("--opd_train_global_batch_size", type=int, default=None)
    parser.add_argument("--opd_reference_policy_kl_penalty", type=float, default=None)
    parser.add_argument("--opd_reference_policy_kl_type", choices=["k1", "k2", "k3"], default=None)
    parser.add_argument("--opd_kl_input_clamp_value", type=float, default=None)
    parser.add_argument("--opd_kl_output_clamp_value", type=float, default=None)
    parser.add_argument("--opd_use_on_policy_kl_approximation", action="store_true")
    parser.add_argument("--opd_use_importance_sampling_correction", action="store_true")
    parser.add_argument("--opd_truncated_importance_sampling_ratio", type=float, default=None)
    parser.add_argument("--opd_truncated_importance_sampling_ratio_min", type=float, default=None)
    parser.add_argument("--opd_truncated_importance_sampling_type", choices=["tis", "icepop"], default=None)
    parser.add_argument("--opd_sequence_level_importance_ratios", action="store_true")
    parser.add_argument("--opd_force_on_policy_ratio", action="store_true")
    parser.add_argument("--opd_use_kl_in_reward", action="store_true")

    # Distillation mode args (teacher/student in one wrapper via Hydra overrides).
    parser.add_argument("--student_model", type=str, default=None)
    parser.add_argument("--teacher_model", type=str, default=None)
    parser.add_argument("--distill_entry_script", type=str, default="examples/run_distillation.py")
    parser.add_argument("--distill_config", type=str, default="examples/configs/distillation_math.yaml")
    parser.add_argument("--pd_num_prompts_per_step", type=int, default=None)
    parser.add_argument("--pd_num_generations_per_prompt", type=int, default=None)
    parser.add_argument("--pd_max_steps", type=int, default=None)
    parser.add_argument("--pd_max_epochs", type=int, default=None)
    parser.add_argument("--pd_topk_logits_k", type=int, default=None)
    parser.add_argument("--pd_kl_type", choices=["forward", "reverse", "mixed"], default=None)
    parser.add_argument("--pd_mixed_kl_weight", type=float, default=None)
    parser.add_argument("--pd_zero_outside_topk", action="store_true")
    parser.add_argument("--pd_val_period", type=int, default=None)
    parser.add_argument("--pd_val_batch_size", type=int, default=None)
    parser.add_argument("--pd_max_val_samples", type=int, default=None)
    parser.add_argument("--pd_seed", type=int, default=None)
    parser.add_argument("--pd_policy_train_global_batch_size", type=int, default=None)
    parser.add_argument("--pd_policy_tp", type=int, default=None)
    parser.add_argument("--pd_policy_cp", type=int, default=None)
    parser.add_argument("--pd_teacher_tp", type=int, default=None)
    parser.add_argument("--pd_teacher_cp", type=int, default=None)
    parser.add_argument("--pd_checkpoint_dir", type=str, default=None)
    parser.add_argument("--pd_wandb_project", type=str, default=None)
    parser.add_argument("--pd_wandb_name", type=str, default=None)
    parser.add_argument(
        "--distill_backend",
        choices=["fsdp", "megatron"],
        default="megatron",
        help=(
            "Distillation training backend. Use 'megatron' to avoid DTensor-v2 worker runtime "
            "env mismatches and mirror the stable GRPO launch behavior."
        ),
    )

    return parser


def main() -> None:
    fail_on_disallowed_cli_flags(sys.argv[1:])
    args = build_parser().parse_args()

    if args.add_interactive and args.backfill:
        raise ValueError("--add_interactive and --backfill are mutually exclusive")
    if args.nodes < 1:
        raise ValueError("--nodes must be >= 1")
    if args.num_training_jobs < 1:
        raise ValueError("--num_training_jobs must be >= 1")
    if not args.output_base_dir.strip().startswith("/"):
        raise ValueError("--output_base_dir must be an absolute path")
    if args.project_root is not None:
        args.project_root = args.project_root.strip()
        if not args.project_root:
            raise ValueError("--project_root was provided but is empty")
        if not args.project_root.startswith("/"):
            raise ValueError("--project_root must be an absolute path")

    gym_config_paths_relative = parse_csv_values(args.gym_config_paths, arg_name="--gym_config_paths")
    if args.local_gym_root is not None:
        args.local_gym_root = normalize_local_dirpath(args.local_gym_root, arg_name="--local_gym_root")
    if args.local_nemo_rl_root is not None:
        args.local_nemo_rl_root = normalize_local_dirpath(
            args.local_nemo_rl_root,
            arg_name="--local_nemo_rl_root",
        )

    if gym_config_paths_relative and args.local_gym_root is None:
        raise ValueError("--gym_config_paths requires --local_gym_root")

    local_gym_config_paths: list[str] = []
    if gym_config_paths_relative:
        gym_config_paths_relative, local_gym_config_paths = resolve_relative_paths_under_root(
            gym_config_paths_relative,
            args.local_gym_root,
            arg_name="--gym_config_paths",
        )
        validate_local_gym_extension_dirs(args.local_gym_root)

    is_aider_gym = is_aider_gym_config_paths(gym_config_paths_relative)
    if is_aider_gym and not args.with_sandbox:
        raise ValueError(
            "--with_sandbox is required when using Aider Gym config paths "
            "(resources_servers/aider_benchmark or responses_api_agents/aider_benchmark)."
        )

    require_nonempty_if_set("--expname", args.expname)
    require_nonempty_if_set("--expname_suffix", args.expname_suffix)
    require_nonempty_if_set("--final_hf_path", args.final_hf_path)
    require_nonempty_if_set("--average_steps", args.average_steps)
    require_nonempty_if_set("--wandb_project", args.wandb_project)
    require_nonempty_if_set("--wandb_group", args.wandb_group)
    require_nonempty_if_set("--grpo_entry_script", args.grpo_entry_script)
    require_nonempty_if_set("--grpo_config", args.grpo_config)
    require_nonempty_if_set("--pd_checkpoint_dir", args.pd_checkpoint_dir)
    require_nonempty_if_set("--pd_wandb_project", args.pd_wandb_project)
    require_nonempty_if_set("--pd_wandb_name", args.pd_wandb_name)

    require_positive_if_set("--max_steps", args.max_steps)
    require_positive_if_set("--save_freq", args.save_freq)
    require_positive_if_set("--n_prompts", args.n_prompts)
    require_positive_if_set("--n_samples", args.n_samples)
    require_positive_if_set("--num_ppo_iter", args.num_ppo_iter)
    require_positive_if_set("--test_freq", args.test_freq)
    require_positive_if_set("--num_epochs", args.num_epochs)
    require_positive_if_set("--val_batch_size", args.val_batch_size)
    require_positive_if_set("--tp", args.tp)
    require_positive_if_set("--actor_cp", args.actor_cp)
    require_positive_if_set("--opd_num_prompts_per_step", args.opd_num_prompts_per_step)
    require_positive_if_set("--opd_num_generations_per_prompt", args.opd_num_generations_per_prompt)
    require_positive_if_set("--opd_train_global_batch_size", args.opd_train_global_batch_size)
    require_positive_if_set("--pd_num_prompts_per_step", args.pd_num_prompts_per_step)
    require_positive_if_set("--pd_num_generations_per_prompt", args.pd_num_generations_per_prompt)
    require_positive_if_set("--pd_max_steps", args.pd_max_steps)
    require_positive_if_set("--pd_max_epochs", args.pd_max_epochs)
    require_positive_if_set("--pd_topk_logits_k", args.pd_topk_logits_k)
    require_positive_if_set("--pd_val_period", args.pd_val_period)
    require_positive_if_set("--pd_val_batch_size", args.pd_val_batch_size)
    require_positive_if_set("--pd_max_val_samples", args.pd_max_val_samples)
    require_positive_if_set("--pd_policy_train_global_batch_size", args.pd_policy_train_global_batch_size)
    require_positive_if_set("--pd_policy_tp", args.pd_policy_tp)
    require_positive_if_set("--pd_policy_cp", args.pd_policy_cp)
    require_positive_if_set("--pd_teacher_tp", args.pd_teacher_tp)
    require_positive_if_set("--pd_teacher_cp", args.pd_teacher_cp)

    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed must be >= 0")
    if args.actor_lr is not None and args.actor_lr <= 0:
        raise ValueError("--actor_lr must be > 0")
    if args.T is not None and args.T <= 0:
        raise ValueError("--T must be > 0")
    if args.kl_coef is not None and args.kl_coef < 0:
        raise ValueError("--kl_coef must be >= 0")

    parsed_max_len = parse_len_k_arg(args.max_len, "max_len") if args.max_len is not None else None
    parsed_max_prompt_len = (
        parse_len_k_arg(args.max_prompt_len, "max_prompt_len") if args.max_prompt_len is not None else None
    )
    if (
        parsed_max_len is not None
        and parsed_max_prompt_len is not None
        and parsed_max_prompt_len > parsed_max_len
    ):
        raise ValueError(
            f"--max_prompt_len ({parsed_max_prompt_len}) cannot exceed --max_len ({parsed_max_len})"
        )

    if args.opd_truncated_importance_sampling_ratio is not None and args.opd_truncated_importance_sampling_ratio <= 0:
        raise ValueError("--opd_truncated_importance_sampling_ratio must be > 0")
    if args.opd_truncated_importance_sampling_ratio_min is not None and args.opd_truncated_importance_sampling_ratio_min <= 0:
        raise ValueError("--opd_truncated_importance_sampling_ratio_min must be > 0")
    if args.pd_mixed_kl_weight is not None and not (0.0 <= args.pd_mixed_kl_weight <= 1.0):
        raise ValueError("--pd_mixed_kl_weight must be between 0 and 1")

    local_grpo_config_source = resolve_existing_local_filepath(args.grpo_config) if args.mode == "grpo" else None

    if args.mode == "grpo":
        if args.actor_model is None:
            raise ValueError("--actor_model is required when --mode grpo")
        if args.prompt_data_path is None:
            raise ValueError("--prompt_data_path is required when --mode grpo")
        if args.eval_data_path is None:
            raise ValueError("--eval_data_path is required when --mode grpo")
        if args.project_root is None and not args.grpo_entry_script.strip().startswith("/"):
            raise ValueError(
                "--grpo_entry_script must be absolute when --project_root is not set. "
                "Either pass an absolute path (recommended for container defaults) or set --project_root."
            )
        if (
            args.project_root is None
            and not args.grpo_config.strip().startswith("/")
            and local_grpo_config_source is None
        ):
            raise ValueError(
                "--grpo_config must be absolute when --project_root is not set, unless it points to an existing local file. "
                "Either pass a local file path, an absolute container path, or set --project_root."
            )
        if args.student_model is not None or args.teacher_model is not None:
            raise ValueError("--student_model/--teacher_model are only for --mode distill")
    elif args.mode == "distill":
        if args.student_model is None or args.teacher_model is None:
            raise ValueError("--student_model and --teacher_model are required when --mode distill")
        if args.actor_model is not None or args.prompt_data_path is not None or args.eval_data_path is not None:
            raise ValueError("--actor_model/--prompt_data_path/--eval_data_path are only for --mode grpo")

    args.config_dir = os.path.expanduser(args.config_dir)
    cluster_config = get_cluster_config(args.cluster, args.config_dir)
    partition = process_partition(
        args.partition,
        cluster_config,
        args.add_interactive,
        backfill=args.backfill,
        cluster=args.cluster,
    )

    if args.account == "skills":
        cluster_config["account"] = "llmservice_nemo_reasoning"
    elif args.account == "super":
        cluster_config["account"] = "llmservice_nemotron_super"
    else:
        raise ValueError(f"Unsupported account: {args.account}")

    cluster_config_existence_checks(cluster_config, "nemo-rl")

    host_login, port = extract_cluster_login(cluster_config)
    identity_file = cluster_config["ssh_tunnel"]["identity"]
    mounts = cluster_config["mounts"]

    sandbox_container_source = None
    sandbox_container = None
    if args.with_sandbox:
        sandbox_container_source = "cluster-default"
        if is_aider_gym:
            lustre_home_dir = get_lustre_home_fullpath(host_login, identity_file, port=port)
            sandbox_container = convert_to_mounted_path(
                AIDER_SANDBOX_CONTAINER,
                lustre_home_dir=lustre_home_dir,
            )
            if not sandbox_container.startswith('/'):
                raise ValueError(
                    f"Resolved Aider sandbox container path is not absolute: {sandbox_container}"
                )
            cluster_config["containers"]["sandbox"] = sandbox_container
            sandbox_container_source = "aider-override"

        cluster_config_existence_checks(cluster_config, "sandbox")
        sandbox_container = str(cluster_config["containers"]["sandbox"])

    if args.project_root is not None:
        check_remote_path_exists(args.project_root, host_login, identity_file, mounts=mounts, port=port)

    if args.mode == "grpo":
        check_remote_if_absolute(
            args.actor_model,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        check_remote_if_absolute(
            args.prompt_data_path,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        check_remote_if_absolute(
            args.eval_data_path,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        if parsed_max_len is not None:
            model_max_position_embeddings = get_model_max_position_embeddings(
                host_login=host_login,
                identity_file=identity_file,
                mounts=mounts,
                model_path=args.actor_model,
                port=port,
            )
            if parsed_max_len > model_max_position_embeddings:
                raise ValueError(
                    "Invalid context length configuration: "
                    f"--max_len ({parsed_max_len}) exceeds model max_position_embeddings "
                    f"({model_max_position_embeddings}) from {args.actor_model}/config.json."
                )
        grpo_entry_script = resolve_remote_path(args.grpo_entry_script, args.project_root)
        grpo_config = resolve_remote_path(args.grpo_config, args.project_root)
        check_remote_if_absolute(
            grpo_entry_script,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        if local_grpo_config_source is None:
            check_remote_if_absolute(
                grpo_config,
                host_login=host_login,
                identity_file=identity_file,
                mounts=mounts,
                port=port,
            )
    else:
        check_remote_if_absolute(
            args.student_model,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        check_remote_if_absolute(
            args.teacher_model,
            host_login=host_login,
            identity_file=identity_file,
            mounts=mounts,
            port=port,
        )
        grpo_entry_script = None
        grpo_config = None

    num_gpus = resolve_num_gpus(args.cluster, partition, args.gpus)
    world_size = args.nodes * num_gpus

    if args.mode == "grpo" and args.n_prompts is not None:
        if args.n_prompts % args.num_ppo_iter != 0:
            raise ValueError(
                f"--n_prompts ({args.n_prompts}) must be divisible by --num_ppo_iter ({args.num_ppo_iter})"
            )
        if args.n_prompts % world_size != 0:
            raise ValueError(
                f"--n_prompts ({args.n_prompts}) must be divisible by world size "
                f"(--nodes * --gpus = {args.nodes} * {num_gpus} = {world_size})"
            )
        if args.n_samples is not None:
            prompts_per_update = args.n_prompts // args.num_ppo_iter
            effective_batch = prompts_per_update * args.n_samples
            if effective_batch < world_size:
                raise ValueError(
                    "Derived effective batch must cover world size: "
                    f"({args.n_prompts} // {args.num_ppo_iter}) * {args.n_samples} = {effective_batch} "
                    f"< {world_size}"
                )

    if args.expname is not None:
        expname = args.expname.strip()
    elif args.mode == "grpo":
        expname = f"rl_{sanitize_expname_component(get_model_expname(args.actor_model))}"
        if args.max_steps is not None:
            expname += f"_steps-{args.max_steps}"
    else:
        student_tag = sanitize_expname_component(args.student_model.split("/")[-1])
        teacher_tag = sanitize_expname_component(args.teacher_model.split("/")[-1])
        expname = f"pd_{student_tag}_from_{teacher_tag}"
        if args.pd_max_steps is not None:
            expname += f"_steps-{args.pd_max_steps}"

    if args.expname_suffix is not None:
        expname += f"_{sanitize_expname_component(args.expname_suffix.strip())}"

    output_dir = f"{args.output_base_dir.rstrip('/')}/{expname}"
    resolved_output_dir = get_unmounted_remote_path(cluster_config["mounts"], output_dir)
    if not args.dry_run:
        run_ssh_command(
            f"mkdir -p {shlex.quote(resolved_output_dir)}",
            host_login,
            identity_file,
            port=port,
        )

    remote_gym_sync_dir = None
    container_gym_sync_dir = None
    gym_rsync_cmd: list[str] | None = None
    gym_rsync_cmd_str = None
    remote_nemo_rl_sync_dir = None
    container_nemo_rl_sync_dir = None
    nemo_rl_rsync_cmd: list[str] | None = None
    nemo_rl_rsync_cmd_str = None
    nemo_rl_mount = None
    local_grpo_config_rsync_cmd: list[str] | None = None
    local_grpo_config_rsync_cmd_str = None
    synced_local_grpo_config = None
    generated_gym_installation_command = None
    effective_installation_command = args.installation_command

    needs_shared_sync_dir = bool(gym_config_paths_relative) or local_grpo_config_source is not None
    if needs_shared_sync_dir:
        remote_gym_sync_dir = f"{resolved_output_dir.rstrip('/')}/gym_sync"
        container_gym_sync_dir = f"{output_dir.rstrip('/')}/gym_sync"

    if gym_config_paths_relative:
        gym_rsync_cmd = build_rsync_command(
            local_dir=args.local_gym_root,
            remote_dir=remote_gym_sync_dir,
            host_login=host_login,
            identity_file=identity_file,
            port=port,
        )
        gym_rsync_cmd_str = format_command(gym_rsync_cmd)
        generated_gym_installation_command = build_gym_overlay_installation_command(container_gym_sync_dir)
        effective_installation_command = combine_installation_commands(
            generated_gym_installation_command,
            args.installation_command,
        )

        if args.dry_run:
            print(f"DRY RUN: would reset remote gym sync directory: {remote_gym_sync_dir}")
            print(f"DRY RUN: would rsync local Gym root with command: {gym_rsync_cmd_str}")
        else:
            reset_remote_dir(
                remote_gym_sync_dir,
                host_login=host_login,
                identity_file=identity_file,
                port=port,
            )
            print(f"Running Gym sync command: {gym_rsync_cmd_str}")
            run_local_command(gym_rsync_cmd)

    if args.local_nemo_rl_root is not None:
        remote_nemo_rl_sync_dir = f"{resolved_output_dir.rstrip('/')}/nemo_rl_sync"
        container_nemo_rl_sync_dir = f"{output_dir.rstrip('/')}/nemo_rl_sync"
        nemo_rl_rsync_cmd = build_rsync_command(
            local_dir=args.local_nemo_rl_root,
            remote_dir=remote_nemo_rl_sync_dir,
            host_login=host_login,
            identity_file=identity_file,
            port=port,
        )
        nemo_rl_rsync_cmd_str = format_command(nemo_rl_rsync_cmd)
        nemo_rl_mount = f"{remote_nemo_rl_sync_dir}:/opt/NeMo-RL"

        existing_opt_nemo_mount = None
        for mount in cluster_config["mounts"]:
            mount_parts = mount.split(":", 1)
            if len(mount_parts) == 2 and mount_parts[1] == "/opt/NeMo-RL":
                existing_opt_nemo_mount = mount
                break

        if existing_opt_nemo_mount is not None and existing_opt_nemo_mount != nemo_rl_mount:
            raise ValueError(
                "Refusing to overwrite existing /opt/NeMo-RL mount "
                f"'{existing_opt_nemo_mount}' with '{nemo_rl_mount}'."
            )

        if existing_opt_nemo_mount is None:
            cluster_config["mounts"].append(nemo_rl_mount)

        if args.dry_run:
            print(f"DRY RUN: would reset remote NeMo-RL sync directory: {remote_nemo_rl_sync_dir}")
            print(f"DRY RUN: would rsync local NeMo-RL root with command: {nemo_rl_rsync_cmd_str}")
            print(f"DRY RUN: would append container mount: {nemo_rl_mount}")
        else:
            reset_remote_dir(
                remote_nemo_rl_sync_dir,
                host_login=host_login,
                identity_file=identity_file,
                port=port,
            )
            print(f"Running NeMo-RL sync command: {nemo_rl_rsync_cmd_str}")
            run_local_command(nemo_rl_rsync_cmd)

    if local_grpo_config_source is not None:
        local_grpo_config_dirname = "submitted_configs"
        local_grpo_config_name = Path(local_grpo_config_source).name
        remote_local_grpo_config_dir = f"{remote_gym_sync_dir.rstrip('/')}/{local_grpo_config_dirname}"
        container_local_grpo_config_dir = f"{container_gym_sync_dir.rstrip('/')}/{local_grpo_config_dirname}"

        local_grpo_config_rsync_cmd = build_rsync_file_to_remote_dir_command(
            local_file=local_grpo_config_source,
            remote_dir=remote_local_grpo_config_dir,
            host_login=host_login,
            identity_file=identity_file,
            port=port,
        )
        local_grpo_config_rsync_cmd_str = format_command(local_grpo_config_rsync_cmd)
        synced_local_grpo_config = f"{container_local_grpo_config_dir}/{local_grpo_config_name}"

        if args.dry_run:
            print(f"DRY RUN: would ensure remote config sync directory: {remote_local_grpo_config_dir}")
            print(f"DRY RUN: would rsync local GRPO config with command: {local_grpo_config_rsync_cmd_str}")
        else:
            run_ssh_command(
                f"mkdir -p {shlex.quote(remote_local_grpo_config_dir)}",
                host_login,
                identity_file,
                port=port,
            )
            print(f"Running local GRPO config sync command: {local_grpo_config_rsync_cmd_str}")
            run_local_command(local_grpo_config_rsync_cmd)

        grpo_config = synced_local_grpo_config

    if args.mode == "grpo":
        explicit_overrides: list[str] = []
        explicit_values: dict[str, str] = {}
        explicit_sources: dict[str, str] = {}

        if args.max_steps is not None:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="grpo.max_num_steps",
                value=args.max_steps,
                source="--max_steps",
            )
        add_explicit_override(
            explicit_overrides,
            explicit_values,
            explicit_sources,
            key="checkpointing.save_period",
            value=args.save_freq,
            source="--save_freq",
        )
        if gym_config_paths_relative:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="++env.should_use_nemo_gym",
                value=True,
                source="internal",
            )
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="++env.should_use_penguin",
                value=False,
                source="internal",
            )
            joined_gym_config_paths = f"[{','.join(gym_config_paths_relative)}]"
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="++env.nemo_gym.config_paths",
                value=joined_gym_config_paths,
                source="--gym_config_paths",
            )

        for key, value, source in [
            ("policy.tensor_model_parallel_size", args.tp, "--tp"),
            ("policy.megatron_cfg.tensor_model_parallel_size", args.tp, "--tp"),
            ("policy.generation.vllm_cfg.tensor_parallel_size", args.tp, "--tp"),
            ("policy.context_parallel_size", args.actor_cp, "--actor_cp"),
            ("policy.megatron_cfg.context_parallel_size", args.actor_cp, "--actor_cp"),
            ("policy.megatron_cfg.sequence_parallel", args.actor_sp, "--no-sp"),
            ("policy.lr", args.actor_lr, "--actor_lr"),
            ("grpo.num_prompts_per_step", args.n_prompts, "--n_prompts"),
            ("grpo.num_generations_per_prompt", args.n_samples, "--n_samples"),
            ("policy.generation.temperature", args.T, "--T"),
            ("grpo.val_period", args.test_freq, "--test_freq"),
            ("grpo.max_num_epochs", args.num_epochs, "--num_epochs"),
            ("grpo.seed", args.seed, "--seed"),
            ("grpo.val_batch_size", args.val_batch_size, "--val_batch_size"),
            ("loss_fn.reference_policy_kl_penalty", args.kl_coef, "--kl_coef"),
        ]:
            if value is not None:
                add_explicit_override(
                    explicit_overrides,
                    explicit_values,
                    explicit_sources,
                    key=key,
                    value=value,
                    source=source,
                )

        derived_prompts_per_update = None
        derived_policy_train_global_batch_size = None
        if args.n_prompts is not None and args.n_samples is not None:
            derived_prompts_per_update = args.n_prompts // args.num_ppo_iter
            derived_policy_train_global_batch_size = derived_prompts_per_update * args.n_samples
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="policy.train_global_batch_size",
                value=derived_policy_train_global_batch_size,
                source="--n_prompts/--n_samples/--num_ppo_iter",
            )

        if parsed_max_len is not None:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="policy.max_total_sequence_length",
                value=parsed_max_len,
                source="--max_len",
            )
        if parsed_max_prompt_len is not None:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="data.max_input_seq_length",
                value=parsed_max_prompt_len,
                source="--max_prompt_len",
            )

        for key, value, source in [
            ("grpo.num_prompts_per_step", args.opd_num_prompts_per_step, "--opd_num_prompts_per_step"),
            (
                "grpo.num_generations_per_prompt",
                args.opd_num_generations_per_prompt,
                "--opd_num_generations_per_prompt",
            ),
            ("policy.train_global_batch_size", args.opd_train_global_batch_size, "--opd_train_global_batch_size"),
            (
                "loss_fn.reference_policy_kl_penalty",
                args.opd_reference_policy_kl_penalty,
                "--opd_reference_policy_kl_penalty",
            ),
            (
                "loss_fn.reference_policy_kl_type",
                args.opd_reference_policy_kl_type,
                "--opd_reference_policy_kl_type",
            ),
            ("loss_fn.kl_input_clamp_value", args.opd_kl_input_clamp_value, "--opd_kl_input_clamp_value"),
            ("loss_fn.kl_output_clamp_value", args.opd_kl_output_clamp_value, "--opd_kl_output_clamp_value"),
            (
                "loss_fn.truncated_importance_sampling_ratio",
                args.opd_truncated_importance_sampling_ratio,
                "--opd_truncated_importance_sampling_ratio",
            ),
            (
                "loss_fn.truncated_importance_sampling_ratio_min",
                args.opd_truncated_importance_sampling_ratio_min,
                "--opd_truncated_importance_sampling_ratio_min",
            ),
            (
                "loss_fn.truncated_importance_sampling_type",
                args.opd_truncated_importance_sampling_type,
                "--opd_truncated_importance_sampling_type",
            ),
        ]:
            if value is not None:
                add_explicit_override(
                    explicit_overrides,
                    explicit_values,
                    explicit_sources,
                    key=key,
                    value=value,
                    source=source,
                )

        if args.opd_use_on_policy_kl_approximation:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="loss_fn.use_on_policy_kl_approximation",
                value=True,
                source="--opd_use_on_policy_kl_approximation",
            )
        if args.opd_use_importance_sampling_correction:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="loss_fn.use_importance_sampling_correction",
                value=True,
                source="--opd_use_importance_sampling_correction",
            )
        if args.opd_sequence_level_importance_ratios:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="loss_fn.sequence_level_importance_ratios",
                value=True,
                source="--opd_sequence_level_importance_ratios",
            )
        if args.opd_force_on_policy_ratio:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="loss_fn.force_on_policy_ratio",
                value=True,
                source="--opd_force_on_policy_ratio",
            )
        if args.opd_use_kl_in_reward:
            add_explicit_override(
                explicit_overrides,
                explicit_values,
                explicit_sources,
                key="loss_fn.use_kl_in_reward",
                value=True,
                source="--opd_use_kl_in_reward",
            )

        raw_overrides = list(args.hydra_override) + parse_extra_args_overrides(args.extra_args)
        assert_no_penguin_overrides_when_gym_sync(
            raw_overrides,
            gym_config_paths_relative=gym_config_paths_relative,
        )
        assert_no_raw_override_conflicts(explicit_values, explicit_sources, raw_overrides)
        overrides = explicit_overrides + raw_overrides

        validate_grpo_megatron_scheduler_or_raise(
            overrides,
            backend=args.backend,
            run_conversion_only=args.run_conversion_only,
        )

        merged_override_str = " ".join(overrides)
        wandb_project = args.wandb_project if args.wandb_project is not None else f"siddjain-grpo_{expname}"

        print("=== NeMo-RL GRPO Submission ===")
        print(f"cluster={args.cluster}")
        print(f"partition={partition}")
        print(f"actor_model={args.actor_model}")
        print(f"prompt_data_path={args.prompt_data_path}")
        print(f"eval_data_path={args.eval_data_path}")
        print(f"output_base_dir={args.output_base_dir}")
        print(f"output_dir={output_dir}")
        print(f"project_root={args.project_root if args.project_root is not None else '<container-default>'}")
        print(f"num_nodes={args.nodes}")
        print(f"num_gpus={num_gpus}")
        print(f"num_ppo_iter={args.num_ppo_iter}")
        if derived_prompts_per_update is not None:
            print(f"derived_prompts_per_update={derived_prompts_per_update}")
            print(f"derived_policy_train_global_batch_size={derived_policy_train_global_batch_size}")
        else:
            print("derived_policy_train_global_batch_size=<not-derived>")
        print(f"backend={args.backend}")
        print(f"tp={args.tp}")
        print(f"actor_cp={args.actor_cp}")
        print(f"sequence_parallel={args.actor_sp}")
        print(f"enable_wandb={args.enable_wandb}")
        print(f"with_sandbox={args.with_sandbox}")
        print(f"is_aider_gym={is_aider_gym}")
        if args.with_sandbox:
            print(f"sandbox_container_source={sandbox_container_source}")
            print(f"sandbox_container={sandbox_container}")
        print(f"grpo_entry_script={grpo_entry_script}")
        print(f"grpo_config={grpo_config}")
        print(f"num_training_jobs={args.num_training_jobs} (chained)")
        print(f"run_conversion_only={args.run_conversion_only}")
        if gym_config_paths_relative:
            print(f"local_gym_root={args.local_gym_root}")
            print(f"resolved_local_gym_config_files={local_gym_config_paths}")
            print(f"gym_sync_dir_host={remote_gym_sync_dir}")
            print(f"gym_sync_dir_container={container_gym_sync_dir}")
            print(f"gym_rsync_command={gym_rsync_cmd_str}")
            print(f"generated_gym_installation_command={generated_gym_installation_command}")
            print(f"effective_installation_command={effective_installation_command}")
        if args.local_nemo_rl_root is not None:
            print(f"local_nemo_rl_root={args.local_nemo_rl_root}")
            print(f"nemo_rl_sync_dir_host={remote_nemo_rl_sync_dir}")
            print(f"nemo_rl_sync_dir_container={container_nemo_rl_sync_dir}")
            print(f"nemo_rl_rsync_command={nemo_rl_rsync_cmd_str}")
            print(f"nemo_rl_mount={nemo_rl_mount}")
        if local_grpo_config_source is not None:
            print(f"local_grpo_config_source={local_grpo_config_source}")
            print(f"synced_local_grpo_config={synced_local_grpo_config}")
            print(f"local_grpo_config_rsync_command={local_grpo_config_rsync_cmd_str}")
        print(f"merged_hydra_overrides={merged_override_str}")
        print("Expected log globs:")
        print(f"- {output_dir}/training-logs/{expname}-grpo-*_sbatch.log")
        print(f"- {output_dir}/training-logs/ray-*-head.log")
        print(f"- {output_dir}/training-logs/ray-*-job.log")
        print(f"- {output_dir}/training-logs/ray-*-worker-*.log")

        if effective_installation_command:
            effective_installation_command = (
                "export PYTHONPATH=${PYTHONPATH:-} && " + effective_installation_command
            )

        kwargs = dict(
            ctx=wrap_arguments(merged_override_str),
            cluster=cluster_config,
            config_dir=None,
            output_dir=output_dir,
            final_hf_path=args.final_hf_path,
            expname=expname,
            hf_model=args.actor_model,
            training_data=args.prompt_data_path,
            validation_data=args.eval_data_path,
            grpo_entry_script=grpo_entry_script,
            grpo_config=grpo_config,
            num_nodes=args.nodes,
            num_gpus=num_gpus,
            dependent_jobs=args.num_training_jobs - 1,
            conversion_step=args.conversion_step,
            average_steps=args.average_steps,
            remove_checkpoints_after_average=args.remove_checkpoints_after_average,
            run_conversion_only=args.run_conversion_only,
            wandb_project=wandb_project,
            wandb_group=args.wandb_group,
            disable_wandb=not args.enable_wandb,
            partition=partition,
            backend=args.backend,
            with_sandbox=args.with_sandbox,
            installation_command=effective_installation_command,
            dry_run=args.dry_run,
            max_position_embeddings=args.max_position_embeddings,
        )
        grpo_log_dir = f"{output_dir}/logs"
        kwargs["log_dir"] = grpo_log_dir
        set_cluster_job_dir_from_log_dir(cluster_config, grpo_log_dir)
        exp = grpo_nemo_rl(**kwargs)
        if exp is not None:
            record_job_set_from_experiment(
                exp=exp,
                cluster_name=args.cluster,
                cluster_config=cluster_config,
                launcher="grpo_nemo_rl",
                dry_run=args.dry_run,
                metadata={
                    "script": "nemo_rl/nemo_rl_gym_submit.py",
                    "mode": args.mode,
                    "num_training_jobs": args.num_training_jobs,
                    "nodes": args.nodes,
                },
                source_script=__file__,
            )
        return

    distill_entry_script = resolve_remote_path(args.distill_entry_script, args.project_root)
    distill_config = resolve_remote_path(args.distill_config, args.project_root)
    check_remote_if_absolute(
        distill_entry_script,
        host_login=host_login,
        identity_file=identity_file,
        mounts=mounts,
        port=port,
    )
    check_remote_if_absolute(
        distill_config,
        host_login=host_login,
        identity_file=identity_file,
        mounts=mounts,
        port=port,
    )

    raw_overrides = list(args.hydra_override) + parse_extra_args_overrides(args.extra_args)
    raw_override_map = _parse_hydra_override_map(raw_overrides)
    assert_no_penguin_overrides_when_gym_sync(
        raw_overrides,
        gym_config_paths_relative=gym_config_paths_relative,
    )
    overrides = list(raw_overrides)
    add_hydra_override(overrides, "policy.model_name", args.student_model)
    add_hydra_override(overrides, "teacher.model_name", args.teacher_model)
    add_hydra_override(overrides, "cluster.num_nodes", args.nodes)
    add_hydra_override(overrides, "cluster.gpus_per_node", num_gpus)

    checkpoint_dir = args.pd_checkpoint_dir if args.pd_checkpoint_dir is not None else f"{output_dir}/checkpoints"
    add_hydra_override(overrides, "checkpointing.checkpoint_dir", checkpoint_dir)
    add_hydra_override(overrides, "logger.log_dir", f"{output_dir}/logger")
    if gym_config_paths_relative:
        add_hydra_override(overrides, "++env.should_use_nemo_gym", True)
        add_hydra_override(overrides, "++env.should_use_penguin", False)
        add_hydra_override(overrides, "++env.nemo_gym.config_paths", f"[{','.join(gym_config_paths_relative)}]")

    for key, value in [
        ("distillation.num_prompts_per_step", args.pd_num_prompts_per_step),
        ("distillation.num_generations_per_prompt", args.pd_num_generations_per_prompt),
        ("distillation.max_num_steps", args.pd_max_steps),
        ("distillation.max_num_epochs", args.pd_max_epochs),
        ("distillation.topk_logits_k", args.pd_topk_logits_k),
        ("loss_fn.kl_type", args.pd_kl_type),
        ("loss_fn.mixed_kl_weight", args.pd_mixed_kl_weight),
        ("distillation.val_period", args.pd_val_period),
        ("distillation.val_batch_size", args.pd_val_batch_size),
        ("distillation.max_val_samples", args.pd_max_val_samples),
        ("distillation.seed", args.pd_seed),
        ("policy.train_global_batch_size", args.pd_policy_train_global_batch_size),
        ("policy.dtensor_cfg.tensor_parallel_size", args.pd_policy_tp),
        ("policy.dtensor_cfg.context_parallel_size", args.pd_policy_cp),
        ("teacher.dtensor_cfg.tensor_parallel_size", args.pd_teacher_tp),
        ("teacher.dtensor_cfg.context_parallel_size", args.pd_teacher_cp),
    ]:
        if value is not None:
            add_hydra_override(overrides, key, value)

    effective_num_prompts_per_step: int | None = args.pd_num_prompts_per_step
    if effective_num_prompts_per_step is None:
        raw_prompts = raw_override_map.get("distillation.num_prompts_per_step")
        if raw_prompts is not None:
            effective_num_prompts_per_step = _parse_positive_int_override(
                key="distillation.num_prompts_per_step",
                value=raw_prompts,
            )

    effective_num_generations_per_prompt: int | None = args.pd_num_generations_per_prompt
    if effective_num_generations_per_prompt is None:
        raw_generations = raw_override_map.get("distillation.num_generations_per_prompt")
        if raw_generations is not None:
            effective_num_generations_per_prompt = _parse_positive_int_override(
                key="distillation.num_generations_per_prompt",
                value=raw_generations,
            )

    effective_prompts_batch_size: int | None = None
    if (
        effective_num_prompts_per_step is not None
        and effective_num_generations_per_prompt is not None
    ):
        effective_prompts_batch_size = (
            effective_num_prompts_per_step * effective_num_generations_per_prompt
        )

    explicit_policy_train_global_batch_size: int | None = (
        args.pd_policy_train_global_batch_size
    )
    if explicit_policy_train_global_batch_size is None:
        raw_policy_tgbs = raw_override_map.get("policy.train_global_batch_size")
        if raw_policy_tgbs is not None:
            explicit_policy_train_global_batch_size = _parse_positive_int_override(
                key="policy.train_global_batch_size",
                value=raw_policy_tgbs,
            )

    if (
        effective_prompts_batch_size is not None
        and explicit_policy_train_global_batch_size is not None
        and (effective_prompts_batch_size % explicit_policy_train_global_batch_size != 0)
    ):
        raise ValueError(
            "Invalid distillation batch configuration: "
            "effective prompts batch size "
            f"(distillation.num_prompts_per_step * distillation.num_generations_per_prompt = "
            f"{effective_prompts_batch_size}) is not divisible by "
            f"policy.train_global_batch_size ({explicit_policy_train_global_batch_size})."
        )

    derived_policy_train_global_batch_size: int | None = None
    if (
        effective_prompts_batch_size is not None
        and explicit_policy_train_global_batch_size is None
    ):
        derived_policy_train_global_batch_size = effective_prompts_batch_size
        add_hydra_override(
            overrides,
            "policy.train_global_batch_size",
            derived_policy_train_global_batch_size,
        )

    if args.distill_backend == "megatron":
        # Match GRPO's stable Megatron backend routing for training workers.
        add_hydra_override(overrides, "policy.dtensor_cfg.enabled", False)
        add_hydra_override(overrides, "policy.megatron_cfg.enabled", True)
        add_hydra_override(overrides, "teacher.dtensor_cfg.enabled", False)
        add_hydra_override(overrides, "teacher.megatron_cfg.enabled", True)
        add_hydra_override(overrides, "policy.optimizer", "None")
        add_hydra_override(overrides, "policy.dynamic_batching.enabled", False)
    else:
        add_hydra_override(overrides, "policy.dtensor_cfg.enabled", True)
        add_hydra_override(overrides, "policy.megatron_cfg.enabled", False)
        add_hydra_override(overrides, "teacher.dtensor_cfg.enabled", True)
        add_hydra_override(overrides, "teacher.megatron_cfg.enabled", False)

    if args.pd_zero_outside_topk:
        add_hydra_override(overrides, "loss_fn.zero_outside_topk", True)

    wandb_project = args.pd_wandb_project if args.pd_wandb_project is not None else args.wandb_project
    wandb_name = args.pd_wandb_name if args.pd_wandb_name is not None else args.wandb_group
    if not args.enable_wandb:
        add_hydra_override(overrides, "logger.wandb_enabled", False)
    else:
        if wandb_project is not None:
            add_hydra_override(overrides, "logger.wandb.project", wandb_project)
        if wandb_name is not None:
            add_hydra_override(overrides, "logger.wandb.name", wandb_name)

    command_tokens = ["uv", "run", "--active", "python", distill_entry_script, "--config", distill_config, *overrides]
    command_body = " ".join(shlex.quote(tok) for tok in command_tokens)
    if args.project_root is not None:
        command = f"cd {shlex.quote(args.project_root)} && {command_body}"
    else:
        command = command_body
    log_dir = f"{output_dir}/training-logs"

    print("=== NeMo-RL Distillation Submission ===")
    print(f"cluster={args.cluster}")
    print(f"partition={partition}")
    print(f"student_model={args.student_model}")
    print(f"teacher_model={args.teacher_model}")
    print(f"output_base_dir={args.output_base_dir}")
    print(f"output_dir={output_dir}")
    print(f"project_root={args.project_root if args.project_root is not None else '<container-default>'}")
    print(f"num_nodes={args.nodes}")
    print(f"num_gpus={num_gpus}")
    print(f"enable_wandb={args.enable_wandb}")
    print(f"with_sandbox={args.with_sandbox}")
    print(f"is_aider_gym={is_aider_gym}")
    print(f"distill_backend={args.distill_backend}")
    if args.with_sandbox:
        print(f"sandbox_container_source={sandbox_container_source}")
        print(f"sandbox_container={sandbox_container}")
    if gym_config_paths_relative:
        print(f"local_gym_root={args.local_gym_root}")
        print(f"resolved_local_gym_config_files={local_gym_config_paths}")
        print(f"gym_sync_dir_host={remote_gym_sync_dir}")
        print(f"gym_sync_dir_container={container_gym_sync_dir}")
        print(f"gym_rsync_command={gym_rsync_cmd_str}")
        print(f"generated_gym_installation_command={generated_gym_installation_command}")
        print(f"effective_installation_command={effective_installation_command}")
    if args.local_nemo_rl_root is not None:
        print(f"local_nemo_rl_root={args.local_nemo_rl_root}")
        print(f"nemo_rl_sync_dir_host={remote_nemo_rl_sync_dir}")
        print(f"nemo_rl_sync_dir_container={container_nemo_rl_sync_dir}")
        print(f"nemo_rl_rsync_command={nemo_rl_rsync_cmd_str}")
        print(f"nemo_rl_mount={nemo_rl_mount}")
    print(f"distill_entry_script={distill_entry_script}")
    print(f"distill_config={distill_config}")
    if effective_prompts_batch_size is not None:
        print(
            "effective_prompts_batch_size="
            f"{effective_prompts_batch_size} "
            "(distillation.num_prompts_per_step * distillation.num_generations_per_prompt)"
        )
    else:
        print("effective_prompts_batch_size=<not-derived>")
    if derived_policy_train_global_batch_size is not None:
        print(
            "derived_policy_train_global_batch_size="
            f"{derived_policy_train_global_batch_size}"
        )
    else:
        print("derived_policy_train_global_batch_size=<not-derived>")
    print(f"command={command}")
    print("Expected log globs:")
    print(f"- {log_dir}/main_{expname}*_srun.log")
    print(f"- {log_dir}/server_{expname}*_srun.log")
    print(f"- {log_dir}/sandbox_{expname}*_srun.log")
    print(f"- {log_dir}/{expname}*_sbatch.log")
    print(f"- {log_dir}/ray-*-head.log")
    print(f"- {log_dir}/ray-*-job.log")
    print(f"- {log_dir}/ray-*-worker-*.log")

    ray_template = cluster_config.get("ray_template", None)
    distill_container = cluster_config["containers"].get("nemo-rl", "nemo-rl")
    wrapped_command = (
        "export HYDRA_FULL_ERROR=1 && "
        "export PYTHONPATH=/opt/NeMo-RL:/nemo_run/code:${PYTHONPATH:-} && "
        "export UV_PROJECT=/opt/NeMo-RL && "
        "cd /opt/NeMo-RL && "
        f"{command.strip()} "
    )

    set_cluster_job_dir_from_log_dir(cluster_config, log_dir)
    with get_exp(expname, cluster_config) as exp:
        prev_tasks = None
        for _ in range(args.num_training_jobs):
            task = add_task(
                exp,
                cmd=wrapped_command,
                task_name=expname,
                log_dir=log_dir,
                container=distill_container,
                cluster_config=cluster_config,
                partition=partition,
                with_sandbox=args.with_sandbox,
                task_dependencies=prev_tasks,
                num_gpus=num_gpus,
                num_nodes=args.nodes,
                num_tasks=1,
                sbatch_kwargs={},
                installation_command=effective_installation_command,
                with_ray=True,
                ray_template=ray_template,
            )
            prev_tasks = [task]
        run_exp(exp, cluster_config, dry_run=args.dry_run)

    if exp is not None:
        record_job_set_from_experiment(
            exp=exp,
            cluster_name=args.cluster,
            cluster_config=cluster_config,
            launcher="run_cmd",
            dry_run=args.dry_run,
            metadata={
                "script": "nemo_rl/nemo_rl_gym_submit.py",
                "mode": args.mode,
                "num_training_jobs": args.num_training_jobs,
                "nodes": args.nodes,
            },
            source_script=__file__,
        )


if __name__ == "__main__":
    main()
