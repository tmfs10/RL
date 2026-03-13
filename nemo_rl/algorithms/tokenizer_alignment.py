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

from typing import TypedDict

import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

TokenizerType = PreTrainedTokenizerBase


class AlignedTeacherTopk(TypedDict):
    """Projected teacher top-k tensors in student token-id space."""

    topk_indices: torch.Tensor
    topk_probs: torch.Tensor
    unmatched_prob: torch.Tensor


class AlignedTeacherTopkForULD(TypedDict):
    """Teacher support projected for ULD loss computation."""

    mapped_indices: torch.Tensor
    topk_probs: torch.Tensor
    fallback_indices: torch.Tensor


class TokenizerAlignment:
    """Align teacher token IDs to student token IDs for distillation."""

    UNSET_VALUE = -2
    UNMATCHED_VALUE = -1

    def __init__(
        self,
        *,
        student_tokenizer: TokenizerType,
        teacher_tokenizer: TokenizerType,
    ) -> None:
        self.student_tokenizer = student_tokenizer
        self.teacher_tokenizer = teacher_tokenizer
        self._teacher_to_student = torch.full(
            (len(teacher_tokenizer),),
            fill_value=self.UNSET_VALUE,
            dtype=torch.int64,
        )
        if self.student_tokenizer.eos_token_id is not None:
            self._default_fallback_student_token_id = int(
                self.student_tokenizer.eos_token_id
            )
        elif self.student_tokenizer.pad_token_id is not None:
            self._default_fallback_student_token_id = int(
                self.student_tokenizer.pad_token_id
            )
        else:
            self._default_fallback_student_token_id = 0

    def _map_special_token(self, token_id: int) -> int | None:
        # Keep well-known control tokens aligned when both tokenizers expose them.
        if (
            self.teacher_tokenizer.eos_token_id is not None
            and token_id == self.teacher_tokenizer.eos_token_id
            and self.student_tokenizer.eos_token_id is not None
        ):
            return int(self.student_tokenizer.eos_token_id)
        if (
            self.teacher_tokenizer.bos_token_id is not None
            and token_id == self.teacher_tokenizer.bos_token_id
            and self.student_tokenizer.bos_token_id is not None
        ):
            return int(self.student_tokenizer.bos_token_id)
        if (
            self.teacher_tokenizer.pad_token_id is not None
            and token_id == self.teacher_tokenizer.pad_token_id
            and self.student_tokenizer.pad_token_id is not None
        ):
            return int(self.student_tokenizer.pad_token_id)
        return None

    def _compute_teacher_to_student_token(self, token_id: int) -> int:
        special_token_match = self._map_special_token(token_id)
        if special_token_match is not None:
            return special_token_match

        try:
            token_text = self.teacher_tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except Exception:
            return self.UNMATCHED_VALUE
        if not token_text:
            return self.UNMATCHED_VALUE

        student_ids = self.student_tokenizer(
            token_text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        if len(student_ids) != 1:
            return self.UNMATCHED_VALUE

        return int(student_ids[0])

    def map_teacher_indices_to_student(
        self,
        teacher_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Map teacher token IDs to student token IDs (or -1 for unmatched)."""
        if teacher_indices.numel() == 0:
            return teacher_indices.to(torch.int64)

        unique_ids = torch.unique(teacher_indices.cpu().to(torch.int64))
        max_id = int(unique_ids.max().item())
        if max_id >= self._teacher_to_student.numel():
            pad_len = max_id + 1 - self._teacher_to_student.numel()
            self._teacher_to_student = torch.nn.functional.pad(
                self._teacher_to_student,
                (0, pad_len),
                mode="constant",
                value=self.UNSET_VALUE,
            )
        ids_to_compute = unique_ids[
            self._teacher_to_student[unique_ids] == self.UNSET_VALUE
        ]
        for token_id in ids_to_compute.tolist():
            self._teacher_to_student[token_id] = self._compute_teacher_to_student_token(
                token_id
            )

        return self._teacher_to_student[teacher_indices.cpu().to(torch.int64)]

    def project_teacher_topk(
        self,
        *,
        teacher_topk_logits: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
    ) -> AlignedTeacherTopk:
        """Project teacher top-k support into student token-id space.

        Returns matched support probabilities (same K as teacher top-k) plus
        per-position unmatched probability mass.
        """
        mapped_indices = self.map_teacher_indices_to_student(teacher_topk_indices)
        teacher_probs = torch.softmax(teacher_topk_logits.to(torch.float32), dim=-1)

        unmatched_mask = mapped_indices < 0
        unmatched_prob = (teacher_probs * unmatched_mask.to(teacher_probs.dtype)).sum(
            dim=-1
        )

        topk_probs = teacher_probs.masked_fill(unmatched_mask, 0.0)
        topk_indices = mapped_indices.masked_fill(unmatched_mask, 0)

        return {
            "topk_indices": topk_indices.to(torch.int64),
            "topk_probs": topk_probs,
            "unmatched_prob": unmatched_prob,
        }

    def project_teacher_topk_for_uld(
        self,
        *,
        teacher_topk_logits: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
    ) -> AlignedTeacherTopkForULD:
        """Project teacher support into student-id space for ULD loss."""
        mapped_indices = self.map_teacher_indices_to_student(teacher_topk_indices)
        teacher_probs = torch.softmax(teacher_topk_logits.to(torch.float32), dim=-1)

        mapped_indices = mapped_indices.to(device=teacher_probs.device)
        matched_mask = mapped_indices >= 0

        # Choose a deterministic fallback token per position for unmatched collapse.
        fallback_scores = teacher_probs.masked_fill(
            ~matched_mask, torch.finfo(teacher_probs.dtype).min
        )
        fallback_argmax = fallback_scores.argmax(dim=-1, keepdim=True)
        fallback_from_matched = mapped_indices.gather(-1, fallback_argmax).squeeze(-1)

        has_matched = matched_mask.any(dim=-1)
        fallback_default = torch.full_like(
            fallback_from_matched, self._default_fallback_student_token_id
        )
        fallback_indices = torch.where(
            has_matched, fallback_from_matched, fallback_default
        )

        return {
            "mapped_indices": mapped_indices.to(torch.int64),
            "topk_probs": teacher_probs,
            "fallback_indices": fallback_indices.to(torch.int64),
        }
