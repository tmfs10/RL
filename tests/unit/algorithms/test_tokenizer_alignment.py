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

import torch

from nemo_rl.algorithms.tokenizer_alignment import TokenizerAlignment


class SimpleTokenizer:
    def __init__(
        self,
        *,
        decode_map: dict[int, str],
        encode_map: dict[str, list[int]],
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
        pad_token_id: int | None = 0,
    ) -> None:
        self.decode_map = decode_map
        self.encode_map = encode_map
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.pad_token_id = pad_token_id

    def __len__(self) -> int:
        return len(self.decode_map)

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return "".join(self.decode_map[token_id] for token_id in token_ids)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_attention_mask: bool = False,
        return_tensors: str | None = None,
    ) -> dict[str, torch.Tensor | list[int]]:
        del add_special_tokens, return_attention_mask
        token_ids = self.encode_map.get(text, [])
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([token_ids], dtype=torch.int64)}
        return {"input_ids": token_ids}


def test_project_teacher_topk_tracks_unmatched_mass():
    teacher_tokenizer = SimpleTokenizer(
        decode_map={0: "a", 1: "ab", 2: "<eos>"},
        encode_map={"a": [0], "ab": [1], "<eos>": [2]},
        eos_token_id=2,
    )
    student_tokenizer = SimpleTokenizer(
        decode_map={0: "a", 1: "b", 2: "<eos>", 3: "ab"},
        encode_map={
            "a": [0],
            "ab": [0, 1],  # multi-token in student tokenizer => unmatched
            "<eos>": [2],
        },
        eos_token_id=2,
    )

    alignment = TokenizerAlignment(
        student_tokenizer=student_tokenizer,
        teacher_tokenizer=teacher_tokenizer,
    )

    teacher_topk_logits = torch.tensor([[[3.0, 1.0, 2.0]]], dtype=torch.float32)
    teacher_topk_indices = torch.tensor([[[0, 1, 2]]], dtype=torch.int64)
    projected = alignment.project_teacher_topk(
        teacher_topk_logits=teacher_topk_logits,
        teacher_topk_indices=teacher_topk_indices,
    )

    teacher_probs = torch.softmax(teacher_topk_logits, dim=-1)
    unmatched_expected = teacher_probs[..., 1]

    assert projected["topk_indices"].tolist() == [[[0, 0, 2]]]
    assert projected["topk_probs"].shape == teacher_topk_logits.shape
    assert torch.allclose(projected["topk_probs"][..., 1], torch.zeros_like(unmatched_expected))
    assert torch.allclose(projected["unmatched_prob"], unmatched_expected)

    total_mass = projected["topk_probs"].sum(dim=-1) + projected["unmatched_prob"]
    assert torch.allclose(total_mass, torch.ones_like(total_mass))


def test_project_teacher_topk_for_uld_outputs_fallback_indices():
    teacher_tokenizer = SimpleTokenizer(
        decode_map={0: "a", 1: "ab", 2: "<eos>"},
        encode_map={"a": [0], "ab": [1], "<eos>": [2]},
        eos_token_id=2,
    )
    student_tokenizer = SimpleTokenizer(
        decode_map={0: "a", 1: "b", 2: "<eos>", 3: "ab"},
        encode_map={
            "a": [0],
            "ab": [0, 1],  # multi-token in student tokenizer => unmatched
            "<eos>": [2],
        },
        eos_token_id=2,
    )

    alignment = TokenizerAlignment(
        student_tokenizer=student_tokenizer,
        teacher_tokenizer=teacher_tokenizer,
    )
    teacher_topk_logits = torch.tensor([[[3.0, 1.0, 2.0]]], dtype=torch.float32)
    teacher_topk_indices = torch.tensor([[[0, 1, 2]]], dtype=torch.int64)

    projected = alignment.project_teacher_topk_for_uld(
        teacher_topk_logits=teacher_topk_logits,
        teacher_topk_indices=teacher_topk_indices,
    )

    assert projected["mapped_indices"].tolist() == [[[0, -1, 2]]]
    assert projected["fallback_indices"].tolist() == [[0]]
    assert torch.allclose(
        projected["topk_probs"].sum(dim=-1), torch.ones((1, 1), dtype=torch.float32)
    )
