# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.profiler import profile, ProfilerActivity
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import TestCase

from torchtitan.components.loss import ChunkedLossWrapper, IGNORE_INDEX
from torchtitan.experiments.graph_trainer.chunked_loss import (
    ChunkedLossWrapperWithParamGrads,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    MixedPrecisionPolicy,
)


class _FakeDecoder(nn.Module):
    """Minimal Decoder-like model for testing ChunkedLossWrapperWithParamGrads."""

    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.layers = nn.ModuleDict()
        self.tok_embeddings = None
        self.norm = None

    def forward(self, tokens, skip_lm_head=False):
        if skip_lm_head:
            return tokens
        return self.output(tokens)


def _make_model_and_loss(dim, vocab_size, num_chunks=4, with_param_grads=False):
    model = _FakeDecoder(dim, vocab_size)
    loss_cls = (
        ChunkedLossWrapperWithParamGrads if with_param_grads else ChunkedLossWrapper
    )
    chunked_loss = loss_cls(loss_cls.Config(num_chunks=num_chunks))
    chunked_loss.lm_head = model.output
    return model, chunked_loss


def _chunked_loss_and_grads(model, chunked_loss, hidden_states, labels, gvt):
    h = hidden_states.detach().requires_grad_(True)
    loss, _ = chunked_loss(h, labels, gvt)
    if isinstance(chunked_loss, ChunkedLossWrapperWithParamGrads):
        h_grad, w_grad = torch.autograd.grad(loss, [h, model.output.weight])
    else:
        loss.backward()
        h_grad = h.grad
        w_grad = model.output.weight.grad
    return loss, h_grad.clone(), w_grad.clone()


class TestChunkedLossWrapperWithParamGrads(TestCase):
    def test_config_builds_param_grads_loss(self):
        loss = ChunkedLossWrapperWithParamGrads.Config(num_chunks=4).build()
        self.assertIsInstance(loss, ChunkedLossWrapperWithParamGrads)
        self.assertEqual(loss.num_chunks, 4)

    def test_bitwise_equal_with_chunked_loss(self):
        for seq_len, num_chunks in ((8, 4), (4, 4)):
            with self.subTest(seq_len=seq_len, num_chunks=num_chunks):
                torch.manual_seed(42)
                B, D, V = 2, 32, 64
                labels = torch.randint(0, V, (B, seq_len))
                global_valid_tokens = float((labels != IGNORE_INDEX).sum().item())
                hidden_states = torch.randn(B, seq_len, D)

                model_a, loss_a_fn = _make_model_and_loss(D, V, num_chunks)
                model_b, loss_b_fn = _make_model_and_loss(
                    D, V, num_chunks, with_param_grads=True
                )
                model_b.output.load_state_dict(model_a.output.state_dict())

                loss_a, h_grad_a, w_grad_a = _chunked_loss_and_grads(
                    model_a, loss_a_fn, hidden_states, labels, global_valid_tokens
                )
                loss_b, h_grad_b, w_grad_b = _chunked_loss_and_grads(
                    model_b, loss_b_fn, hidden_states, labels, global_valid_tokens
                )

                self.assertEqual(loss_b, loss_a)
                self.assertEqual(h_grad_b, h_grad_a)
                self.assertEqual(w_grad_b, w_grad_a)

    def test_does_not_touch_dot_grad(self):
        torch.manual_seed(0)
        B, L, D, V = 2, 8, 32, 64
        model, chunked_loss = _make_model_and_loss(D, V, with_param_grads=True)
        h = torch.randn(B, L, D, requires_grad=True)
        labels = torch.randint(0, V, (B, L))
        loss, _ = chunked_loss(h, labels)
        torch.autograd.grad(loss, [h, model.output.weight])
        self.assertIsNone(h.grad)  # pyrefly: ignore[missing-attribute]
        self.assertIsNone(
            model.output.weight.grad
        )  # pyrefly: ignore[missing-attribute]


class TestChunkedLossWithParamGradsSimpleFSDP(MultiProcessTestCase):
    """Under SimpleFSDP the lm_head is gathered once and its gradient reduced
    once per step, and the result matches an unchunked reference."""

    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def _init_pg(self) -> None:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{self.file_name}",
            world_size=self.world_size,
            rank=self.rank,
        )

    def _chunked_and_reference(
        self, num_chunks: int, mp_policy: MixedPrecisionPolicy | None
    ):
        mesh = init_device_mesh("cpu", (self.world_size,), mesh_dim_names=("fsdp",))
        B, L, D, V = 1, 16, 32, 64
        torch.manual_seed(0)
        lm_head = nn.Linear(D, V, bias=False)
        reference = nn.Linear(D, V, bias=False)
        reference.load_state_dict(lm_head.state_dict())
        data_parallel(lm_head, mesh, "fully_shard", mp_policy=mp_policy)
        loss_fn = ChunkedLossWrapperWithParamGrads(
            ChunkedLossWrapperWithParamGrads.Config(num_chunks=num_chunks)
        )
        loss_fn.set_lm_head(lm_head)

        compute_dtype = mp_policy.param_dtype if mp_policy else None
        torch.manual_seed(1 + self.rank)
        hidden = torch.randn(B, L, D, dtype=compute_dtype or torch.float32)
        labels = torch.randint(0, V, (B, L))
        global_valid_tokens = float(B * L * self.world_size)

        sharded_weight = lm_head._parameters["weight"]
        assert isinstance(sharded_weight, DTensor)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            h = hidden.clone().requires_grad_(True)
            loss, _ = loss_fn(h, labels, global_valid_tokens)
            h_grad, w_grad = torch.autograd.grad(loss, [h, sharded_weight])
        assert isinstance(w_grad, DTensor)
        events = prof.events()
        assert events is not None
        op_counts = Counter(event.name for event in events)
        num_reduce_scatters = op_counts["_c10d_functional::reduce_scatter_tensor"]
        num_all_gathers = op_counts["_c10d_functional::all_gather_into_tensor"]

        # Unchunked, unsharded reference on this rank's tokens; summing the
        # per-rank weight grads gives the data-parallel weight grad.
        h_ref = hidden.clone().requires_grad_(True)
        weight = reference.weight
        if compute_dtype is not None:
            weight = weight.to(compute_dtype)
        logits = F.linear(h_ref, weight).float()
        loss_ref = (
            F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
            / global_valid_tokens
        )
        h_grad_ref, w_grad_ref = torch.autograd.grad(
            loss_ref, [h_ref, reference.weight]
        )
        dist.all_reduce(w_grad_ref)
        w_grad_ref_local = w_grad_ref.chunk(self.world_size)[self.rank]
        return (
            loss,
            loss_ref,
            h_grad,
            h_grad_ref,
            w_grad,
            w_grad_ref_local,
            num_reduce_scatters,
            num_all_gathers,
        )

    def test_one_gather_and_one_reduce_scatter_per_step(self) -> None:
        self._init_pg()
        for num_chunks in (1, 4):
            (
                loss,
                loss_ref,
                h_grad,
                h_grad_ref,
                w_grad,
                w_grad_ref,
                num_rs,
                num_ag,
            ) = self._chunked_and_reference(num_chunks, mp_policy=None)
            self.assertEqual(num_rs, 1, f"num_chunks={num_chunks}")
            self.assertEqual(num_ag, 1, f"num_chunks={num_chunks}")
            torch.testing.assert_close(loss, loss_ref)
            torch.testing.assert_close(h_grad, h_grad_ref)
            self.assertIsInstance(w_grad, DTensor)
            self.assertEqual(w_grad.placements, (Shard(0),))
            torch.testing.assert_close(w_grad.to_local(), w_grad_ref)
        dist.destroy_process_group()

    def test_bf16_params_reduce_in_fp32(self) -> None:
        self._init_pg()
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        (
            _,
            _,
            h_grad,
            h_grad_ref,
            w_grad,
            w_grad_ref,
            num_rs,
            _,
        ) = self._chunked_and_reference(4, mp_policy=policy)
        self.assertEqual(num_rs, 1)
        self.assertEqual(w_grad.dtype, torch.float32)
        torch.testing.assert_close(w_grad.to_local(), w_grad_ref, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(h_grad, h_grad_ref)
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
