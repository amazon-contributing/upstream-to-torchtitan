# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.experiments.graph_trainer import simple_fsdp


class ChunkedLossWrapperWithParamGrads(ChunkedLossWrapper):
    """ChunkedLossWrapper variant that exposes sharded lm_head param grads as
    explicit autograd outputs of the returned loss tensor, so outer
    ``torch.autograd.grad(loss, [hidden_states, *lm_head.parameters()])``
    returns real grads instead of relying on ``param.grad`` side effects.

    Designed for graph_trainer, where the chunk loop's per-chunk
    ``param.grad`` side-effect writes don't survive the captured graph and
    replay therefore produces all-zero param grads. Compatible with both
    outer ``loss.backward()`` and ``torch.autograd.grad`` consumers.

    SimpleFSDP: the base class coalesces lm_head communication through the
    FSDP2 ``FSDPModule`` API, which a SimpleFSDP-parametrized lm_head does not
    have. Without it, every chunk all-gathers the lm_head weight in forward and
    reduce-scatters the full unsharded lm_head gradient in backward, so
    ``num_chunks`` chunks cost ``num_chunks`` times the lm_head communication.
    For a SimpleFSDP lm_head this class instead gathers each parameter once,
    runs the chunks on the gathered copy, and reduces the accumulated
    gradient once with the same reduction SimpleFSDP's backward would use.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        pass

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_valid_tokens: float | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        lm_head = self.lm_head
        assert lm_head is not None, "Set lm_head before calling ChunkedLossWrapper"
        parametrizations = _simple_fsdp_parametrizations(lm_head)
        if not parametrizations:
            return super().__call__(pred, labels, global_valid_tokens, **loss_inputs)
        if not pred.requires_grad:
            return super().__call__(pred, labels, global_valid_tokens, **loss_inputs)

        # Gather each SimpleFSDP parameter once and run every chunk against the
        # gathered copy. Chunk backwards accumulate the lm_head gradient in
        # fp32 (as the per-chunk reduce-scatters did) into a zero-stride leaf,
        # with no collective; the accumulated gradient is reduced once below.
        sharded_params = _sharded_params(lm_head, parametrizations)
        grad_sinks: dict[str, torch.Tensor] = {}
        replacements = {}
        for name, param in sharded_params.items():
            with torch.no_grad():
                gathered = parametrizations[name](param)
            sink = (
                gathered.new_zeros((), dtype=torch.float32)
                .expand(gathered.shape)
                .detach()
                .requires_grad_(param.requires_grad)
            )
            grad_sinks[name] = sink
            replacements[name] = functools.partial(_GatheredParam.apply, sink, gathered)

        with _swap_parameters(lm_head, replacements):
            loss, metrics = super().__call__(
                pred, labels, global_valid_tokens, **loss_inputs
            )

        reduced_grads = {}
        for name, sink in grad_sinks.items():
            if sink.grad is None:
                continue
            reduced_grads[name] = parametrizations[name].reduce_unsharded_grad(
                sink.grad, sharded_params[name]
            )
            sink.grad = None
        if not reduced_grads:
            return loss, metrics
        # The base class already returned a loss whose backward routes the
        # hidden-state gradient. Route the reduced lm_head gradients through a
        # second identity Function so outer ``torch.autograd.grad`` and
        # ``loss.backward()`` both see them.
        names = list(reduced_grads)
        loss = _AttachParamGrads.apply(
            loss,
            len(names),
            *[reduced_grads[n] for n in names],
            *[sharded_params[n] for n in names],
        )
        return loss, metrics

    @staticmethod
    def _gradient_backprop(
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        total_loss: torch.Tensor,
        lm_head: nn.Module,
        fsdp_enabled: bool,
    ) -> torch.Tensor:
        if lm_head.__dict__.get(_GATHERED_ONCE, False):
            # SimpleFSDP path: the lm_head grads were accumulated outside the
            # parameters and are attached by ``__call__`` after reduction.
            return _ChunkedLossWrapperWithParamGrads.apply(
                hidden_states, accumulated_grad, total_loss, lm_head, False
            )
        return _ChunkedLossWrapperWithParamGrads.apply(
            hidden_states,
            accumulated_grad,
            total_loss,
            lm_head,
            fsdp_enabled,
            *lm_head.parameters(),
        )


def _simple_fsdp_parametrizations(
    module: nn.Module,
) -> dict[str, simple_fsdp.ReplicateComputation]:
    """Return ``module``'s own SimpleFSDP parametrizations, keyed by param name."""
    parametrizations = module.__dict__.get("_simple_fsdp_parametrizations", {})
    params = module._parameters
    return {
        name: p
        for name, p in parametrizations.items()
        if isinstance(p, simple_fsdp.ReplicateComputation)
        and isinstance(param := params.get(name), DTensor)
        and p.device_mesh.ndim == param.device_mesh.ndim
        and not p.full_dtensor
    }


def _sharded_params(
    module: nn.Module, parametrizations: dict[str, simple_fsdp.ReplicateComputation]
) -> dict[str, DTensor]:
    """Return the sharded DTensor parameters behind ``parametrizations``."""
    params = {}
    for name in parametrizations:
        param = module._parameters[name]
        assert isinstance(param, DTensor)
        params[name] = param
    return params


# Set on the lm_head while ``__call__`` runs the chunks on gathered parameters.
_GATHERED_ONCE = "_chunked_loss_gathered_once"


@contextlib.contextmanager
def _swap_parameters(
    module: nn.Module, replacements: dict[str, Callable[[], torch.Tensor]]
) -> Generator[None, None, None]:
    """Temporarily serve ``module.<name>`` from ``replacements[name]()``
    instead of the SimpleFSDP parametrization, without touching
    ``module._parameters``.

    Args:
        module: a SimpleFSDP-parametrized module.
        replacements: maps a parameter name to a function returning the tensor
            to use in its place.

    Yields:
        None.
    """
    store = module.__dict__["_simple_fsdp_parametrizations"]
    saved = {name: store[name] for name in replacements}
    for name, make_tensor in replacements.items():
        store[name] = lambda _param, f=make_tensor: f()
    module.__dict__[_GATHERED_ONCE] = True
    try:
        yield
    finally:
        store.update(saved)
        del module.__dict__[_GATHERED_ONCE]


class _GatheredParam(torch.autograd.Function):
    """Return the already-gathered ``weight``; send its gradient to ``sink``.

    ``sink`` is an fp32 leaf with the gathered shape, so the chunk backwards
    accumulate the lm_head gradient in fp32 even when ``weight`` is bf16.
    """

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, sink: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return weight

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # pyrefly: ignore[bad-override]
        return grad.float(), None


class _AttachParamGrads(torch.autograd.Function):
    """Identity on ``loss`` whose backward returns precomputed parameter grads.

    Args (packed): loss, num_params, *grads, *params. ``params`` are inputs
    only so autograd routes ``grads`` to them; their values are not used.
    """

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, loss: torch.Tensor, num_params: int, *args: torch.Tensor):
        ctx.num_params = num_params
        ctx.save_for_backward(*args[:num_params])
        return loss.view_as(loss)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        grads = ctx.saved_tensors
        return (grad_output, None, *[None] * ctx.num_params, *grads)


class _ChunkedLossWrapperWithParamGrads(torch.autograd.Function):
    """Like ``_DecoderOutputGradientBackProp`` but also plumbs sharded grads
    for the lm_head parameters out as explicit autograd outputs, so outer
    ``torch.autograd.grad(loss, [hidden_states, *lm_head.parameters()])``
    returns correct grads instead of relying on ``param.grad`` side effects.

    Forward is invoked *after* the chunked ``chunk_loss.backward()`` loop has
    populated each lm_head param's sharded ``.grad`` (via FSDP's last-chunk
    reduce-scatter). Forward captures those grads, clears ``.grad``, and
    disables grad sync — so that outer ``loss.backward()`` consumers, whose
    AccumulateGrad would otherwise (a) double-add onto ``.grad`` and (b)
    re-fire FSDP's reduce-scatter on already-sharded data, get clean
    behavior. Backward queues a callback to restore grad sync after the
    engine drains the rest of the backward graph.

    Outer ``torch.autograd.grad`` consumers bypass AccumulateGrad entirely
    and just receive the saved sharded grads directly.
    """

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        accumulated_h_grad: torch.Tensor,
        total_loss: torch.Tensor,
        lm_head: nn.Module,
        fsdp_enabled: bool,
        *lm_params: torch.Tensor,
    ) -> torch.Tensor:
        # The chunk loop above already populated each lm_head param's
        # ``.grad`` with the correctly sharded value via the FSDP last-chunk
        # post-accumulate-grad hook (reduce-scatter). Capture those grads
        # into saved_tensors so backward ca route them as autograd outputs
        # for the lm_head param inputs of this Function. Additionally, we need
        # following changes:
        # 1. We need to clear ``.grad`` so a subsequent outer ``loss.backward()`` doesn't
        # double-add when AccumulateGrad fires on those params with our returned grads.
        # 2. We need to disable FSDP grad sync on lm_head: outer .backward() would
        # otherwise re-fire the post-accumulate-grad hook on already-sharded
        # data. The restore is queued in backward() below.
        sharded_param_grads = [p.grad.detach() for p in lm_params]
        for p in lm_params:
            p.grad = None
        if fsdp_enabled:
            lm_head.set_requires_gradient_sync(False, recurse=False)
        ctx.save_for_backward(accumulated_h_grad, *sharded_param_grads)
        ctx.lm_head = lm_head
        ctx.fsdp_enabled = fsdp_enabled
        return total_loss.detach().clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        saved = ctx.saved_tensors
        accumulated_h_grad = saved[0]
        param_grads = saved[1:]
        if ctx.fsdp_enabled:
            # Restore FSDP grad sync that forward() disabled. Use
            # queue_callback to defer the restore until the engine drains
            # the rest of the backward graph — including each lm_head
            # param's AccumulateGrad firing on the grads we return below.
            # If we restored here (synchronously, before returning), the
            # first AccumulateGrad would see sync=True and try to
            # reduce-scatter our already-sharded grad → wrong result.
            lm_head = ctx.lm_head
            torch.autograd.Variable._execution_engine.queue_callback(
                lambda: lm_head.set_requires_gradient_sync(True, recurse=False)
            )
        return (
            accumulated_h_grad,
            None,
            None,
            None,
            None,
            *param_grads,
        )
