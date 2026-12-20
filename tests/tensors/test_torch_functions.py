# DanLing
# Copyright (C) 2022-Present  DanLing

# This file is part of DanLing.

# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0 or later
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0

# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

import itertools
import math
import operator
import warnings
from functools import partial
from itertools import accumulate

import pytest
import torch
from torch.nn import functional as F

from danling.tensors import NestedTensor
from tests.tensors.utils import FLOAT_DTYPES, assert_close, low_precision_cuda_tolerances, nested_rand, ragged_shapes

NT = NestedTensor


@pytest.fixture
def packed_sequence():
    def create(lengths, width=4):
        template = NT([torch.zeros(length, width) for length in lengths])
        values = torch.randn(sum(lengths), width, requires_grad=True)
        return template.packed_with_lengths(values, torch.tensor(lengths)), values

    return create


class TestDiff:
    @pytest.mark.parametrize("order", [0, 1, 2, 6])
    @pytest.mark.parametrize("boundaries", [False, True])
    def test_ragged_values_and_gradients(self, order, boundaries):
        parts = [torch.randn(length, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        refs = [part.detach().clone().requires_grad_() for part in parts]
        before = torch.randn(2, 1, dtype=torch.float64, requires_grad=True) if boundaries else None
        after = torch.randn(2, 1, dtype=torch.float64, requires_grad=True) if boundaries else None
        ref_before = before.detach().clone().requires_grad_() if boundaries else None
        ref_after = after.detach().clone().requires_grad_() if boundaries else None
        result = torch.diff(NT(parts, ragged_dims=(0,)), n=order, prepend=before, append=after)
        expected = [
            torch.diff(
                part,
                n=order,
                prepend=ref_before[i] if boundaries else None,
                append=ref_after[i] if boundaries else None,
            )
            for i, part in enumerate(refs)
        ]
        torch.testing.assert_close(result.unbind(), expected)
        variables = (*parts, before, after) if boundaries and order else tuple(parts)
        references = (*refs, ref_before, ref_after) if boundaries and order else tuple(refs)
        actual_grad = torch.autograd.grad(sum(part.square().sum() for part in result.unbind()), variables)
        expected_grad = torch.autograd.grad(sum(part.square().sum() for part in expected), references)
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_boolean_and_static_axis_compilation(self, device, backend):
        parts = [
            torch.tensor([[True, False, True], [False, False, True]], device=device),
            torch.tensor([[True, True, False]], device=device),
        ]
        source = NT(parts, ragged_dims=(0,))
        run = torch.compile(lambda value: value.diff(dim=-1), backend=backend, dynamic=True, fullgraph=True)
        torch.testing.assert_close(run(source).unbind(), [part.diff(dim=-1) for part in parts])

    def test_batch_second(self):
        parts = [torch.randn(n, 3, dtype=torch.double, requires_grad=True) for n in (3, 5)]
        source = NT(parts, ragged_dims=(0,), batch_first=False)
        output = torch.diff(source, dim=0, out=None)
        expected = [part.diff(dim=0) for part in parts]
        torch.testing.assert_close(output.unbind(1), expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts, retain_graph=True),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )

    def test_zero_order_copy(self):
        parts = [torch.randn(n, 3) for n in (3, 5)]
        source = NT(parts, ragged_dims=(0,), batch_first=False)
        output = torch.diff(source, n=0, dim=100)
        torch.testing.assert_close(output.unbind(1), parts)
        output.add_(1)
        torch.testing.assert_close(source.unbind(1), parts)
        torch.testing.assert_close(output.unbind(1), [part + 1 for part in parts])

    @pytest.mark.parametrize("boundary", ["prepend", "append"])
    @pytest.mark.parametrize("dim,error", [(100, IndexError), (0, RuntimeError)])
    def test_boundary_errors(self, boundary, dim, error):
        source = NT([torch.ones(3, 3), torch.ones(5, 3)], ragged_dims=(0,), batch_first=False)
        with pytest.raises(error):
            torch.diff(source, n=0, dim=dim, **{boundary: torch.tensor(0.0)})

    @pytest.mark.parametrize("order,dim,error", [(1, -4, IndexError), (-1, 0, RuntimeError)])
    def test_argument_errors(self, order, dim, error):
        source = NT([torch.ones(3, 3), torch.ones(5, 3)], ragged_dims=(0,), batch_first=False)
        with pytest.raises(error):
            torch.diff(source, n=order, dim=dim)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("order", [1, 6])
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_static_axis_gradients(self, device, batch_first, order, backend):
        parts = [torch.randn(length, 4, device=device, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
        run = torch.compile(
            lambda value: torch.diff(input=value, dim=-1, n=order), backend=backend, dynamic=True, fullgraph=True
        )
        output = run(source).unbind(dim=0 if batch_first else 1)
        expected = [part.diff(dim=-1, n=order) for part in parts]
        torch.testing.assert_close(output, expected)
        actual_grad = torch.autograd.grad(sum(x.square().sum() for x in output), parts, retain_graph=True)
        expected_grad = torch.autograd.grad(sum(x.square().sum() for x in expected), parts)
        torch.testing.assert_close(actual_grad, expected_grad)

    @staticmethod
    def _check_derivatives(output, expected, variables, references, batch_first=True):
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), variables),
            torch.autograd.grad(sum(value.square().sum() for value in expected), references),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize(
        "batch_first,order,boundaries,width",
        [(True, 2, False, 3), (False, 6, True, 3), (True, 2, True, 0)],
        ids=["sequence", "batch-second", "empty-features"],
    )
    def test_dynamic_sequence(self, device, backend, batch_first, order, boundaries, width):
        dim = 1 if batch_first else 0
        run = torch.compile(
            lambda x, b, a: torch.diff(x, n=order, dim=dim, prepend=b, append=a),
            backend=backend,
            dynamic=True,
            fullgraph=True,
        )
        for lengths in ((3, 5), (0, 2)):
            parts = [torch.randn(n, width, device=device, dtype=torch.double, requires_grad=True) for n in lengths]
            refs = [part.detach().clone().requires_grad_() for part in parts]
            before = after = None
            ref_before = ref_after = [None, None]
            variables, references = tuple(parts), tuple(refs)
            if boundaries:
                shape = (2, 1, width) if batch_first else (1, 2, width)
                before, after = (
                    torch.randn(shape, device=device, dtype=torch.double, requires_grad=True) for _ in range(2)
                )
                rb, ra = (value.detach().clone().requires_grad_() for value in (before, after))
                ref_before = list(rb.unbind(0 if batch_first else 1))
                ref_after = list(ra.unbind(0 if batch_first else 1))
                variables, references = (*parts, before, after), (*refs, rb, ra)
            output = run(NT(parts, ragged_dims=(0,), batch_first=batch_first), before, after)
            expected = [
                torch.diff(part, n=order, dim=0, prepend=b, append=a) for part, b, a in zip(refs, ref_before, ref_after)
            ]
            self._check_derivatives(output, expected, variables, references, batch_first)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize(
        "boundary", [None, "dense", "nested"], ids=["permuted", "dense-boundaries", "nt-boundaries"]
    )
    def test_dynamic_ragged_boundaries(self, device, backend, boundary):
        ragged, axis = ((1, 0), 1) if boundary is None else ((0, 1), 0)
        run = torch.compile(
            lambda x, b, a: torch.diff(x, n=2, dim=axis + 1, prepend=b, append=a),
            backend=backend,
            dynamic=True,
            fullgraph=True,
        )
        for lengths in ((3, 5), (0, 2)):
            columns = (2, 4)
            parts = [
                torch.randn(n, c, device=device, dtype=torch.double, requires_grad=True)
                for n, c in zip(lengths, columns)
            ]
            refs = [part.detach().clone().requires_grad_() for part in parts]
            before = after = None
            ref_before = ref_after = [None, None]
            variables, references = tuple(parts), tuple(refs)
            if boundary == "dense":
                before, after = (
                    torch.randn(2, 1, 4, device=device, dtype=torch.double, requires_grad=True) for _ in range(2)
                )
                rb, ra = (value.detach().clone().requires_grad_() for value in (before, after))
                ref_before, ref_after = ([value[i, :, :c] for i, c in enumerate(columns)] for value in (rb, ra))
                variables, references = (*parts, before, after), (*refs, rb, ra)
            elif boundary == "nested":
                bp = [
                    torch.randn(n, c, device=device, dtype=torch.double, requires_grad=True)
                    for n, c in zip((1, 2), columns)
                ]
                ap = [torch.randn(1, c, device=device, dtype=torch.double, requires_grad=True) for c in columns]
                ref_before, ref_after = (
                    [part.detach().clone().requires_grad_() for part in values] for values in (bp, ap)
                )
                before, after = NT(bp, ragged_dims=(1, 0)), NT(ap)
                variables, references = (*parts, *bp, *ap), (*refs, *ref_before, *ref_after)
            output = run(NT(parts, ragged_dims=ragged), before, after)
            expected = [
                torch.diff(part, n=2, dim=axis, prepend=b, append=a) for part, b, a in zip(refs, ref_before, ref_after)
            ]
            self._check_derivatives(output, expected, variables, references)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_dynamic_feature_boundaries(self, device, backend):
        run = torch.compile(
            lambda x, b, a: torch.diff(x, n=2, dim=2, prepend=b, append=a),
            backend=backend,
            dynamic=True,
            fullgraph=True,
        )
        for lengths in ((3, 5), (0, 2)):
            parts = [torch.randn(n, 3, device=device, dtype=torch.double, requires_grad=True) for n in lengths]
            refs = [part.detach().clone().requires_grad_() for part in parts]
            bp = [
                torch.randn(n, p, device=device, dtype=torch.double, requires_grad=True)
                for n, p in zip(lengths, (1, 2))
            ]
            rb = [part.detach().clone().requires_grad_() for part in bp]
            after = torch.randn(2, max(lengths), 1, device=device, dtype=torch.double, requires_grad=True)
            ra = after.detach().clone().requires_grad_()
            output = run(NT(parts, ragged_dims=(0,)), NT(bp), after)
            expected = [
                torch.diff(part, n=2, dim=1, prepend=b, append=ra[i, :n])
                for i, (part, b, n) in enumerate(zip(refs, rb, lengths))
            ]
            self._check_derivatives(output, expected, (*parts, *bp, after), (*refs, *rb, ra))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.float64, torch.complex64])
    def test_ragged_dtypes(self, device, backend, dtype):
        differentiable = dtype.is_floating_point or dtype.is_complex
        parts = [
            (
                torch.randn(n, 3, device=device, dtype=dtype, requires_grad=True)
                if differentiable
                else (torch.arange(n * 3, device=device).reshape(n, 3).square() * 37).to(dtype)
            )
            for n in (1, 4)
        ]
        if dtype == torch.float64:
            with torch.no_grad():
                parts[0].fill_(float("nan"))
        refs = [value.detach().clone().requires_grad_(differentiable) for value in parts]
        run = torch.compile(lambda value: value.diff(n=2, dim=1), backend=backend, dynamic=True, fullgraph=True)
        output = run(NT(parts, ragged_dims=(0,)))
        expected = [value.diff(n=2, dim=0) for value in refs]
        torch.testing.assert_close(output.unbind(), expected)
        if differentiable:
            torch.testing.assert_close(
                torch.autograd.grad(output.values().abs().square().sum(), parts),
                torch.autograd.grad(sum(value.abs().square().sum() for value in expected), refs),
            )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize(
        "case", ["sequence", "multi", "batch-second", "uniform", "boundaries", "mixed", "zero-features", "empty"]
    )
    def test_batch(self, device, backend, case):
        batch_first = case != "batch-second"
        order = 2 if case in {"multi", "boundaries", "mixed", "empty"} else 1
        axis = 0 if batch_first else 1

        def difference(value, before, after):
            return value.diff(n=order, dim=axis, prepend=before, append=after)

        run = (
            difference if backend is None else torch.compile(difference, backend=backend, dynamic=True, fullgraph=True)
        )
        for lengths in ((2, 1, 3), (0, 1, 0, 1)):
            if case == "multi":
                shapes = [(2, 1, 3), (1, 3, 3), (2, 1, 3)] if len(lengths) == 3 else [(3, 1, 3), (1, 2, 3)] * 2
                ragged = (1, 0)
            else:
                if case in {"boundaries", "mixed"}:
                    lengths = (1, 3, 1) if len(lengths) == 3 else (1, 2, 1, 2)
                elif case == "uniform":
                    lengths = (3,) * len(lengths)
                elif case == "empty":
                    lengths = (3,)
                shapes = [(n, 0 if case == "zero-features" else 3) for n in lengths]
                ragged = () if case == "uniform" else (0,)
            dtype = torch.bfloat16 if case == "mixed" else torch.float64
            parts = [torch.randn(shape, device=device, dtype=dtype, requires_grad=True) for shape in shapes]
            refs = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=ragged, batch_first=batch_first)
            variables, references = list(parts), list(refs)
            before = after = None
            expected = refs
            if case in {"boundaries", "mixed"}:
                prefix = torch.randn(max(lengths), 3, device=device, dtype=torch.float64, requires_grad=True)
                suffix = torch.randn(
                    1,
                    max(lengths),
                    3,
                    device=device,
                    dtype=torch.float32 if case == "mixed" else torch.float64,
                    requires_grad=True,
                )
                rb, ra = (value.detach().clone().requires_grad_() for value in (prefix, suffix))
                before, after = NT([prefix], ragged_dims=(0,)), suffix
                variables.extend((prefix, suffix))
                references.extend((rb, ra))
                expected = [value.to(torch.float64) for value in [rb, *refs, ra[0]]]
            if case == "empty":
                source, expected = source[:0], []
            for _ in range(order):
                expected = [right - left for left, right in zip(expected, expected[1:])]
            output = run(source, before, after)
            torch.testing.assert_close(output.unbind(axis), expected)
            loss = (
                sum(value.square().sum() for value in expected) if expected else sum(value[:0].sum() for value in refs)
            )
            actual_grad = torch.autograd.grad(output.values().square().sum(), variables)
            expected_grad = torch.autograd.grad(loss, references)
            for actual, expected in zip(actual_grad, expected_grad):
                options = {"rtol": 0, "atol": 0} if actual.dtype == torch.bfloat16 else {}
                torch.testing.assert_close(actual, expected, **options)

    @pytest.mark.parametrize("order", [1, 2, 4])
    def test_batch_errors(self, device, order):
        source = NT([torch.ones(n, device=device) for n in (2, 3)], ragged_dims=(0,))
        with pytest.raises(RuntimeError, match="broadcastable"):
            source.diff(n=order, dim=0)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_positions(self, device):
        parts = [torch.arange(n, device=device) for n in (3, 5)]
        before = torch.full((2, 1), -1, device=device, dtype=torch.long)
        run = torch.compile(
            lambda value, prefix: torch.diff(value, dim=-1, prepend=prefix),
            backend="inductor",
            dynamic=True,
            fullgraph=True,
        )
        output = run(NT(parts, ragged_dims=(0,)), before)
        torch.testing.assert_close(output.unbind(), [torch.ones_like(value) for value in parts])

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        "layout", ["nested", "empty", "resize", "dense", "dense-empty", "dense-resize", "strided", "self", "rank"]
    )
    def test_out(self, device, layout):
        parts = [torch.randn(n, 4, device=device, dtype=torch.float64) for n in (3, 5)]
        source = NT(parts, ragged_dims=(0,))
        expected = NT([part.diff(dim=-1) for part in parts], ragged_dims=(0,))
        if layout == "self":
            out = source
        elif layout == "rank":
            out = NT([torch.zeros(1, 2, n, device=device, dtype=source.dtype) for n in (3, 5)], ragged_dims=(2,))
        elif layout in {"nested", "empty", "resize"}:
            lengths = (3, 5) if layout == "nested" else (0, 0) if layout == "empty" else (1, 2)
            out = NT([torch.zeros(n, 3, device=device, dtype=source.dtype) for n in lengths], ragged_dims=(0,))
        elif layout == "dense-empty":
            out = torch.empty(0, device=device, dtype=source.dtype)
        elif layout == "dense-resize":
            out = torch.empty(1, device=device, dtype=source.dtype)
        elif layout == "strided":
            out = torch.empty(3, 5, 2, device=device, dtype=source.dtype).permute(2, 1, 0)
        else:
            out = torch.empty(2, 5, 3, device=device, dtype=source.dtype)
        nested = isinstance(out, NT)
        alias = out.values().detach().view(-1) if nested else out.detach()
        strides = out.stride() if not nested and layout == "strided" else None
        assert torch.diff(source, dim=-1, out=out) is out
        if nested:
            torch.testing.assert_close(out.unbind(), expected.unbind())
            retained = min(alias.numel(), out.values().numel())
            torch.testing.assert_close(alias[:retained], out.values().reshape(-1)[:retained])
            if layout == "rank":
                torch.compiler.reset()
                run = torch.compile(lambda value: value + 1, backend="aot_eager", dynamic=True, fullgraph=True)
                torch.testing.assert_close(run(out).unbind(), [part + 1 for part in expected.unbind()])
        else:
            torch.testing.assert_close(out, expected.tensor)
            if strides is not None:
                assert out.stride() == strides
                torch.testing.assert_close(alias, expected.tensor)

    def test_rejected_out_preserves_selection(self):
        parts = [torch.arange(m * n).reshape(m, n) for m, n in ((2, 3), (4, 5))]
        out = NT(parts, ragged_dims=(0, 1)).select(1, 0)
        with pytest.raises(RuntimeError, match="gathered ragged selection"):
            torch.diff(out.clone(), out=out)
        assert out.shape == (2, 5)
        torch.testing.assert_close(out.unbind(), [part[0] for part in parts])

    @pytest.mark.parametrize(
        "order,dtype,accepted", [(1, torch.float32, True), (1, torch.int64, False), (0, torch.float32, False)]
    )
    def test_out_dtype(self, device, order, dtype, accepted):
        parts = [torch.randn(n, 4, device=device, dtype=torch.float64) for n in (3, 5)]
        source = NT(parts, ragged_dims=(0,))
        out = NT([torch.empty(n, 4 - order, device=device, dtype=dtype) for n in (3, 5)], ragged_dims=(0,))
        if not accepted:
            with pytest.raises(RuntimeError):
                torch.diff(source, n=order, dim=-1, out=out)
            return
        assert torch.diff(source, n=order, dim=-1, out=out) is out
        torch.testing.assert_close(out.unbind(), [part.diff(n=order, dim=-1).to(dtype) for part in parts])

    @pytest.mark.parametrize("case", ["input", "boundary", "out", "no_grad", "no_grad_resize", "n0", "n0_resize"])
    def test_out_grad(self, device, case):
        order = 0 if case.startswith("n0") else 1
        parts = [
            torch.randn(
                n,
                4,
                device=device,
                dtype=torch.float64,
                requires_grad=case in {"input", "no_grad", "no_grad_resize", "n0", "n0_resize"},
            )
            for n in (3, 5)
        ]
        source = NT(parts, ragged_dims=(0,))
        before = (
            torch.randn(2, 1, 4, device=device, dtype=source.dtype, requires_grad=True) if case == "boundary" else None
        )
        expected = [
            part.detach().diff(n=order, dim=0, prepend=before[i].detach() if before is not None else None)
            for i, part in enumerate(parts)
        ]
        out_parts = [
            torch.randn_like(part, requires_grad=case in {"out", "no_grad", "no_grad_resize", "n0", "n0_resize"})
            for part in (parts if case == "no_grad_resize" else expected[::-1] if case == "n0_resize" else expected)
        ]
        out = NT(out_parts, ragged_dims=(0,)).sin()
        if case == "n0_resize":
            previous = [part.detach().clone() for part in out.unbind()]
            with pytest.raises(RuntimeError, match="resize"):
                torch.diff(source, n=order, dim=1, out=out)
            torch.testing.assert_close(out.unbind(), previous)
            return
        if case in {"input", "boundary", "out"}:
            with pytest.raises(RuntimeError):
                torch.diff(source, n=order, dim=1, prepend=before, out=out)
            return
        with torch.set_grad_enabled(not case.startswith("no_grad")):
            assert torch.diff(source, n=order, dim=1, out=out) is out
        torch.testing.assert_close(out.unbind(), expected)
        if order == 0:
            actual = torch.autograd.grad(out.values().sum(), (*parts, *out_parts))
            torch.testing.assert_close(
                actual,
                (*[torch.ones_like(part) for part in parts], *[torch.zeros_like(part) for part in out_parts]),
            )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("order", [0, 1])
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    def test_out_saved(self, device, order, backend):
        parts = [torch.randn(n, 4, device=device, dtype=torch.float64) for n in (3, 5)]
        if backend is None:
            leaves = [torch.randn(n, 4 - order, device=device, dtype=torch.float64, requires_grad=True) for n in (3, 5)]
            out = NT(leaves, ragged_dims=(0,)).sin()
            values = out.values()
        else:
            leaf = torch.randn(2, 5, 4 - order, device=device, dtype=torch.float64, requires_grad=True)
            leaves = [leaf]
            out = leaf.sin()
            values = out
        saved = values.square().sum()
        alias = values.detach().requires_grad_()
        alias_loss = alias.square().sum()

        def difference(value, target):
            return torch.diff(value, n=order, dim=-1, out=target)

        run = (
            difference if backend is None else torch.compile(difference, backend=backend, dynamic=True, fullgraph=True)
        )
        with torch.no_grad():
            assert run(NT(parts, ragged_dims=(0,)), out) is out
        with pytest.raises(RuntimeError, match="modified"):
            torch.autograd.grad(saved, leaves)
        with pytest.raises(RuntimeError, match="modified"):
            torch.autograd.grad(alias_loss, alias)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("dense", [False, True])
    @pytest.mark.parametrize("axis,order", [(-1, 0), (-1, 1), (1, 1), (0, 1)])
    def test_out_compile(self, device, backend, dense, axis, order):
        run = torch.compile(
            lambda value, out: torch.diff(value, n=order, dim=axis, out=out),
            backend=backend,
            dynamic=True,
            fullgraph=True,
        )
        for lengths in ((1, 5), (1, 4)):
            parts = [
                torch.randn(n, 4, device=device, dtype=torch.float64, requires_grad=dense and order == 0)
                for n in lengths
            ]
            expected = NT(
                (
                    [parts[1] - parts[0]]
                    if axis == 0
                    else [part.diff(n=order, dim=0 if axis == 1 else axis) for part in parts]
                ),
                ragged_dims=(0,),
            )
            out = (
                torch.empty_like(expected.tensor)
                if dense
                else NT([torch.empty_like(part) for part in expected.unbind()], ragged_dims=(0,))
            )
            if not dense:
                with pytest.raises(torch._dynamo.exc.Unsupported, match="packed alias"):
                    run(NT(parts, ragged_dims=(0,)), out)
                continue
            assert run(NT(parts, ragged_dims=(0,)), out) is out
            torch.testing.assert_close(out, expected.tensor)
            if order == 0:
                torch.testing.assert_close(
                    torch.autograd.grad(out.square().sum(), parts),
                    torch.autograd.grad(sum(part.square().sum() for part in parts), parts),
                )


_BOOLEAN_REDUCTION_CASES = [
    pytest.param(((2, 3), (4, 3)), (0,), 1, 0, "any", False, id="leading-ragged-any"),
    pytest.param(((2, 3), (4, 3)), (0,), 2, 1, "all", False, id="single-static-all"),
    pytest.param(((2, 4, 2), (3, 2, 2)), (0, 1), 1, 0, "any", False, id="multi-first-any"),
    pytest.param(((2, 4, 2), (3, 2, 2)), (0, 1), 1, 0, "all", True, id="multi-first-all-keepdim"),
    pytest.param(((2, 4, 2), (3, 2, 2)), (0, 1), 2, 1, "all", False, id="multi-second-all"),
    pytest.param(((2, 4, 2), (3, 2, 2)), (0, 1), 2, 1, "any", True, id="multi-second-any-keepdim"),
    pytest.param(((2, 4, 2), (3, 2, 2)), (0, 1), 3, 2, "all", True, id="multi-static-all-keepdim"),
]

_BOOLEAN_GRAPH_CASES = [
    case
    for case in _BOOLEAN_REDUCTION_CASES
    if case.id in {"leading-ragged-any", "multi-first-all-keepdim", "multi-second-any-keepdim"}
]


def reference_options(source: NestedTensor) -> dict:
    r"""Return public construction options for an elementwise reference."""
    return {
        "batch_first": source.batch_first,
        "padding_value": source.padding_value,
        "mask_value": source.mask_value,
    }


def boolean_reduction_elements(shapes, operation, device=None):
    elements = [torch.full(shape, operation == "all", device=device, dtype=torch.bool) for shape in shapes]
    for element in elements:
        element[(0,) * element.dim()] = operation == "any"
    return elements


def ragged_reduction_reference(parts, ragged_dims, element_dim, keepdim):
    if all(part.shape == parts[0].shape for part in parts[1:]):
        return torch.stack(parts)
    output_ragged_dims = tuple(
        axis if keepdim else axis - (axis > element_dim) for axis in ragged_dims if axis != element_dim
    )
    return NT(parts, ragged_dims=output_ragged_dims)


def _run_or_expect_unsupported(nested_call, tensor_call):
    try:
        reference = tensor_call()
    except RuntimeError as error:
        with pytest.raises(type(error)):
            nested_call()
        return None
    return nested_call(), reference


class TestInPlace:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_dense(self, device, backend):
        parts = [torch.randn(3, 4, device=device, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        bias = torch.randn(2, 3, device=device, dtype=torch.float64, requires_grad=True)
        references = [part.detach().clone().requires_grad_() for part in parts]
        reference_bias = bias.detach().clone().requires_grad_()
        output = NT(parts, ragged_dims=(0,)).sin()
        other = bias.cos().view(2, 3, 1)

        def mutate(left, right):
            return left.add_(right)

        run = mutate if backend is None else torch.compile(mutate, backend=backend, fullgraph=True)
        assert run(output, other) is output
        expected = [part.sin().add_(operand) for part, operand in zip(references, reference_bias.cos().view(2, 3, 1))]
        torch.testing.assert_close(output.unbind(), expected)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(sum((part * probe).sum() for part, probe in zip(output, probes)), (*parts, bias)),
            torch.autograd.grad(
                sum((part * probe).sum() for part, probe in zip(expected, probes)), (*references, reference_bias)
            ),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_scalar_gradient(self, batch_first):
        parts = [torch.randn(length, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        bias = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        source = NT(parts, ragged_dims=(0,), padding_value=123.0, batch_first=batch_first).sin()
        operation = torch.compile(lambda left, right: left.add_(right), backend="aot_eager", fullgraph=True)
        result = operation(source, bias)
        gradients = torch.autograd.grad(result.values().sum(), (*parts, bias))
        torch.testing.assert_close(gradients, (*[part.cos() for part in parts], torch.tensor(8.0, dtype=torch.float64)))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("operation", "backend", "vector"),
        [
            pytest.param(lambda left, right: left.add_(right), None, False, id="method"),
            pytest.param(torch.ops.aten.add_.Tensor, None, False, id="aten"),
            pytest.param(operator.iadd, None, False, id="iadd"),
            pytest.param(operator.isub, None, False, id="isub"),
            pytest.param(operator.imul, None, False, id="imul"),
            pytest.param(operator.itruediv, None, False, id="idiv"),
            pytest.param(operator.iadd, "aot_eager", False, id="compiled"),
            pytest.param(operator.iadd, "aot_eager", None, id="compiled-same"),
            pytest.param(operator.iadd, "aot_eager", True, id="vector"),
        ],
    )
    def test_broadcast(self, device, operation, backend, vector):
        shapes = ((2, 3), (4, 5))
        parts = [torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        operand_shapes = shapes if vector is None else ((3,), (5,)) if vector else ((1, 3), (4, 1))
        operands = [
            torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in operand_shapes
        ]
        references = [part.detach().clone().requires_grad_() for part in parts]
        reference_operands = [part.detach().clone().requires_grad_() for part in operands]
        output = NT(parts, ragged_dims=(0, 1)).sin()
        other = NT(operands, ragged_dims=(0,) if vector else (0, 1)).cos() + 2
        alias = output.detach()
        _ = alias.tensor

        def mutate(left, right):
            return operation(left, right)

        run = mutate if backend is None else torch.compile(mutate, backend=backend, fullgraph=True)
        assert run(output, other) is output

        expected = [operation(part.sin(), operand.cos() + 2) for part, operand in zip(references, reference_operands)]
        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(alias.tensor, output.tensor)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(sum((part * probe).sum() for part, probe in zip(output, probes)), (*parts, *operands)),
            torch.autograd.grad(
                sum((part * probe).sum() for part, probe in zip(expected, probes)), (*references, *reference_operands)
            ),
        )

    def test_overlap(self, device):
        parts = [torch.randn(size, size, device=device) for size in (2, 3)]
        source = NT(parts, ragged_dims=(0, 1))
        expected = [part.clone() for part in parts]
        with pytest.raises(RuntimeError, match="memory|overlap"):
            expected[0].add_(expected[0].T)
        with pytest.raises(RuntimeError, match="memory|overlap"):
            source.add_(source.transpose(-1, -2))
        torch.testing.assert_close(source.unbind(), expected)
        scalar = NT([torch.ones(1, 1, device=device)], ragged_dims=(0, 1))
        scalar.add_(scalar.transpose(-1, -2))
        torch.testing.assert_close(scalar[0], torch.tensor([[2.0]], device=device))


class TestArithmeticFunctions:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_dense_left_gradients(self, device, backend):
        template = NT([torch.empty(2, length, 3, device=device) for length in (4, 6)], ragged_dims=(1,))
        values = torch.randn_like(template.values(), dtype=torch.float32, requires_grad=True)
        reference = values.detach().clone().requires_grad_()
        scale = torch.randn(2, 2, 1, 1, device=device, dtype=torch.float32)

        def multiply(structure, packed, factor):
            source = structure.packed_like(packed)
            return (factor * source).values(), (source * factor).values()

        run = multiply if backend is None else torch.compile(multiply, backend=backend, fullgraph=True, dynamic=True)
        actual = run(template, values, scale)
        expected = torch.cat(
            [part * scale[i, :, 0, 0][None, :, None] for i, part in enumerate(reference.split((4, 6)))]
        )
        assert_close(actual, (expected, expected))
        assert_close(
            torch.autograd.grad(sum(value.square().sum() for value in actual), values),
            torch.autograd.grad(2 * expected.square().sum(), reference),
        )

    def test_dense_broadcast_expands_static_tail(self):
        nested = NT([torch.randn(2, 1), torch.randn(3, 1)])

        output = nested + torch.ones(1, 4)

        assert [element.shape for element in output] == [torch.Size((2, 4)), torch.Size((3, 4))]
        assert_close(output.values(), nested.values() + torch.ones(1, 4))

        single = NT([torch.randn(1, 3)])
        with pytest.raises(NotImplementedError, match="neither shape-aligned nor broadcast-compatible"):
            torch.add(single, torch.ones(4, 3))

    def test_add_converts_tensor_to_nested(self, device, float_dtype):
        nt = NestedTensor([torch.ones(2, device=device, dtype=float_dtype)])
        tensor = torch.ones_like(nt.tensor)
        output = torch.add(nt, tensor)
        assert_close(output, nt.tensor + tensor)

    def test_div_converts_other_to_nested(self, device, float_dtype):
        nt = NestedTensor([torch.ones(2, device=device, dtype=float_dtype) * 4])
        other = torch.full_like(nt.tensor, 2, device=device, dtype=float_dtype)
        output = torch.div(other, nt)
        assert_close(output, other / nt.tensor)

    def test_pow_scalar_nested_exponent(self, device, float_dtype):
        base = NestedTensor([torch.arange(1.0, 3.0, device=device, dtype=float_dtype)])
        output = torch.pow(base, 2)
        reference = base.tensor.pow(2)
        assert_close(output, reference)
        exponent = torch.full_like(base.tensor, 2, device=device, dtype=float_dtype)
        output = torch.pow(base, exponent)
        reference = base.tensor.pow(exponent)
        assert_close(output, reference)

    def test_sub_converts_tensor_argument(self, device, float_dtype):
        nt = NestedTensor([torch.ones(2, device=device, dtype=float_dtype)])
        tensor = torch.zeros_like(nt.tensor)
        output = torch.sub(tensor, nt)
        assert_close(output, tensor - nt.tensor)

    def test_add_supports_multi_ragged_layouts(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(6, device=device, dtype=float_dtype).reshape(2, 3),
                torch.arange(4, device=device, dtype=float_dtype).reshape(1, 4),
            ]
        )
        other = NT([torch.ones_like(t) for t in nt], **reference_options(nt))
        output = torch.add(nt, other)
        reference = NT([torch.add(x, y) for x, y in zip(nt, other)], **reference_options(nt))
        assert_close(output, reference)

    def test_add_padded_dense(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(5, 8, device=device, dtype=float_dtype),
                torch.randn(3, 8, device=device, dtype=float_dtype),
            ]
        )
        dense = torch.randn(*nt.shape, device=device, dtype=float_dtype)
        output = nt + dense
        for i, elem in enumerate(nt):
            expected = elem + dense[i, : elem.shape[0]]
            assert_close(output[i], expected)

        output_rev = dense + nt
        for i, elem in enumerate(nt):
            expected = dense[i, : elem.shape[0]] + elem
            assert_close(output_rev[i], expected)

    def test_add_padded_dense_image_like(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 3, device=device, dtype=float_dtype),
                torch.randn(2, 5, 5, device=device, dtype=float_dtype),
            ]
        )
        dense = torch.zeros(*nt.shape, device=device, dtype=float_dtype)
        dense[0, :, :, 3:] = -1000
        output = nt + dense
        reference = nt.nested_like(nt.tensor + dense)
        assert_close(output, reference)

    def test_add_rejects_positional_dense_broadcast(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(5, 8, device=device, dtype=float_dtype),
                torch.randn(3, 8, device=device, dtype=float_dtype),
            ]
        )
        dense = torch.randn(1, 5, 8, device=device, dtype=float_dtype)
        with pytest.raises(NotImplementedError, match="non-scalar Tensor operand"):
            _ = nt + dense

    def test_add_dense_broadcastable_with_values(self, device, float_dtype):
        """NT[B, var_seq, D] + dense[D] — broadcast across packed dim."""
        nt = NT(
            [
                torch.randn(5, 8, device=device, dtype=float_dtype),
                torch.randn(3, 8, device=device, dtype=float_dtype),
            ]
        )
        bias = torch.randn(8, device=device, dtype=float_dtype)
        output = nt + bias
        for i, elem in enumerate(nt):
            assert_close(output[i], elem + bias)

    def test_static_tail_expansion(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(5, 1, device=device, dtype=float_dtype),
                torch.randn(3, 1, device=device, dtype=float_dtype),
            ]
        )
        bias = torch.randn(8, device=device, dtype=float_dtype)
        output = nt + bias
        reference = NT([elem + bias for elem in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.parametrize(
        ("lhs_shapes", "rhs_shapes"),
        [
            (((2, 2, 1), (3, 3, 1)), ((2, 2, 4), (3, 3, 4))),
            (((2, 2, 1), (2, 3, 1)), ((2, 2, 4), (2, 3, 4))),
        ],
        ids=("multi-ragged", "permuted-ragged"),
    )
    def test_nested_static_broadcast_shape(
        self,
        device,
        float_dtype,
        lhs_shapes,
        rhs_shapes,
    ):
        lhs_parts = [torch.randn(shape, device=device, dtype=float_dtype) for shape in lhs_shapes]
        rhs_parts = [torch.randn(shape, device=device, dtype=float_dtype) for shape in rhs_shapes]
        lhs = NT(lhs_parts)
        rhs = NT(rhs_parts)
        bias = torch.randn(4, device=device, dtype=float_dtype)

        for output, reference_parts in (
            (torch.add(lhs, rhs), [x + y for x, y in zip(lhs_parts, rhs_parts)]),
            (torch.add(lhs, bias), [x + bias for x in lhs_parts]),
        ):
            assert_close(output, NT(reference_parts, **reference_options(lhs)))
            assert [tuple(element.shape) for element in output] == list(rhs_shapes)
            assert output.ragged_dims == rhs.ragged_dims

    def test_nested_singleton_ragged_broadcast_gradients(self, device, float_dtype):
        shapes = ((2, 3), (4, 5))
        channels = 4
        lhs_parts = [torch.randn(m, n, channels, device=device, dtype=float_dtype) for m, n in shapes]
        rhs_parts = [torch.randn(n, channels, device=device, dtype=float_dtype) for _m, n in shapes]
        lhs_values = torch.cat([part.reshape(-1, channels) for part in lhs_parts]).requires_grad_()
        rhs_values = torch.cat(rhs_parts).requires_grad_()
        lhs = NT([torch.empty_like(part) for part in lhs_parts], ragged_dims=(0, 1)).packed_like(lhs_values)
        rhs = NT([torch.empty_like(part) for part in rhs_parts], ragged_dims=(0,)).packed_like(rhs_values).unsqueeze(-3)

        added = lhs + rhs
        lhs_minus_rhs = lhs - rhs
        rhs_minus_lhs = rhs - lhs

        expected_add = torch.cat([(left + right).reshape(-1, channels) for left, right in zip(lhs_parts, rhs_parts)])
        expected_sub = torch.cat([(left - right).reshape(-1, channels) for left, right in zip(lhs_parts, rhs_parts)])
        assert_close(added.values(), expected_add)
        assert_close(lhs_minus_rhs.values(), expected_sub)
        assert_close(rhs_minus_lhs.values(), -expected_sub)
        assert added.ragged_dims == lhs.ragged_dims
        assert_close(added.element_sizes(), lhs.element_sizes())

        lhs_grad, rhs_grad = torch.autograd.grad(added.values().sum(), (lhs_values, rhs_values))
        expected_rhs_grad = torch.cat([torch.full_like(right, m) for (m, _n), right in zip(shapes, rhs_parts)])
        assert_close(lhs_grad, torch.ones_like(lhs_values))
        assert_close(rhs_grad, expected_rhs_grad)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_joint_ragged_compiled_gradients(self, device):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")

        def multiply(left, right):
            return left * right, right * left

        compiled = torch.compile(multiply, backend="aot_eager", fullgraph=True, dynamic=True)
        for lhs_shapes, rhs_shapes in (
            (((3, 1, 2, 3), (3, 1, 2, 3)), ((3, 2, 2, 3), (3, 4, 2, 3))),
            (((1, 1, 2, 3), (4, 1, 2, 3)), ((4, 3, 2, 3), (4, 2, 2, 3))),
        ):
            lhs_parts = [torch.randn(shape, device=device, dtype=torch.float64) for shape in lhs_shapes]
            rhs_parts = [torch.randn(shape, device=device, dtype=torch.float64) for shape in rhs_shapes]
            lhs_template, rhs_template = NT(lhs_parts, ragged_dims=(0,)), NT(rhs_parts, ragged_dims=(1,))
            lhs_values, rhs_values = (
                template.values().detach().requires_grad_() for template in (lhs_template, rhs_template)
            )
            lhs, rhs = lhs_template.packed_like(lhs_values), rhs_template.packed_like(rhs_values)
            lhs_reference = [part.detach().requires_grad_() for part in lhs_parts]
            rhs_reference = [part.detach().requires_grad_() for part in rhs_parts]
            expected = NT([left * right for left, right in zip(lhs_reference, rhs_reference)], ragged_dims=(0, 1))
            with fake_tensor_mod.FakeTensorMode() as mode:
                fake_outputs = multiply(mode.from_tensor(lhs_template), mode.from_tensor(rhs_template))
            for output in fake_outputs:
                assert output.ragged_dims == (0, 1)
                assert output.values().shape == expected.values().shape

            for operation in (multiply, compiled):
                output, reversed_output = operation(lhs, rhs)
                for actual in (output, reversed_output):
                    assert actual.ragged_dims == (0, 1)
                    assert_close(actual.element_sizes(), expected.element_sizes())
                    assert_close(actual.values(), expected.values())
                weights = torch.randn_like(expected.values())
                actual_grads = torch.autograd.grad(
                    (output.values(), reversed_output.values()), (lhs_values, rhs_values), (weights, weights)
                )
                reference_grads = torch.autograd.grad(
                    expected.values(), (*lhs_reference, *rhs_reference), weights, retain_graph=True
                )
                assert_close(actual_grads[0], 2 * NT(reference_grads[:2], ragged_dims=(0,)).values())
                assert_close(actual_grads[1], 2 * NT(reference_grads[2:], ragged_dims=(1,)).values())

    def test_ragged_vector_error(self, device, float_dtype):
        parts = [
            torch.arange(4, device=device, dtype=float_dtype).reshape(4, 1),
            torch.arange(16, device=device, dtype=float_dtype).reshape(4, 4),
        ]
        nt = NT(parts)
        bias = torch.arange(10, 50, 10, device=device, dtype=float_dtype)
        for lhs, rhs in ((nt, bias), (bias, nt)):
            with pytest.raises(NotImplementedError, match="broadcast-compatible"):
                torch.add(lhs, rhs)

    def test_mul_dense_channel_broadcast(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(3, 7, device=device, dtype=float_dtype),
            ]
        )
        scale = torch.randn(1, 3, 1, device=device, dtype=float_dtype)
        output = nt * scale
        reference = NT([t * scale[0] for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_wrapped_ops_preserve_state(self):
        parts = [torch.tensor([1, 2]), torch.tensor([3])]
        nt = NestedTensor(
            parts,
            batch_first=False,
            padding_value=-5,
            mask_value=True,
        )
        output = torch.add(nt, 1)
        assert output.batch_first is False
        assert output.padding_value == -5
        assert output.mask_value is True
        torch.testing.assert_close(output.unbind(1), [part + 1 for part in parts])


class TestCompile:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("native", [False, True])
    def test_captured_shape(self, native):
        parts = [torch.randn(length, 4, requires_grad=True) for length in (2, 4)]
        source = NT(parts, ragged_dims=(0,))
        shape = source.shape

        def operation(value, target=shape):
            if native:
                return torch.ops.aten.reshape.default(value, target)
            return torch.reshape(value, target)

        compiled = torch.compile(operation, backend="aot_eager", fullgraph=True, dynamic=True)
        output = compiled(source)
        torch.testing.assert_close(output.unbind(0), tuple(parts))
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts), tuple(2 * part for part in parts)
        )
        changed = [torch.randn(length, 4, requires_grad=True) for length in (3, 4)]
        changed_output = compiled(NT(changed, ragged_dims=(0,)))
        torch.testing.assert_close(changed_output.unbind(0), tuple(changed))
        torch.testing.assert_close(
            torch.autograd.grad(changed_output.values().square().sum(), changed), tuple(2 * part for part in changed)
        )
        torch.testing.assert_close(compiled(source, tuple(map(int, shape))).unbind(0), tuple(parts))
        dense = torch.randn(2, 4, 4, requires_grad=True)
        dense_output = compiled(dense)
        torch.testing.assert_close(dense_output, dense)
        torch.testing.assert_close(torch.autograd.grad(dense_output.square().sum(), dense)[0], 2 * dense)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compile_det(self):
        torch.manual_seed(1016)
        nt = NT([torch.randn(size, size) for size in (3, 4)])
        compiled = torch.compile(torch.linalg.det, backend="inductor", fullgraph=True)
        output = compiled(nt)
        reference = NT([torch.linalg.det(element) for element in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compile_view_rebuild(self, device):
        nt = NT([torch.randn(length, 3, device=device) for length in (2, 4)])

        def reshape(value):
            return value.view(-1, 3).unflatten(2, (1, 3)).squeeze(2)

        output = torch.compile(reshape, backend="inductor", fullgraph=True)(nt)
        reference = NT(
            [element.view(-1, 3).unflatten(1, (1, 3)).squeeze(1) for element in nt],
            **reference_options(nt),
        )
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compile_dropout(self):
        nt = NT(
            [
                torch.tensor([[3.0, 1.0], [4.0, 2.0], [0.0, 5.0]]),
                torch.tensor([[7.0, 8.0], [1.0, 0.0], [9.0, 6.0], [2.0, 3.0], [5.0, 4.0]]),
            ]
        )
        dropout_train_fn = torch.compile(
            lambda x: torch.dropout(x, p=0.2, train=True),
            backend="inductor",
            fullgraph=True,
        )
        dropout_comp = dropout_train_fn(nt)
        assert [tuple(element.shape) for element in dropout_comp] == [tuple(element.shape) for element in nt]
        assert torch.all((dropout_comp.values() == 0) | (dropout_comp.values() == nt.values() / 0.8))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(
        not hasattr(torch, "compile") or not hasattr(torch, "rms_norm"),
        reason="torch.compile or torch.rms_norm not available",
    )
    def test_compile_rms_norm(self):
        nt = NT(
            [
                torch.tensor([[3.0, 1.0], [4.0, 2.0], [0.0, 5.0]]),
                torch.tensor([[7.0, 8.0], [1.0, 0.0], [9.0, 6.0], [2.0, 3.0], [5.0, 4.0]]),
            ]
        )
        compiled = torch.compile(lambda x: torch.rms_norm(x, (2,)), backend="inductor", fullgraph=True)
        result = compiled(nt)
        reference = NT([torch.rms_norm(t, (2,)) for t in nt], **reference_options(nt))
        assert_close(result, reference)


class TestCumulative:

    def test_cummax_batch_dim_not_supported(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 0.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 1.0], device=device, dtype=float_dtype),
            ]
        )
        with pytest.raises(ValueError):
            torch.cummax(nt, dim=0)

    @pytest.mark.parametrize("op", [torch.cummax, torch.cummin])
    def test_cummax_cummin_indices(self, op, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 0.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 1.0], device=device, dtype=float_dtype),
            ]
        )
        output = op(nt, dim=1)
        reference = tuple(NT([op(t, dim=0)[idx] for t in nt], **reference_options(nt)) for idx in range(2))
        assert isinstance(output, tuple)
        assert_close(output[0], reference[0])
        assert_close(output[1], reference[1])

    def test_cumulative_batch_dim_not_supported(self, device, float_dtype):
        nt = NestedTensor([torch.tensor([1.0, 2.0], device=device, dtype=float_dtype)])
        with pytest.raises(ValueError):
            torch.cumsum(nt, dim=0)
        with pytest.raises(ValueError):
            torch.cumprod(nt, dim=0)

        nt_bf_false = NestedTensor([torch.tensor([1.0, 2.0], device=device, dtype=float_dtype)], batch_first=False)
        with pytest.raises(ValueError):
            torch.cumsum(nt_bf_false, dim=1)
        with pytest.raises(ValueError):
            torch.cumprod(nt_bf_false, dim=1)

    def test_cumulative_functions(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1, 2, 3], device=device, dtype=float_dtype),
                torch.tensor([4, 5], device=device, dtype=float_dtype),
            ]
        )
        output = torch.cumsum(nt, dim=1)
        reference = torch.tensor([[1, 3, 6], [4, 9, 0]], device=device, dtype=float_dtype)
        assert_close(output, reference)
        output = torch.cumprod(nt, dim=1)
        reference = torch.tensor([[1, 2, 6], [4, 20, 0]], device=device, dtype=float_dtype)
        assert_close(output, reference)

    def test_logcumsumexp(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, device=device, dtype=float_dtype),
                torch.randn(2, device=device, dtype=float_dtype),
            ]
        )
        output = torch.logcumsumexp(nt, dim=1)
        reference = NT([torch.logcumsumexp(t, dim=0) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

        with pytest.raises(ValueError):
            torch.logcumsumexp(nt, dim=0)

    def test_cumprod_second_derivatives_at_zero(self):
        values = torch.tensor([0.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64, requires_grad=True)
        reference = values.detach().clone().requires_grad_()
        output = NT(values.split((3, 2))).cumprod(dim=1).values()
        expected = torch.cat([part.cumprod(0) for part in reference.split((3, 2))])
        gradient = torch.autograd.grad(output.sum(), values, create_graph=True)[0]
        expected_gradient = torch.autograd.grad(expected.sum(), reference, create_graph=True)[0]
        second = torch.autograd.grad(gradient.sum(), values)[0]
        expected_second = torch.autograd.grad(expected_gradient.sum(), reference)[0]
        assert_close(gradient, expected_gradient)
        assert_close(second, expected_second)

    def test_cumprod_logcumsumexp_parity(self, device, float_dtype):
        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 0, 5)]
        nested = NT(elements, ragged_dims=(0,))

        assert_close(
            torch.cumprod(nested, dim=1),
            NT([torch.cumprod(element, dim=0) for element in elements], ragged_dims=(0,)),
        )
        assert_close(
            torch.logcumsumexp(nested, dim=1),
            NT([torch.logcumsumexp(element, dim=0) for element in elements], ragged_dims=(0,)),
        )

    def test_cumprod_vjp_matches_per_element(self, device, float_dtype):
        values = torch.randn(8, 2, device=device, dtype=float_dtype, requires_grad=True)
        parts = values.split((3, 5))
        nested = NT(parts, ragged_dims=(0,))

        output = torch.cumprod(nested, dim=1).values()
        reference = torch.cat([torch.cumprod(part, dim=0) for part in parts])
        cotangent = torch.randn_like(reference)
        actual_gradient = torch.autograd.grad(output, values, cotangent, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(reference, values, cotangent)[0]

        assert_close(output, reference)
        assert_close(actual_gradient, expected_gradient)

    def test_matrix_extrema(self, device, float_dtype):
        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 1, 5)]
        nested = NT(elements, ragged_dims=(0,))

        for op in (torch.cummax, torch.cummin):
            result = op(nested, dim=1)
            expected = [op(element, dim=0) for element in elements]
            assert_close(result.values, NT([item.values for item in expected], ragged_dims=(0,)))
            assert_close(result.indices, NT([item.indices for item in expected], ragged_dims=(0,)))

    @pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
    def test_cumprod_matches_dense_dtype_promotion(self, device, dtype):
        elements = [
            torch.tensor([1, 0, 1], device=device, dtype=dtype),
            torch.tensor([1, 1], device=device, dtype=dtype),
        ]
        nested = NT(elements, ragged_dims=(0,))

        output = torch.cumprod(nested, dim=1)

        assert output.dtype == torch.cumprod(elements[0], dim=0).dtype
        assert_close(output, NT([torch.cumprod(element, dim=0) for element in elements], ragged_dims=(0,)))

    def test_cumulative_ops_nonleading_ragged_dim(self, device, float_dtype):
        elements = [torch.randn(2, n, device=device, dtype=float_dtype) for n in (3, 5)]
        nested = NT(elements, ragged_dims=(1,))

        assert_close(
            torch.cumprod(nested, dim=2),
            NT([torch.cumprod(element, dim=1) for element in elements], ragged_dims=(1,)),
        )
        result = torch.cummax(nested, dim=2)
        assert_close(
            result.values,
            NT([torch.cummax(element, dim=1).values for element in elements], ragged_dims=(1,)),
        )
        assert_close(
            result.indices,
            NT([torch.cummax(element, dim=1).indices for element in elements], ragged_dims=(1,)),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize("public_function", [False, True], ids=["method", "torch"])
    def test_cumprod_compile_fullgraph_backward(self, device, public_function):
        values = torch.randn(8, 2, device=device, requires_grad=True)
        parts = values.split((3, 5))
        nested = NT(parts, ragged_dims=(0,))
        compiled = torch.compile(
            lambda value: (torch.cumprod(value, dim=1) if public_function else value.cumprod(dim=1)).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(nested)
        reference = torch.cat([torch.cumprod(part, dim=0) for part in parts])
        cotangent = torch.randn_like(reference)
        actual_gradient = torch.autograd.grad(output, values, cotangent, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(reference, values, cotangent)[0]

        assert_close(output, reference)
        assert_close(actual_gradient, expected_gradient)


class TestDimensionTransforms:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize(
        "operation,reference,dimensions,batch_dim",
        [
            (lambda x: x.permute(0, 1, 3, 2), lambda x: x.permute(0, 2, 1), (0, 1, 3, 2), 0),
            (lambda x: x.transpose(2, 3), lambda x: x.transpose(1, 2), (0, 1, 3, 2), 0),
            (lambda x: x.movedim(2, 3), lambda x: x.movedim(1, 2), (0, 1, 3, 2), 0),
            (lambda x: x.transpose(0, 0), lambda x: x, (0, 1, 2, 3), 0),
            (lambda x: x.transpose(0, 1), lambda x: x, (1, 0, 2, 3), 1),
            (
                lambda x: x.unsqueeze(0).squeeze(0).transpose(2, 3),
                lambda x: x.transpose(1, 2),
                (0, 1, 3, 2),
                0,
            ),
            (lambda x: x.unsqueeze(0).transpose(0, 1).squeeze(1), lambda x: x, (0, 1, 2, 3), 0),
        ],
        ids=["permute", "transpose", "movedim", "identity", "batch", "squeezed", "owner-chain"],
    )
    def test_permutation_mutation(self, device, backend, operation, reference, dimensions, batch_dim):
        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True, dynamic=True)
        parts = [torch.randn(n, 2, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 4)]
        refs = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(0,)).sin()
        expected_source = [part.sin() for part in refs]
        expected = [reference(part) for part in expected_source]
        strides = source.stride()
        result = run(source)
        assert result.stride() == tuple(strides[dim] for dim in dimensions)
        result.mul_(2)
        for part in expected:
            part.mul_(2)
        torch.testing.assert_close(result.unbind(batch_dim), expected)
        torch.testing.assert_close(source.unbind(), expected_source)
        torch.testing.assert_close(
            torch.autograd.grad(source.square().sum(), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected_source), refs),
        )

        parts = [torch.randn(n, 2, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 4)]
        source = NT(parts, ragged_dims=(0,)).sin()
        saved = source.values().square().sum()
        result = run(source)
        with torch.no_grad():
            result.mul_(2)
        with pytest.raises(RuntimeError, match="modified.*inplace|version"):
            torch.autograd.grad(saved, parts)

    @pytest.mark.parametrize("transform", ["grad", "jvp", "vmap"])
    @pytest.mark.parametrize(
        "operation",
        [
            lambda x: x.permute(*range(x.dim() - 2), x.dim() - 1, x.dim() - 2),
            lambda x: x.transpose(-1, -2),
            lambda x: x.movedim(-1, -2),
        ],
        ids=["permute", "transpose", "movedim"],
    )
    def test_permutation_transforms(self, device, transform, operation):
        values = torch.randn(6, 2, 3, device=device, dtype=torch.float64)
        direction = torch.randn_like(values)
        source = NT(values.split((2, 4)), ragged_dims=(0,))
        vector = NT(direction.split((2, 4)), ragged_dims=(0,))

        def loss(value):
            return operation(value).sin().square().sum()

        def reference(value):
            return value.sin().square().sum()

        if transform == "grad":
            actual = torch.func.grad(loss)(source).values()
            expected = torch.func.grad(reference)(values)
        elif transform == "jvp":
            actual = torch.func.jvp(loss, (source,), (vector,))
            expected = torch.func.jvp(reference, (values,), (direction,))
        else:
            actual = torch.vmap(loss, in_dims=-1)(source)
            expected = torch.vmap(reference, in_dims=-1)(values)
        torch.testing.assert_close(actual, expected)

    def test_moveaxis(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        output = torch.moveaxis(nt, 1, 2)
        reference = torch.moveaxis(nt.tensor, 1, 2)
        assert_close(output, reference)

    @pytest.mark.parametrize(
        "shapes,ragged,batch_first",
        [(((2, 1, 3), (3, 1, 3)), (0,), True), (((2, 1, 3),), (1,), True), (((1, 2, 3), (1, 4, 3)), (1,), False)],
        ids=["static", "packed-singleton", "before-batch"],
    )
    def test_squeeze_default(self, device, float_dtype, shapes, ragged, batch_first):
        parts = [torch.randn(shape, device=device, dtype=float_dtype, requires_grad=True) for shape in shapes]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=ragged, batch_first=batch_first)
        output = torch.squeeze(source)
        expected = [part.squeeze() for part in references]
        assert output.batch_first
        torch.testing.assert_close(output.unbind(), expected)
        gradients = torch.autograd.grad(output.square().sum(), parts)
        reference_gradients = torch.autograd.grad(sum(part.square().sum() for part in expected), references)
        torch.testing.assert_close(gradients, reference_gradients)

    @pytest.mark.parametrize("native", [False, True])
    def test_unbind_before_batch(self, device, native):
        parts = [torch.randn(2, n, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 4)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(1,), batch_first=False)
        output = torch.ops.aten.unbind.int(self=source, dim=0) if native else source.unbind(0)
        expected = [[part.select(0, index) for part in references] for index in range(2)]
        for actual, reference in zip(output, expected):
            assert actual.batch_first
            assert actual.shape == (2, 4, 3)
            torch.testing.assert_close(actual.unbind(), reference)
        gradients = torch.autograd.grad(sum(part.square().sum() for part in output), parts)
        reference_gradients = torch.autograd.grad(
            sum(part.square().sum() for group in expected for part in group), references
        )
        torch.testing.assert_close(gradients, reference_gradients)
        with torch.inference_mode():
            output = torch.ops.aten.unbind.int(self=source, dim=0) if native else source.unbind(0)
            for actual, reference in zip(output, expected):
                assert actual.batch_first
                torch.testing.assert_close(actual.unbind(), reference)

    def test_squeeze_default_all_ragged_ones(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(1, 2, device=device, dtype=float_dtype),
                torch.randn(1, 2, device=device, dtype=float_dtype),
            ]
        )
        output = torch.squeeze(nt)
        reference = NT([torch.squeeze(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_squeeze_unsqueeze_round_trip(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(1, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        squeezed = torch.squeeze(nt, dim=1)
        output = torch.unsqueeze(squeezed, dim=2)
        reference = torch.unsqueeze(torch.squeeze(nt.tensor, dim=1), dim=2)
        assert_close(output, reference)

    def test_static_squeeze_after_ragged(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 4, 1, device=device, dtype=float_dtype),
                torch.randn(2, 2, 1, device=device, dtype=float_dtype),
            ]
        )
        output = torch.squeeze(nt, dim=-1)
        reference = NT([torch.squeeze(t, dim=-1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_squeeze_sample_gradients(self, device, backend, float_dtype):
        lengths = (2, 5) if backend is None else (2, 3)
        template = NT(
            [torch.empty(1, length, 3, device=device, dtype=float_dtype) for length in lengths], ragged_dims=(1,)
        )
        values = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)
        expected = values.squeeze(1)

        def squeeze(structure, packed):
            return structure.packed_like(packed).squeeze(-3)

        run = squeeze if backend is None else torch.compile(squeeze, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values)
        probe = torch.randn_like(expected)
        assert output.ragged_dims == (0,)
        assert_close(output.values(), expected)
        assert_close(
            torch.autograd.grad(output.values(), values, probe),
            torch.autograd.grad(expected, values, probe),
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("method", [False, True])
    def test_transpose_saved_alias(self, device, batch_first, method):
        class SavedInput(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                ctx.save_for_backward(value)
                return value.values().sum()

            @staticmethod
            def backward(ctx, gradient):
                (value,) = ctx.saved_tensors
                return torch.ones_like(value) * gradient

        source = NT(
            [torch.randn(length, 4, device=device, requires_grad=True) for length in (3, 5)],
            ragged_dims=(0,),
            batch_first=batch_first,
        ).sin()
        loss = SavedInput.apply(source)
        view = source.transpose(0, 1) if method else torch.transpose(source, 0, 1)
        view.add_(1)
        with pytest.raises(RuntimeError, match="modified.*inplace|version"):
            loss.backward()

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_batch_sequence_transpose_compiled_vjp(self, device, batch_first):
        def project_and_transpose(source, weight, bias):
            return F.linear(source, weight, bias).transpose(0, 1)

        compiled = torch.compile(project_and_transpose, backend="aot_eager", fullgraph=True, dynamic=True)
        for lengths in ((3, 5), (4, 6)):
            parts = [torch.randn(length, 4, device=device, requires_grad=True) for length in lengths]
            references = [part.detach().clone().requires_grad_() for part in parts]
            weight = torch.randn(6, 4, device=device, requires_grad=True)
            bias = torch.randn(6, device=device, requires_grad=True)
            reference_weight = weight.detach().clone().requires_grad_()
            reference_bias = bias.detach().clone().requires_grad_()
            actual = compiled(NT(parts, ragged_dims=(0,), batch_first=batch_first), weight, bias)
            expected = project_and_transpose(
                NT(references, ragged_dims=(0,), batch_first=batch_first), reference_weight, reference_bias
            )
            assert actual.batch_first is not batch_first
            torch.testing.assert_close(actual.values(), expected.values())
            torch.testing.assert_close(
                torch.autograd.grad(actual.values().square().sum(), (*parts, weight, bias)),
                torch.autograd.grad(expected.values().square().sum(), (*references, reference_weight, reference_bias)),
            )

    def test_element_transpose(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 5, 7, device=device, dtype=float_dtype),
                torch.randn(4, 4, 6, device=device, dtype=float_dtype),
            ]
        )

        output = nt.transpose(-1, -2)
        alias = nt.mT
        reference = NT([tensor.transpose(-1, -2) for tensor in nt], **reference_options(nt))

        assert_close(output, reference)
        assert_close(alias, reference)
        assert output.shape == torch.Size([2, 4, 7, 5])

    @pytest.mark.parametrize(
        ("nested_transform", "element_transform"),
        [
            (lambda value: value.squeeze(2), lambda value: value.squeeze(1)),
            (lambda value: value.movedim(1, 3), lambda value: value.movedim(0, 2)),
        ],
        ids=("view", "axis-move"),
    )
    def test_view_like_gradients(self, device, float_dtype, nested_transform, element_transform):
        leaves = [
            torch.randn(2, 1, 3, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(3, 1, 3, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]

        output = nested_transform(NT(leaves))
        expected = [element_transform(reference) for reference in references]
        weights = [torch.randn_like(element) for element in expected]
        actual_loss = sum((element * weight).sum() for element, weight in zip(output, weights))
        expected_loss = sum((element * weight).sum() for element, weight in zip(expected, weights))
        actual_gradients = torch.autograd.grad(actual_loss, leaves)
        expected_gradients = torch.autograd.grad(expected_loss, references)

        for actual, reference in zip(output, expected):
            assert_close(actual, reference)
        for actual, reference in zip(actual_gradients, expected_gradients):
            assert_close(actual, reference)

    def test_swapaxes_batch_dim_raises(self):
        nt = NestedTensor([torch.ones(2, 2)])
        with pytest.raises(ValueError):
            torch.swapaxes(nt, 0, 1)

    def test_swapaxes(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        output = torch.swapaxes(nt, 1, 2)
        reference = torch.swapaxes(nt.tensor, 1, 2)
        assert_close(output, reference)

    def test_torch_permute_accepts_dims_sequence(self, device, float_dtype):
        nt = NestedTensor([torch.randn(2, 3, 4, device=device, dtype=float_dtype)])
        dims = (0, 3, 2, 1)
        reference = nt.permute(*dims)
        output = torch.permute(nt, dims)
        assert_close(output, reference)
        assert output.shape == reference.shape

    def test_unsqueeze_before_batch_preserves_samples(self):
        nt = NestedTensor([torch.tensor([1, 2]), torch.tensor([3, 4, 5])])
        output = torch.unsqueeze(nt, dim=0)
        assert output.batch_first is False
        assert_close(output.tensor, nt.tensor.unsqueeze(0))

    @pytest.mark.parametrize("transform", ["grad", "jvp", "vmap"])
    @pytest.mark.parametrize("inverse", [False, True])
    @pytest.mark.parametrize("factory", [False, True])
    @pytest.mark.parametrize("dim", [0, -1])
    def test_unsqueeze_transforms(self, device, transform, inverse, factory, dim):
        values = torch.randn(5, 2, device=device, dtype=torch.float64)
        direction = torch.randn_like(values)
        source = values if factory else NT(values.split((2, 3)), ragged_dims=(0,))
        vector = direction if factory else NT(direction.split((2, 3)), ragged_dims=(0,))

        def loss(value):
            if factory:
                value = NT(value.split((2, 3)), ragged_dims=(0,))
            output = torch.unsqueeze(value, dim)
            if inverse:
                output = torch.squeeze(output, dim)
            return output.sin().square().sum()

        def reference(value):
            return value.sin().square().sum()

        if transform == "grad":
            actual = torch.func.grad(loss)(source)
            actual = actual if factory else actual.values()
            expected = torch.func.grad(reference)(values)
        elif transform == "jvp":
            actual = torch.func.jvp(loss, (source,), (vector,))
            expected = torch.func.jvp(reference, (values,), (direction,))
        else:
            actual = torch.vmap(loss, in_dims=-1)(source)
            expected = torch.vmap(reference, in_dims=-1)(values)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("entry", ["function", "method"])
    @pytest.mark.parametrize("dim", [None, -1, (1, 2), ()])
    def test_squeeze_mutation(self, device, backend, entry, dim):

        def operation(value):
            value = value.unsqueeze(-1)
            if entry == "function":
                return torch.squeeze(value) if dim is None else torch.squeeze(value, dim)
            return value.squeeze() if dim is None else value.squeeze(dim)

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True, dynamic=True)
        for batch_size in (1, 2):
            parts = [torch.randn(3, device=device, dtype=torch.float64, requires_grad=True) for _ in range(batch_size)]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=()).sin()
            expected_parts = [part.sin() for part in references]
            expected = [part.unsqueeze(-1) for part in expected_parts]
            if dim != ():
                expected = [part.squeeze(-1) for part in expected]
            output = run(source)
            output.mul_(2)
            for part in expected:
                part.mul_(2)
            torch.testing.assert_close(output.unbind(), expected)
            torch.testing.assert_close(source.unbind(), expected_parts)
            torch.testing.assert_close(
                torch.autograd.grad(source.square().sum(), parts),
                torch.autograd.grad(sum(part.square().sum() for part in expected_parts), references),
            )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("case", ["flatten", "unflatten", "roundtrip", "reshape", "copy"])
    def test_shape_mutation(self, device, backend, case):

        def operation(value):
            if case == "flatten":
                return value.flatten(2, 3)
            if case == "unflatten":
                return value.unflatten(-1, (1, value.shape[-1]))
            if case == "roundtrip":
                sizes = tuple(value.shape[-2:])
                return value.flatten(2, 3).unflatten(-1, sizes)
            target = (*value.shape[:2], 6)
            return (value.transpose(2, 3) if case == "copy" else value).reshape(target)

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True, dynamic=True)
        for lengths, heads, width in (((2, 4), 2, 3), ((3, 7), 3, 2)):
            parts = [
                torch.randn(n, heads, width, device=device, dtype=torch.float64, requires_grad=True) for n in lengths
            ]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=(0,)).sin()
            expected_parts = [part.sin() for part in references]
            expected = []
            for part in expected_parts:
                if case == "unflatten":
                    result = part.unflatten(-1, (1, width))
                elif case == "roundtrip":
                    result = part.flatten(1).unflatten(-1, (heads, width))
                else:
                    result = (part.transpose(1, 2) if case == "copy" else part).reshape(part.shape[0], 6)
                expected.append(result)
            saved = source.values().square().sum()
            output = run(source)
            output.mul_(2)
            for part in expected:
                part.mul_(2)
            torch.testing.assert_close(output.unbind(), expected)
            torch.testing.assert_close(source.unbind(), expected_parts)
            torch.testing.assert_close(
                torch.autograd.grad(source.square().sum(), parts, retain_graph=True),
                torch.autograd.grad(sum(part.square().sum() for part in expected_parts), references, retain_graph=True),
            )
            torch.testing.assert_close(
                torch.autograd.grad(output.square().sum(), parts, retain_graph=True),
                torch.autograd.grad(sum(part.square().sum() for part in expected), references),
            )
            if case != "copy":
                with pytest.raises(RuntimeError, match="modified"):
                    torch.autograd.grad(saved, parts)
            else:
                torch.autograd.grad(saved, parts)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("entry", ["function", "method"])
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("dim", [0, 1])
    def test_unsqueeze_grad(self, device, entry, backend, dim):
        parts = [torch.tensor(value, device=device, dtype=torch.float64, requires_grad=True) for value in (2.0, 3.0)]
        references = [part.detach().clone().requires_grad_() for part in parts]

        def view(value):
            return torch.unsqueeze(value, dim) if entry == "function" else value.unsqueeze(dim)

        compiled = torch.compile(view, backend=backend, fullgraph=True)
        output = compiled(NT(parts))
        expected = torch.stack(references).unsqueeze(dim)
        torch.testing.assert_close(output.tensor, expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.square().sum(), parts),
            torch.autograd.grad(expected.square().sum(), references),
        )

    def test_batch_second_unsqueeze(self):
        nt = NestedTensor([torch.tensor([1, 2])], batch_first=False)
        with pytest.raises(ValueError):
            torch.unsqueeze(nt, dim=0)
        with pytest.raises(ValueError):
            torch.unsqueeze(nt, dim=1)
        output = torch.unsqueeze(nt, dim=2)
        assert output.batch_first is False
        assert output.tensor.shape == torch.Size([2, 1, 1])

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_moved_axis_broadcast_gradients(self, device, backend, float_dtype):
        lengths = (3, 5) if backend is None else (2, 3)
        template = NT(
            [torch.empty(length, 5, 2, device=device, dtype=float_dtype) for length in lengths], ragged_dims=(0,)
        )
        values = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)
        centers = torch.linspace(2, 22, 2, device=device, dtype=float_dtype)

        def radial(structure, packed):
            source = structure.packed_like(packed).movedim(2, 3).unsqueeze(-1)
            return torch.exp(-(((source - centers) / 10) ** 2)).flatten(start_dim=-2)

        run = radial if backend is None else torch.compile(radial, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values)
        expected = tuple(
            torch.exp(-(((part.movedim(1, 2).unsqueeze(-1) - centers) / 10) ** 2)).flatten(start_dim=-2)
            for part in values.split(lengths)
        )
        assert output.shape == (2, max(lengths), 2, 10)
        assert output.ragged_dims == (0,)
        assert_close(output.unbind(), expected)
        probes = [torch.randn_like(part) for part in expected]
        assert_close(
            torch.autograd.grad(sum((part * probe).sum() for part, probe in zip(output.unbind(), probes)), values),
            torch.autograd.grad(sum((part * probe).sum() for part, probe in zip(expected, probes)), values),
        )

    def test_movedim(self, device, float_dtype):
        a = torch.randn(3, 4, 5, device=device, dtype=float_dtype)
        b = torch.randn(2, 4, 5, device=device, dtype=float_dtype)
        nt = NT([a, b])
        # dim -1 -> dim 1 in NestedTensor means last -> second
        result = torch.movedim(nt, -1, 1)
        ref = torch.moveaxis(nt, -1, 1)
        assert_close(result[0], ref[0])
        assert_close(result[1], ref[1])

    def test_pairwise_grid(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(26, 8, device=device, dtype=float_dtype),
                torch.randn(14, 8, device=device, dtype=float_dtype),
                torch.randn(9, 8, device=device, dtype=float_dtype),
            ]
        )
        output = nt.unsqueeze(1) * nt.unsqueeze(2)
        reference = NT(
            [torch.unsqueeze(t, 0) * torch.unsqueeze(t, 1) for t in nt],
            batch_first=nt.batch_first,
            padding_value=nt.padding_value,
            mask_value=nt.mask_value,
        )
        assert_close(output, reference)
        assert output.shape == torch.Size([3, 26, 26, 8])
        assert [tuple(element.shape) for element in output] == [(26, 26, 8), (14, 14, 8), (9, 9, 8)]

    def test_masked_pairwise_grid(self, device, float_dtype):
        dense = torch.randn(1, 5, 3, device=device, dtype=float_dtype)
        mask = torch.ones(1, 5, device=device, dtype=torch.bool)
        nt = NestedTensor.from_tensor_mask(dense, mask)

        output = nt.unsqueeze(1) * nt.unsqueeze(2)
        reference = torch.unsqueeze(dense, 1) * torch.unsqueeze(dense, 2)

        assert output.shape == torch.Size([1, 5, 5, 3])
        assert [tuple(element.shape) for element in output] == [(5, 5, 3)]
        assert_close(output, reference)

        channels_first = torch.transpose(output, 1, 3)
        normalized = torch.nn.functional.group_norm(channels_first, 1)
        assert normalized.shape == torch.Size([1, 3, 5, 5])
        assert_close(normalized, torch.nn.functional.group_norm(torch.transpose(reference, 1, 3), 1))


class TestDist:

    def test_dist(self, device, float_dtype):
        a = NT(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ]
        )
        b = NT(
            [
                torch.tensor([2.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([1.0], device=device, dtype=float_dtype),
            ],
            **reference_options(a),
        )
        output = torch.dist(a, b, p=2)
        reference = torch.stack([torch.dist(x, y, p=2) for x, y in zip(a, b)])
        assert_close(output, reference)


class TestEinsum:

    @pytest.mark.parametrize(
        "equation,shape,rows,batched",
        [
            ("...ij,jk->...ik", (4, 2, 3), 3, False),
            ("...ij,...jk->...ik", (2, 3), 1, False),
            ("...i,...ij->...j", (3,), 1, False),
            ("...ij,...jk->...ik", (2, 4, 3), 1, True),
            ("...i,...ij->...j", (2, 3), 1, True),
        ],
    )
    def test_ragged_columns(self, device, equation, shape, rows, batched):
        parts = [torch.randn(rows, n, device=device, requires_grad=True) for n in (2, 4)]
        weight = torch.randn(shape, device=device, requires_grad=True)
        actual = torch.einsum(equation, weight, NT(parts, batch_first=False)).unbind(1)
        expected = [torch.einsum(equation, weight[i] if batched else weight, part) for i, part in enumerate(parts)]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        inputs = (weight, *parts)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
        )

    def test_projection_promotion(self, device):
        parts = [torch.randn(n, 1, device=device) for n in (2, 4)]
        weight = torch.randn(3, 1, 2, dtype=torch.float64, device=device)
        actual = torch.einsum("bls,hsk->bhlk", NT(parts), weight)
        expected = [torch.einsum("ls,hsk->hlk", part, weight) for part in parts]
        torch.testing.assert_close(actual.unbind(), expected)

    @pytest.mark.parametrize("equation", ["ij,jk->ik", "ij,...jk->...ik"])
    @pytest.mark.parametrize("batch_first", [False, True])
    def test_singleton_contraction(self, device, equation, batch_first):
        parts = [torch.randn(n, 1, device=device, requires_grad=True) for n in (2, 4)]
        shape = (2, 3, 2) if "..." in equation else (3, 2)
        weight = torch.randn(shape, device=device, requires_grad=True)
        actual = torch.einsum(equation, NT(parts, batch_first=batch_first), weight).unbind(0 if batch_first else 1)
        expected = [torch.einsum(equation, part, weight) for part in parts]
        torch.testing.assert_close(actual, expected)
        probes = [torch.ones_like(part) for part in expected]
        inputs = (*parts, weight)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
        )

    @pytest.mark.parametrize("equation", ["bhk,bhlk->bhl", "bhl,bhlv->bhv"])
    def test_transposed_heads(self, device, equation):
        parts = [torch.arange(4 * n, device=device, dtype=torch.float64).reshape(2, n, 2) for n in (2, 3)]
        for part in parts:
            part.requires_grad_()
        states = NT(parts).transpose(1, 3)
        if equation == "bhk,bhlk->bhl":
            lhs = torch.ones(2, 2, 2, device=device, dtype=torch.float64, requires_grad=True)
            inputs = (lhs, *parts)
            weights = lhs.unbind()
        else:
            weights = [torch.ones_like(part[..., 0], requires_grad=True) for part in parts]
            inputs = (*weights, *parts)
            lhs = NT(weights)
        actual = torch.einsum(equation, lhs, states).unbind()
        expected = [
            torch.einsum(equation.replace("b", ""), weight, part.transpose(0, 2))
            for weight, part in zip(weights, parts)
        ]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
        )

    @staticmethod
    def _einsum_operands(
        equation,
        lengths,
        *,
        device="cpu",
        dtype=None,
        requires_grad=False,
    ):
        if equation == "bli,bli->bl":
            lhs_template = NT(
                [torch.empty(length, 4, device=device, dtype=dtype) for length in lengths],
                ragged_dims=(0,),
            )
            rhs_template = NT(
                [torch.empty(length, 4, device=device, dtype=dtype) for length in lengths],
                ragged_dims=(0,),
            )
            lhs_values = torch.randn_like(lhs_template.values(), requires_grad=requires_grad)
            rhs_values = torch.randn_like(rhs_template.values(), requires_grad=requires_grad)
        elif equation == "blqp,blyq->blyp":
            lhs_template = NT(
                [torch.empty(length, 3, 4, device=device, dtype=dtype) for length in lengths],
                ragged_dims=(0,),
            )
            rhs_template = NT(
                [torch.empty(length, 5, 3, device=device, dtype=dtype) for length in lengths],
                ragged_dims=(0,),
            )
            lhs_values = torch.randn_like(lhs_template.values(), requires_grad=requires_grad)
            rhs_values = torch.randn_like(rhs_template.values(), requires_grad=requires_grad)
        else:
            raise AssertionError(f"unsupported test equation {equation}")
        return lhs_template.packed_like(lhs_values), rhs_template.packed_like(rhs_values)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    @pytest.mark.parametrize("equation", ["bli,bli->bl", "blqp,blyq->blyp"])
    def test_bilinear_gradients(self, equation, device, backend, float_dtype):
        lengths = (2, 5) if backend is None else (2, 3)
        lhs, rhs = self._einsum_operands(equation, lengths, device=device, dtype=float_dtype, requires_grad=True)
        lhs_values, rhs_values = lhs.values(), rhs.values()
        packed_equation = "xi,xi->x" if equation == "bli,bli->bl" else "xqp,xyq->xyp"
        expected = torch.einsum(packed_equation, lhs_values, rhs_values)
        if backend is None:
            output = torch.einsum(equation, lhs, rhs)
            assert output.ragged_dims == (0,)
            actual = output.values()
        else:

            def contract(left_template, left, right_template, right):
                return torch.einsum(
                    equation, left_template.packed_like(left), right_template.packed_like(right)
                ).values()

            run = torch.compile(contract, backend=backend, fullgraph=True, dynamic=True)
            actual = run(
                lhs.packed_like(torch.empty_like(lhs_values)),
                lhs_values,
                rhs.packed_like(torch.empty_like(rhs_values)),
                rhs_values,
            )
        probe = torch.randn_like(expected)
        assert_close(actual, expected)
        assert_close(
            torch.autograd.grad(actual, (lhs_values, rhs_values), probe),
            torch.autograd.grad(expected, (lhs_values, rhs_values), probe),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_einsum_matmul_equation_compile_fullgraph(self, device, float_dtype):
        a = torch.randn(2, 3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 3, 4, device=device, dtype=float_dtype)
        w = torch.randn(4, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        compiled = torch.compile(lambda x, y: torch.einsum("...ij,jk->...ik", x, y), backend="inductor", fullgraph=True)
        result = compiled(nt, w)
        reference = NT(
            [
                torch.einsum("...ij,jk->...ik", a, w),
                torch.einsum("...ij,jk->...ik", b, w),
            ],
            **reference_options(nt),
        )
        assert_close(result, reference)

    def test_einsum_matmul_equation_with_ellipsis(self, device, float_dtype):
        a = torch.randn(2, 3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 3, 4, device=device, dtype=float_dtype)
        w = torch.randn(4, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.einsum("...ij,jk->...ik", nt, w)
        reference = NT(
            [
                torch.einsum("...ij,jk->...ik", a, w),
                torch.einsum("...ij,jk->...ik", b, w),
            ],
            **reference_options(nt),
        )
        assert_close(result, reference)

    def test_einsum_matrix_vector_equation(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 4, device=device, dtype=float_dtype)
        w = torch.randn(4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.einsum("ij,j->i", nt, w)
        reference = NT([torch.einsum("ij,j->i", a, w), torch.einsum("ij,j->i", b, w)], **reference_options(nt))
        assert_close(result, reference)

    def test_einsum_mismatched_batch_lengths_raises(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, device=device, dtype=float_dtype)
        nt1 = NT([a, a])
        nt2 = NT([b])
        with pytest.raises(ValueError, match="einsum: NestedTensor batch length mismatch"):
            torch.einsum("ij,ij->i", nt1, nt2)

    def test_einsum_nt_times_tensor(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 4, device=device, dtype=float_dtype)
        w = torch.randn(4, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.einsum("ij,jk->ik", nt, w)
        assert_close(result[0], torch.einsum("ij,jk->ik", a, w))
        assert_close(result[1], torch.einsum("ij,jk->ik", b, w))

    def test_einsum_vector_matrix_equation(self, device, float_dtype):
        v = torch.randn(4, device=device, dtype=float_dtype)
        a = torch.randn(4, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 5, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.einsum("i,ij->j", v, nt)
        reference = NT([torch.einsum("i,ij->j", v, a), torch.einsum("i,ij->j", v, b)], **reference_options(nt))
        assert_close(result, reference)

    def test_einsum_pairwise_nested_operands(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 3, device=device, dtype=float_dtype),
                torch.randn(6, 3, device=device, dtype=float_dtype),
                torch.randn(5, 3, device=device, dtype=float_dtype),
            ]
        )
        weights = torch.randn(3, 3, device=device, dtype=float_dtype)
        output = torch.einsum("bia,ac,bjc->bij", nt, weights, nt)
        reference = NT([torch.einsum("ia,ac,jc->ij", t, weights, t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_einsum_broadcast_dense_batch(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(5, 4, device=device, dtype=float_dtype),
                torch.randn(7, 4, device=device, dtype=float_dtype),
            ]
        )
        dense = torch.randn(1, 7, 4, device=device, dtype=float_dtype)
        output = torch.einsum("blc,bmc->blm", nt, dense)
        reference = NT([torch.einsum("lc,mc->lm", t, dense[0]) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_einsum_global_query_compile(self, device, float_dtype):
        hidden_states = NT(
            torch.randn(5, 7, device=device, dtype=float_dtype),
            torch.randn(9, 7, device=device, dtype=float_dtype),
        )
        query_states = torch.randn(2, 3, 11, device=device, dtype=float_dtype)
        key_weight = torch.randn(3, 7, 11, device=device, dtype=float_dtype)
        value_weight = torch.randn(3, 7, 13, device=device, dtype=float_dtype)

        def einsums(hidden_states, query_states, key_weight, value_weight):
            key_states = torch.einsum("bls,hsk->bhlk", hidden_states, key_weight)
            value_states = torch.einsum("bls,hsv->bhlv", hidden_states, value_weight)
            attention_scores = torch.einsum("bhk,bhlk->bhl", query_states, key_states)
            context = torch.einsum("bhl,bhlv->bhv", attention_scores, value_states)
            return key_states, attention_scores, context

        compiled = torch.compile(einsums, backend="inductor", fullgraph=True)
        key_states, attention_scores, context = compiled(hidden_states, query_states, key_weight, value_weight)

        key_reference = NT(
            [torch.einsum("ls,hsk->hlk", hidden_state, key_weight) for hidden_state in hidden_states],
            **reference_options(hidden_states),
        )
        value_reference = NT(
            [torch.einsum("ls,hsv->hlv", hidden_state, value_weight) for hidden_state in hidden_states],
            **reference_options(hidden_states),
        )
        score_reference = NT(
            [
                torch.einsum("hk,hlk->hl", query_states[index], key_state)
                for index, key_state in enumerate(key_reference)
            ],
            **reference_options(hidden_states),
        )
        context_reference = NT(
            [torch.einsum("hl,hlv->hv", score, value) for score, value in zip(score_reference, value_reference)],
            **reference_options(hidden_states),
        )

        assert_close(key_states, key_reference)
        assert_close(attention_scores, score_reference)
        # Packed and per-sample contractions reduce in a different order. The
        # discrepancy compounds across four low-precision contractions, so use
        # a dtype-aware end-to-end tolerance rather than an FP32-like constant.
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-4, 1e-4),
            fp16=(2e-2, 7e-3),
            bf16=(8e-2, 5e-2),
        )
        assert_close(context, context_reference, atol=atol, rtol=rtol)

    def test_einsum_global_query_bad_layout(self, device, float_dtype):
        hidden_states = NT(
            torch.randn(4, 5, device=device, dtype=float_dtype),
            torch.randn(4, 9, device=device, dtype=float_dtype),
        )
        key_weight = torch.randn(3, 4, 11, device=device, dtype=float_dtype)

        with pytest.raises(RuntimeError, match="subscript s has size"):
            torch.einsum("bls,hsk->bhlk", hidden_states, key_weight)


class TestFlattenUnflatten:

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_empty_mixed_axes(self, device, batch_first):
        parts = [torch.randn(2, n, 3, device=device, requires_grad=True) for n in (2, 4)]
        source = NT(parts, batch_first=batch_first)
        empty = source[:0] if batch_first else source[:, :0]
        output = empty.flatten(2)
        torch.testing.assert_close(output.tensor, empty.tensor.flatten(2))
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), parts), tuple(torch.zeros_like(part) for part in parts)
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_nonleading_ragged_copying_reshape(self, device, backend, batch_first):

        def reshape(value):
            return value.transpose(1, 2).reshape(2, -1) if batch_first else value.transpose(0, 2).reshape(-1, 2)

        operation = (
            reshape if backend is None else torch.compile(reshape, backend=backend, fullgraph=True, dynamic=True)
        )
        for lengths in ((2, 3), (0, 4), (3, 5), (0, 0)):
            parts = [torch.randn(n, 4, device=device, dtype=torch.float64, requires_grad=True) for n in lengths]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first).sin()
            output = operation(source)
            expected = [part.sin().T.reshape(-1) for part in references]
            torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
            assert output.batch_first == batch_first

            # This permutation requires a copy for nonempty nonsingleton samples.
            # Changing the result must preserve its derivative and the source values.
            output.mul_(2)
            expected = [part * 2 for part in expected]
            torch.testing.assert_close(source.unbind(0 if batch_first else 1), [part.sin() for part in parts])
            torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
            torch.testing.assert_close(
                torch.autograd.grad(output.square().sum(), parts),
                torch.autograd.grad(sum(part.square().sum() for part in expected), references),
            )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("method,keyword", [(torch.Tensor.view, "size"), (torch.Tensor.reshape, "shape")])
    def test_native_signature(self, device, method, keyword, backend):
        parts = [torch.arange(6.0, device=device).requires_grad_() for _ in range(2)]
        source = NT(parts, ragged_dims=(0,))

        def operation(value):
            return method(value, **{keyword: (3, 2)})

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True)
        output = run(source)
        torch.testing.assert_close(output.unbind(), [part.reshape(3, 2) for part in parts])
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts), [2 * part for part in parts]
        )
        with pytest.raises(TypeError):
            method(source, (3, 2), **{keyword: (3, 2)})
        with pytest.raises(TypeError):
            method(source)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize(
        "source_dtype,dtype",
        [
            (torch.float32, torch.int32),
            (torch.float32, torch.uint8),
            (torch.float32, torch.float64),
            (torch.complex64, torch.float64),
        ],
    )
    @pytest.mark.parametrize("ragged", [False, True])
    def test_dtype_view(self, device, source_dtype, dtype, ragged, backend):
        shapes = [(2, 4), (3, 6 if ragged else 4)]
        source = NT(
            [
                torch.arange(math.prod(shape), device=device, dtype=torch.float32)
                .to(source_dtype)
                .reshape(shape)
                .requires_grad_()
                for shape in shapes
            ],
            ragged_dims=(0, 1) if ragged else (0,),
        ).sin()
        expected = [part.view(dtype) for part in source.unbind()]
        loss = source.square().sum()
        native_loss = torch.ops.aten.square.default(source).sum()

        def operation(value):
            return torch.Tensor.view(value, dtype)

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True)
        if backend is not None and (
            source_dtype.itemsize != dtype.itemsize or source_dtype.is_complex != dtype.is_complex
        ):
            with pytest.raises(torch._dynamo.exc.Unsupported, match="eager-only"):
                run(source)
            return
        output = run(source)
        torch.testing.assert_close(output.unbind(), expected)
        assert not output.requires_grad
        output.zero_()
        torch.testing.assert_close(source.values(), torch.zeros_like(source.values()))
        with pytest.raises(RuntimeError, match="modified"):
            loss.backward(torch.ones_like(loss))
        with pytest.raises(RuntimeError, match="modified"):
            native_loss.backward(torch.ones_like(native_loss))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("batch_first", [False, True])
    @pytest.mark.parametrize("batched", [False, True])
    def test_dense_template(self, device, batch_first, batched, backend):
        parts = [torch.arange(6.0, device=device, dtype=torch.float64).requires_grad_() for _ in range(2)]
        source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
        shape = (2, 3, 2) if batch_first else (3, 2, 2)
        reference = torch.empty(shape if batched else (3, 2), device=device)

        def reshape(value, template):
            return value.reshape_as(template)

        operation = reshape if backend is None else torch.compile(reshape, backend=backend, fullgraph=True)
        output = operation(source, reference)
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), [part.reshape(3, 2) for part in parts])
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts), [2 * part for part in parts]
        )

    @pytest.mark.parametrize("transposed", [False, True])
    def test_view_as(self, device, transposed):
        parts = [torch.arange(n * n, device=device, dtype=torch.float64).requires_grad_() for n in (2, 3)]
        source = NT(parts, ragged_dims=(0,))
        reference = NT([torch.empty(n, n, device=device) for n in (2, 3)], ragged_dims=(0, 1))
        if transposed:
            reference = reference.transpose(1, 2)
        output = source.view_as(reference)
        expected = tuple(part.view(n, n) for part, n in zip(parts, (2, 3)))
        torch.testing.assert_close(output.unbind(0), expected)
        native = torch.ops.aten.view_as.default(self=source, other=reference)
        torch.testing.assert_close(native.unbind(0), expected)
        torch.testing.assert_close(torch.autograd.grad(output.square().sum(), parts), tuple(2 * part for part in parts))
        with torch.no_grad():
            source.values().add_(7)
            torch.testing.assert_close(output.values(), source.values())

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_dense_ragged_view_gradients(self, device, batch_first):
        shapes = ((2, 3), (3, 2))
        source = torch.randn(2, 6, device=device, dtype=torch.float64, requires_grad=True)
        value = source if batch_first else source.transpose(0, 1)
        template = NT([torch.empty(shape, device=device) for shape in shapes], batch_first=batch_first)
        output = value.view_as(template)
        batch_dim = 0 if batch_first else 1
        actual = output.unbind(batch_dim)
        torch.testing.assert_close(actual, [row.view(shape) for row, shape in zip(source, shapes)])
        loss = sum(part.square().sum() for part in actual)
        torch.testing.assert_close(torch.autograd.grad(loss, source)[0], 2 * source)

        with torch.no_grad():
            source.add_(1)
        torch.testing.assert_close(output.unbind(batch_dim), [row.view(shape) for row, shape in zip(source, shapes)])

    def test_view_strides(self, device):
        uniform = NT([torch.arange(6.0, device=device), torch.arange(6.0, device=device)], ragged_dims=(0,))
        dense_reference = torch.empty(3, 2, device=device)
        torch.testing.assert_close(
            uniform.view_as(dense_reference).unbind(0),
            tuple(part.view_as(dense_reference) for part in uniform.unbind(0)),
        )
        parts = [torch.arange(n * 3.0, device=device).reshape(n, 3) for n in (2, 4)]
        contiguous = NT(parts, ragged_dims=(0,))
        viewed = contiguous.view(1, -1)
        torch.testing.assert_close(viewed.unbind(0), tuple(part.view(1, -1) for part in parts))
        contiguous.values().add_(7)
        torch.testing.assert_close(viewed.unbind(0), tuple((part + 7).view(1, -1) for part in parts))
        source = NT(parts, ragged_dims=(0,)).transpose(1, 2)
        with pytest.raises(RuntimeError, match="view size is not compatible"):
            source.view(-1)
        torch.testing.assert_close(source.reshape(-1).unbind(0), tuple(part.T.reshape(-1) for part in parts))

    @pytest.mark.parametrize("method", ["view_as", "reshape_as"])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("capacity", [4, 6])
    def test_view_as_capacity(self, device, method, batch_first, capacity):
        parts = [torch.randn(4, 3, dtype=torch.double, device=device, requires_grad=True) for _ in range(2)]
        values = torch.cat(parts)
        offsets, sizes = torch.tensor([0, 4, 8]), torch.tensor([[4, 3], [4, 3]])
        source = NT.from_packed(
            values,
            offsets,
            sizes,
            ragged_dims=(0,),
            outer_size=(2, 6, 3) if batch_first else (6, 2, 3),
            batch_first=batch_first,
        ).transpose(1 if batch_first else 0, 2)
        template = NT.from_packed(
            torch.empty_like(values),
            offsets,
            sizes,
            ragged_dims=(0,),
            outer_size=(2, capacity, 3) if batch_first else (capacity, 2, 3),
            batch_first=batch_first,
        ).transpose(1 if batch_first else 0, 2)
        output = getattr(source, method)(template)
        assert output.shape == output.tensor.shape == template.shape
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), [part.T for part in parts])
        actual = output.values()
        probe = torch.randn_like(values)
        torch.testing.assert_close(torch.autograd.grad(actual, parts, probe), torch.autograd.grad(values, parts, probe))
        if method == "view_as":
            with torch.no_grad():
                output.add_(1)
                torch.testing.assert_close(source.unbind(0 if batch_first else 1), [part.T + 1 for part in parts])

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("method", ["reshape_as", "view_as"])
    @pytest.mark.parametrize(
        ("backend", "shape", "batches", "native", "batch_first"),
        [
            (None, (0,), (1, 2), False, True),
            (None, (0,), (2, 1), True, False),
            (None, (0,), (0, 1), True, True),
            (None, (0,), (1, 0), False, False),
            (None, (2, 0), (1, 2), True, False),
            (None, (2, 0), (2, 1), False, True),
            (None, (2, 0), (0, 1), False, False),
            (None, (2, 0), (1, 0), True, True),
            ("aot_eager", (0,), (1, 2), False, True),
            ("aot_eager", (2, 0), (0, 1), True, False),
            ("inductor", (0,), (2, 1), True, False),
            ("inductor", (2, 0), (1, 0), False, True),
        ],
    )
    def test_reference_view_rejects_different_batches(
        self, device, backend, method, native, batch_first, shape, batches
    ):

        def batch(count):
            value = NT(
                [torch.empty(shape, device=device) for _ in range(max(count, 1))],
                ragged_dims=(0,),
                batch_first=batch_first,
            )
            return value.narrow(0 if batch_first else 1, 0, count) if count == 0 else value

        source, reference = (batch(count) for count in batches)
        native_operation = (
            torch.ops.aten.reshape_as.default if method == "reshape_as" else torch.ops.aten.view_as.default
        )

        def operation(value, template):
            return native_operation(value, template) if native else getattr(value, method)(template)

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True)
        with pytest.raises(RuntimeError, match="matching batch sizes"):
            run(source, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("method", ["reshape_as", "view_as"])
    @pytest.mark.parametrize("source_batch_first", [True, False])
    @pytest.mark.parametrize("reference_batch_first", [True, False])
    def test_reference_view_batch_placement(self, device, backend, method, source_batch_first, reference_batch_first):
        parts = [torch.arange(n * 3.0, device=device, dtype=torch.float64).requires_grad_() for n in (2, 4)]
        source = NT(parts, ragged_dims=(0,), batch_first=source_batch_first)
        reference = NT(
            [torch.empty(n, 3, device=device) for n in (2, 4)],
            ragged_dims=(0,),
            batch_first=reference_batch_first,
        )

        def operation(value, template):
            return getattr(value, method)(template)

        run = operation if backend is None else torch.compile(operation, backend=backend, fullgraph=True)
        output = run(source, reference)
        expected = tuple(part.view(n, 3) for part, n in zip(parts, (2, 4)))
        batch_dim = 0 if reference_batch_first else 1
        assert output.batch_first is reference_batch_first
        torch.testing.assert_close(output.unbind(batch_dim), expected)
        torch.testing.assert_close(torch.autograd.grad(output.square().sum(), parts), tuple(2 * part for part in parts))
        with torch.no_grad():
            output.add_(2)
            torch.testing.assert_close(source.unbind(0 if source_batch_first else 1), tuple(part + 2 for part in parts))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("transposed", [True, False])
    def test_reshape_as(self, device, batch_first, transposed, native, backend):
        parts = [torch.randn(n * n, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 3)]
        source = NT(parts, ragged_dims=(0,), batch_first=batch_first, padding_value=-1, mask_value=False)
        reference = NT(
            [torch.empty(n, n, device=device) for n in (2, 3)],
            ragged_dims=(0, 1),
            batch_first=batch_first,
            padding_value=99,
            mask_value=True,
        )
        if transposed:
            reference = reference.transpose(1, 2) if batch_first else reference.transpose(0, 2)

        def reshape(value, template):
            if native:
                return torch.ops.aten.reshape_as.default(self=value, other=template)
            return value.reshape_as(template)

        operation = reshape if backend is None else torch.compile(reshape, backend=backend, fullgraph=True)
        output = operation(source, reference)
        expected = [part.reshape(n, n) for part, n in zip(parts, (2, 3))]
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
        assert output.ragged_dims == reference.ragged_dims
        assert output.padding_value == source.padding_value
        assert output.mask_value == source.mask_value
        gradients = torch.autograd.grad(output.square().sum(), parts)
        torch.testing.assert_close(gradients, [2 * part for part in parts])
        with torch.inference_mode():
            torch.testing.assert_close(source.reshape_as(reference).unbind(0 if batch_first else 1), expected)
        with pytest.raises(RuntimeError, match="same number"):
            NT([torch.ones(3), torch.ones(9)], ragged_dims=(0,)).reshape_as(reference)
        wrong = NT(
            [torch.ones(length, device=device, dtype=torch.float64) for length in (5, 8)],
            ragged_dims=(0,),
            batch_first=batch_first,
        )
        with pytest.raises(RuntimeError, match="same number"):
            operation(wrong, reference)

    def test_rectangular_sample_boundaries(self, device):
        parts = tuple(torch.randn(2, 3, 8, device=device, requires_grad=True) for _ in range(2))
        source = NT(parts, ragged_dims=())
        heads = source.unflatten(-1, (2, 4))
        torch.testing.assert_close(heads.unbind(), tuple(part.unflatten(-1, (2, 4)) for part in parts))
        merged = heads.transpose(-3, -2).flatten(-2)
        assert merged.ragged_dims == ()
        expected = tuple(part.unflatten(-1, (2, 4)).transpose(-3, -2).flatten(-2) for part in parts)
        torch.testing.assert_close(merged.unbind(), expected)
        gradients = tuple(torch.randn_like(part) for part in expected)
        torch.testing.assert_close(
            torch.autograd.grad(merged.unbind(), parts, gradients),
            torch.autograd.grad(expected, parts, gradients),
        )

    def test_flatten_and_unflatten_round_trip(self):
        nt = NT(
            [
                torch.arange(8, dtype=torch.float32).reshape(2, 2, 2),
                torch.arange(8, 16, dtype=torch.float32).reshape(2, 2, 2),
            ]
        )
        flattened = torch.flatten(nt, start_dim=1)
        reference = torch.flatten(nt.tensor, start_dim=1)
        assert_close(flattened, reference)
        unflattened = torch.unflatten(flattened, dim=1, sizes=(2, 2, 2))
        assert_close(unflattened, nt)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize(
        "spatial_sizes",
        [((2, 4), (2, 4)), ((2, 4), (3, 4)), ((2, 6), (5, 2))],
        ids=["equal", "unequal", "different-axis-maxima"],
    )
    def test_ragged_spatial_axes_structure_vjp(self, device, batch_first, spatial_sizes):
        parts = [
            torch.randn(3, height, width, device=device, dtype=torch.float64, requires_grad=True)
            for height, width in spatial_sizes
        ]
        source = NT(parts, ragged_dims=(1, 2), batch_first=batch_first)
        flattened = source.flatten(2)
        max_tokens = max(height * width for height, width in spatial_sizes)
        expected_shape = (2, 3, max_tokens) if batch_first else (3, 2, max_tokens)
        assert flattened.shape == expected_shape
        assert flattened.ragged_dims == (1,)
        tokens = flattened.transpose(1, 2) if batch_first else flattened.transpose(0, 2)
        positions = [
            torch.randn(height * width, 3, device=device, dtype=torch.float64) for height, width in spatial_sizes
        ]
        position = NT(positions, ragged_dims=(0,), batch_first=batch_first)
        output = tokens + position
        expected = [part.flatten(1).T + position for part, position in zip(parts, positions)]
        assert output.ragged_dims == (0,)
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
        gradients = torch.autograd.grad(output.values().square().sum(), parts)
        expected_gradients = torch.autograd.grad(sum(value.square().sum() for value in expected), parts)
        torch.testing.assert_close(gradients, expected_gradients)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("ragged_rank", [2, 3])
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_dynamic_flatten(self, device, batch_first, ragged_rank, backend):
        compiled = torch.compile(lambda value: value.flatten(2), backend=backend, fullgraph=True, dynamic=True)
        shapes = [((2, 5), (4, 3)), ((4, 5), (1, 2))]
        for spatial_shapes in shapes:
            parts = [
                torch.randn(3, *spatial, *((2,) if ragged_rank == 3 else ()), device=device, requires_grad=True)
                for spatial in spatial_shapes
            ]
            source = NT(parts, batch_first=batch_first, ragged_dims=tuple(range(1, ragged_rank + 1)))
            output = compiled(source)
            expected = [part.flatten(1) for part in parts]
            expected_shape = (2, 3, max(part.shape[-1] for part in expected))
            if not batch_first:
                expected_shape = (expected_shape[1], expected_shape[0], expected_shape[2])
            assert tuple(output.shape) == expected_shape
            torch.testing.assert_close(output.unbind(0 if batch_first else 1), tuple(expected))
            gradients = torch.autograd.grad(output.values().square().sum(), parts)
            expected_gradients = torch.autograd.grad(sum(part.square().sum() for part in expected), parts)
            torch.testing.assert_close(gradients, expected_gradients)

    def test_static_dims_multi_ragged(self):
        nt = NT(
            [
                torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5),
                torch.arange(3 * 2 * 4 * 5, dtype=torch.float32).reshape(3, 2, 4, 5),
            ]
        )
        output = torch.flatten(nt, start_dim=3)
        reference = NT([torch.flatten(t, start_dim=2) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("transposed", [False, True], ids=["canonical", "transposed"])
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_static_tail_roundtrip(self, transposed, backend):
        template = NT([torch.empty(2, 2, 2, 4), torch.empty(3, 3, 2, 4)], ragged_dims=(0, 1))
        if transposed:
            template = template.transpose(1, 2)
        values = torch.randn_like(template.values(), requires_grad=True)

        def roundtrip(structure, packed):
            source = structure.packed_like(packed)
            return source.flatten(-2).unflatten(-1, (2, 4))

        run = roundtrip if backend is None else torch.compile(roundtrip, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values)
        assert output.shape == template.shape
        assert output.ragged_dims == template.ragged_dims
        assert_close(output.values(), values)
        assert_close(torch.autograd.grad(output.values().square().sum(), values)[0], 2 * values)

    def test_flatten_all(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([[1, 2], [3, 4]], device=device, dtype=float_dtype),
                torch.tensor([[5, 6], [7, 8]], device=device, dtype=float_dtype),
            ]
        )
        output = torch.flatten(nt, start_dim=0)
        assert isinstance(output, torch.Tensor)
        assert_close(output, torch.flatten(nt.tensor, start_dim=0))

    def test_spatial_batch_rows(self):
        # flatten(0, 1) on a ragged_rank>=2 NT collapses (batch + first ragged dim) into the batch
        # while a ragged dim remains -> an NT of sum(L_i) rows (each (M_i, ...)), the "rows of the grid"
        # view (e.g. for a packed row LSTM), instead of densifying to the padded max length.
        grid = NestedTensor([torch.randn(4, 4, 3), torch.randn(6, 6, 3)])
        rows = grid.flatten(0, 1)
        assert len(rows.ragged_dims) == 1
        assert [tuple(x.shape) for x in rows] == [(4, 3)] * 4 + [(6, 3)] * 6
        ref = [r for i in range(len(grid)) for r in grid[i].unbind(0)]
        assert all(torch.equal(rows[k], ref[k]) for k in range(len(ref)))

    def test_flatten_batch_first_false_rows(self):
        parts = [torch.randn(4, 4, 3), torch.randn(6, 6, 3)]
        grid = NestedTensor(parts, batch_first=False)
        rows = grid.flatten(0, 1)
        assert rows.batch_first is True
        assert rows.shape == torch.Size((10, 6, 3))
        assert [tuple(x.shape) for x in rows] == [(4, 3), (6, 3)] * 4 + [(6, 3)] * 2
        ref = []
        for row in range(6):
            ref.extend(part[row] for part in parts if row < part.shape[0])
        assert all(torch.equal(rows[index], ref[index]) for index in range(len(ref)))

    def test_flatten_batch_middle(self):
        parts = [torch.randn(n, n, 3, requires_grad=True) for n in (4, 6)]
        grid = NestedTensor(parts, batch_first=False)
        output = grid.flatten(1, 2)
        expected = [part[:, column] for part in parts for column in range(part.shape[1])]
        assert isinstance(output, NestedTensor) and not output.batch_first
        torch.testing.assert_close(output.unbind(1), expected)
        torch.testing.assert_close(torch.autograd.grad(output.square().sum(), parts), [2 * part for part in parts])

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_unflatten_batch(self, device, batch_first):
        parts = [torch.randn(n, n, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 2, 3, 3)]
        source = NT(parts, ragged_dims=(0, 1), batch_first=batch_first)
        dim = 0 if batch_first else 1
        output = source.unflatten(dim, (2, -1))
        member_dim = 0 if batch_first else 1
        expected = [torch.stack(parts[start : start + 2], dim=member_dim) for start in (0, 2)]
        torch.testing.assert_close(output.unbind(dim), expected)
        native = torch.ops.aten.unflatten.int(self=source, dim=dim, sizes=[2, -1])
        torch.testing.assert_close(native.unbind(dim), expected)
        assert output.ragged_dims == ((1, 2) if batch_first else (0, 2))
        gradients = torch.autograd.grad(output.square().sum(), parts)
        torch.testing.assert_close(gradients, [2 * part for part in parts])
        with torch.inference_mode():
            torch.testing.assert_close(source.unflatten(dim, (2, -1)).unbind(dim), expected)
        with pytest.raises(ValueError, match="within each"):
            source.unflatten(dim, (1, 4))
        with pytest.raises(RuntimeError):
            source.unflatten(dim, (3, 2))

    @pytest.mark.parametrize("sizes", [(0, 2), (2, 0)])
    def test_unflatten_empty(self, sizes):
        output = NT([]).unflatten(0, sizes)
        assert output.shape == sizes
        assert output.numel() == 0


class TestExpand:

    @pytest.mark.usefixtures("isolated_compiler")
    def test_reference_expand_gradients(self, device):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")

        def masked_expand(template, values, target, mask):
            source = template.packed_like(values).expand_as(target)
            return torch.where(mask.expand_as(target), source, 0).values()

        compiled = torch.compile(masked_expand, backend="aot_eager", fullgraph=True, dynamic=True)
        for sizes in (((3, 2), (5, 4)), ((2, 4), (4, 3))):
            parts = [torch.randn(rows, 1, 1, device=device, dtype=torch.float64) for rows, _ in sizes]
            template = NT(parts, ragged_dims=(0,))
            values = template.values().detach().requires_grad_()
            reference_parts = [part.detach().requires_grad_() for part in parts]
            target_parts = [torch.empty(rows, columns, 1, device=device) for rows, columns in sizes]
            target = NT(target_parts, ragged_dims=(0, 1))
            masks = [torch.rand(part.shape, device=device) > 0.4 for part in target_parts]
            mask = NT(masks, ragged_dims=(0, 1))
            dense_mask = torch.ones(len(target), 1, 1, 1, device=device, dtype=torch.bool)
            with fake_tensor_mod.FakeTensorMode(allow_non_fake_inputs=True):
                mask.expand_as(target)
                dense_mask.expand_as(target)
            reference = NT(
                [
                    torch.where(valid, part.expand_as(destination), 0)
                    for part, destination, valid in zip(reference_parts, target_parts, masks)
                ],
                ragged_dims=(0, 1),
            )
            for operation in (masked_expand, compiled):
                output = operation(template, values, target, mask)
                assert_close(output, reference.values())
                weights = torch.randn_like(output)
                gradient = torch.autograd.grad(output, values, weights)[0]
                expected = torch.autograd.grad(reference.values(), reference_parts, weights, retain_graph=True)
                assert_close(gradient, NT(expected, ragged_dims=(0,)).values())

    def test_expand_static_singleton_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 1, 3, device=device, dtype=float_dtype),
                torch.randn(6, 1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = nt.expand(-1, -1, 4, -1)
        reference = NT([t.expand(-1, 4, -1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_sample_gradients(self, device, backend, float_dtype):
        lengths = (3, 5) if backend is None else (2, 3)
        template = NT(
            [torch.empty(length, 3, device=device, dtype=float_dtype) for length in lengths], ragged_dims=(0,)
        )
        values = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)

        def expand(structure, packed):
            source = structure.packed_like(packed)
            return source.unsqueeze(-3).expand(-1, 4, source.size(-2), -1)

        run = expand if backend is None else torch.compile(expand, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values)
        expected = values.unsqueeze(1).expand(-1, 4, -1)
        assert_close(output.values(), expected)
        probe = torch.randn_like(expected)
        assert_close(
            torch.autograd.grad(output.values(), values, probe),
            torch.autograd.grad(expected, values, probe),
        )

    def test_expand_rejects_ragged_change(self):
        reference_positions = NT([torch.empty(1, 3), torch.empty(2, 3)], ragged_dims=(0,))
        sampled = reference_positions.unsqueeze(-3)
        with pytest.raises(RuntimeError, match="cannot change a ragged dimension"):
            sampled.expand(-1, 4, 7, -1)

    def test_rejects_non_singleton_static_change(self):
        nt = NT([torch.empty(2, 2, 3), torch.empty(3, 2, 3)], ragged_dims=(0,))
        with pytest.raises(RuntimeError):
            nt.expand(-1, -1, 4, -1)

    @pytest.mark.parametrize("batch", [1, 3])
    def test_expand_rejects_batch_change(self, batch):
        nt = NT([torch.randn(4, 3), torch.randn(6, 3)])
        with pytest.raises(RuntimeError):
            nt.expand(batch, -1, -1)


class TestFlipAndRoll:

    def test_flip_translates_dims_rejects_batch(self, device):
        nt = NT([torch.tensor([[1, 2], [3, 4]], device=device), torch.tensor([[5, 6]], device=device)])
        output = torch.flip(nt, dims=(-1,))
        reference = NT([torch.flip(t, dims=(-1,)) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        with pytest.raises(ValueError):
            torch.flip(nt, dims=(0,))
        with pytest.raises(ValueError):
            torch.flip(nt, dims=(-3,))

    def test_flip_ragged_last_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(3, 7, device=device, dtype=float_dtype),
            ]
        )
        output = torch.flip(nt, dims=(-1,))
        reference = NT([torch.flip(t, dims=(-1,)) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_flip_ragged_2d_dims(self, device, float_dtype):
        # ragged_rank == 2 (per-sample LxLxC grids): flipping a ragged dim must reverse that
        # per-element axis, not the packed channel axis. Regression for a silent no-op where the
        # element dim was used directly as the packed _values axis (only valid for ragged_rank==1).
        nt = NT(
            [
                torch.randn(3, 3, 2, device=device, dtype=float_dtype),
                torch.randn(5, 5, 2, device=device, dtype=float_dtype),
            ]
        )
        for nt_dim, elem_dim in ((1, 0), (2, 1), (3, 2)):
            output = torch.flip(nt, dims=(nt_dim,))
            reference = NT([torch.flip(t, dims=(elem_dim,)) for t in nt], **reference_options(nt))
            assert_close(output, reference)

    def test_roll_supports_dims_none(self, device):
        nt = NT([torch.tensor([1, 2, 3], device=device), torch.tensor([4, 5], device=device)])
        output = torch.roll(nt, shifts=1)
        reference = NT([torch.roll(t, shifts=1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_roll_translates_dims_rejects_batch(self, device):
        nt = NT([torch.tensor([[1, 2], [3, 4]], device=device), torch.tensor([[5, 6]], device=device)])
        output = torch.roll(nt, shifts=1, dims=-1)
        reference = NT([torch.roll(t, shifts=1, dims=-1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        with pytest.raises(ValueError):
            torch.roll(nt, shifts=1, dims=0)


class TestIndexingReadOps:

    def test_tensor_getitem_batch_second(self):
        parts = [torch.arange(n * 3).reshape(n, 3) for n in (2, 4)]
        source = NT(parts, batch_first=False)
        torch.testing.assert_close(torch.Tensor.__getitem__(source, (slice(None), 0)), parts[0])

    def test_index_select(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device, dtype=float_dtype),
                torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], device=device, dtype=float_dtype),
            ]
        )
        output = torch.index_select(nt, 0, torch.tensor([1, 0, 1], device=device))
        reference = NT([nt[1], nt[0], nt[1]], **reference_options(nt))
        assert_close(output, reference)

        output = torch.index_select(nt, 2, torch.tensor([2, 0], device=device))
        reference = NT(
            [torch.index_select(t, 1, torch.tensor([2, 0], device=device)) for t in nt], **reference_options(nt)
        )
        assert_close(output, reference)

        output = torch.index_select(nt, 1, torch.tensor([1, 0], device=device))
        reference = NT(
            [torch.index_select(t, 0, torch.tensor([1, 0], device=device)) for t in nt], **reference_options(nt)
        )
        assert_close(output, reference)

    def test_index_select_batch_first_false(self, device, float_dtype):
        first = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=float_dtype)
        second = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device, dtype=float_dtype)
        nt = NestedTensor([first, second], batch_first=False)
        output = torch.index_select(nt, 1, torch.tensor([1, 0, 1], device=device))
        torch.testing.assert_close(output.unbind(1), (second, first, second))

    def test_masked_select(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        mask = nt > 2
        output = torch.masked_select(nt, mask)
        reference = NT([torch.masked_select(t, m) for t, m in zip(nt, mask)], **reference_options(nt))
        assert_close(output, reference)

        output = torch.masked_select(nt, mask.tensor)
        assert_close(output, reference)

        output = torch.masked_select(nt, torch.tensor(True, device=device))
        reference = NT([t.reshape(-1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_multi_ragged_masked_select(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([[1.0, 0.0, 3.0], [0.0, 5.0, 6.0]], device=device, dtype=float_dtype),
                torch.tensor([[7.0, 0.0, 9.0, 10.0]], device=device, dtype=float_dtype),
            ]
        )
        mask = nt > 0
        output = torch.masked_select(nt, mask)
        reference = NT([torch.masked_select(t, m) for t, m in zip(nt, mask)], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.skipif(not hasattr(torch, "take_along_dim"), reason="requires torch.take_along_dim")
    def test_take_along_dim(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0, 2.0, 3.0]], device=device, dtype=float_dtype),
            ]
        )
        indices = torch.tensor(
            [
                [[0, 2, 1], [2, 1, 0]],
                [[1, 1, 1], [0, 0, 0]],
            ],
            device=device,
            dtype=torch.long,
        )
        output = torch.take_along_dim(nt, indices, dim=2)
        indices_nt = nt.nested_like(indices, strict=False)
        reference = NT([torch.take_along_dim(t, i, dim=1) for t, i in zip(nt, indices_nt)], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.skipif(not hasattr(torch, "take_along_dim"), reason="requires torch.take_along_dim")
    def test_ragged_take_along_dim(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device=device, dtype=float_dtype),
            ]
        )
        indices = NT(
            [
                torch.tensor([[1, 1, 0]], device=device, dtype=torch.long),
                torch.tensor([[2, 2, 2], [0, 1, 0]], device=device, dtype=torch.long),
            ]
        )
        output = torch.take_along_dim(nt, indices, dim=1)
        reference = NT([torch.take_along_dim(t, idx, dim=0) for t, idx in zip(nt, indices)], **reference_options(nt))
        assert_close(output, reference)

    def test_multi_ragged_rows(self, device, float_dtype):
        elements = [
            torch.randn(4, 3, 2, device=device, dtype=float_dtype),
            torch.randn(3, 2, 2, device=device, dtype=float_dtype),
        ]
        rows = [torch.tensor([3, 1], device=device), torch.tensor([2], device=device)]
        indices = [
            row[:, None, None].expand(-1, element.shape[1], element.shape[2]) for row, element in zip(rows, elements)
        ]
        nested = NT(elements, ragged_dims=(0, 1))
        nested_indices = NT(indices, ragged_dims=(0, 1))

        output = torch.gather(nested, 1, nested_indices)
        references = [torch.gather(element, 0, index) for element, index in zip(elements, indices)]

        assert output.ragged_dims == (0, 1)
        assert [element.shape for element in output] == [reference.shape for reference in references]
        for actual, expected in zip(output, references):
            assert_close(actual, expected)


class TestIndexingWriteOps:

    def test_tensor_setitem_batch_second(self):
        parts = [torch.arange(n * 3).reshape(n, 3) for n in (2, 4)]
        source = NT(parts, batch_first=False)
        torch.Tensor.__setitem__(source, 0, -1)
        for part in parts:
            part[0] = -1
        torch.testing.assert_close(source.unbind(1), parts)

    def test_index_add(self, device, float_dtype):
        base = NestedTensor(
            [torch.zeros(5, device=device, dtype=float_dtype), torch.zeros(4, device=device, dtype=float_dtype)]
        )
        index = torch.tensor([0, 2], device=device)
        src = NestedTensor(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 4.0], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_add(base, 1, index, src)
        reference = NT([torch.index_add(t, 0, index, s) for t, s in zip(base, src)], **reference_options(base))
        assert_close(output, reference)

    def test_index_add_static_dim(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(2, 4, device=device, dtype=float_dtype),
                torch.zeros(3, 4, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 2], device=device)
        src = NestedTensor(
            [
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=float_dtype),
                torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_add(base, 2, index, src)
        reference = NT([torch.index_add(t, 1, index, s) for t, s in zip(base, src)], **reference_options(base))
        assert_close(output, reference)

    def test_index_copy(self, device, float_dtype):
        base = NestedTensor(
            [torch.zeros(5, device=device, dtype=float_dtype), torch.zeros(4, device=device, dtype=float_dtype)]
        )
        index = torch.tensor([0, 2], device=device)
        src = NestedTensor(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 4.0], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_copy(base, 1, index, src)
        reference = NT([torch.index_copy(t, 0, index, s) for t, s in zip(base, src)], **reference_options(base))
        assert_close(output, reference)

    def test_index_copy_static_dim(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(2, 4, device=device, dtype=float_dtype),
                torch.zeros(3, 4, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 2], device=device)
        src = NestedTensor(
            [
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=float_dtype),
                torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_copy(base, 2, index, src)
        reference = NT([torch.index_copy(t, 1, index, s) for t, s in zip(base, src)], **reference_options(base))
        assert_close(output, reference)

    def test_index_put(self, device, float_dtype):
        base = NestedTensor(
            [torch.zeros(5, device=device, dtype=float_dtype), torch.zeros(4, device=device, dtype=float_dtype)]
        )
        index = torch.tensor([0, 2], device=device)
        values = NestedTensor(
            [
                torch.tensor([10.0, 20.0], device=device, dtype=float_dtype),
                torch.tensor([30.0, 40.0], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_put(base, (index,), values, accumulate=False)
        reference = NT([torch.index_put(t, (index,), v) for t, v in zip(base, values)], **reference_options(base))
        assert_close(output, reference)

    def test_index_put_multi_index(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(4, 3, device=device, dtype=float_dtype),
                torch.zeros(5, 3, device=device, dtype=float_dtype),
            ]
        )
        rows = torch.tensor([[0, -1], [1, 2]], device=device)
        cols = torch.tensor([[1, 0], [2, 1]], device=device)
        values = NestedTensor(
            [
                torch.tensor([[13.0, 17.0], [19.0, 23.0]], device=device, dtype=float_dtype),
                torch.tensor([[29.0, 31.0], [37.0, 41.0]], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_put(base, (rows, cols), values, accumulate=False)
        reference = NT([torch.index_put(t, (rows, cols), v) for t, v in zip(base, values)], **reference_options(base))
        assert_close(output, reference)

    def test_index_put_matches_dense(self, device):
        seed = 0
        dtype = torch.float32
        shapes = ragged_shapes(seed, batch_size=3, min_len=3, max_len=6, trailing_shape=(4,))
        base = nested_rand(shapes, device, dtype)
        min_rows = min(shape[0] for shape in shapes)
        generator = torch.Generator()
        generator.manual_seed(seed)

        rows = torch.randint(0, min_rows, (2,), generator=generator)
        rows[-1] = rows[-1] - min_rows
        rows = rows.to(device=device, dtype=torch.long)

        shared_values = torch.randn(2, 4, device=device, dtype=dtype)
        row_output = torch.index_put(base, (rows,), shared_values, accumulate=False)
        row_reference = NT([torch.index_put(t, (rows,), shared_values) for t in base], **reference_options(base))
        assert_close(row_output, row_reference)

        dup_rows = rows.clone()
        dup_rows[0] = dup_rows[-1]
        dup_values = torch.randn(2, 4, device=device, dtype=dtype)
        dup_output = torch.index_put(base, (dup_rows,), dup_values, accumulate=True)
        dup_reference = NT(
            [torch.index_put(t, (dup_rows,), dup_values, accumulate=True) for t in base], **reference_options(base)
        )
        assert_close(dup_output, dup_reference)

        point_rows = torch.randint(0, min_rows, (2, 2), generator=generator)
        point_rows[0, 0] = point_rows[0, 0] - min_rows
        point_rows = point_rows.to(device=device, dtype=torch.long)
        point_cols = torch.randint(0, 4, (2, 2), generator=generator).to(device=device, dtype=torch.long)
        point_values = NestedTensor(
            [torch.randn(2, 2, device=device, dtype=dtype) for _ in range(len(base))],
            **reference_options(base),
        )
        point_output = torch.index_put(base, (point_rows, point_cols), point_values, accumulate=False)
        point_reference = NT(
            [torch.index_put(t, (point_rows, point_cols), v) for t, v in zip(base, point_values)],
            **reference_options(base),
        )
        assert_close(point_output, point_reference)

    def test_index_put_row_write(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(4, 3, device=device, dtype=float_dtype),
                torch.zeros(5, 3, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 2], device=device)
        values = NestedTensor(
            [
                torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device, dtype=float_dtype),
                torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], device=device, dtype=float_dtype),
            ],
            **reference_options(base),
        )
        output = torch.index_put(base, (index,), values, accumulate=False)
        reference = NT([torch.index_put(t, (index,), v) for t, v in zip(base, values)], **reference_options(base))
        assert_close(output, reference)

    def test_duplicate_index_accumulation(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(4, 3, device=device, dtype=float_dtype),
                torch.zeros(5, 3, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 0, 2], device=device)
        values = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [10.0, 20.0, 30.0],
                [4.0, 5.0, 6.0],
            ],
            device=device,
            dtype=float_dtype,
        )
        output = torch.index_put(base, (index,), values, accumulate=True)
        reference = NT([torch.index_put(t, (index,), values, accumulate=True) for t in base], **reference_options(base))
        assert_close(output, reference)

    def test_index_put_row_write_dense(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(4, 3, device=device, dtype=float_dtype),
                torch.zeros(5, 3, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 2], device=device)
        values = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device, dtype=float_dtype)
        output = torch.index_put(base, (index,), values, accumulate=False)
        reference = NT([torch.index_put(t, (index,), values) for t in base], **reference_options(base))
        assert_close(output, reference)

    def test_index_put_row_scalar_tensor(self, device, float_dtype):
        base = NestedTensor(
            [
                torch.zeros(4, 3, device=device, dtype=float_dtype),
                torch.zeros(5, 3, device=device, dtype=float_dtype),
            ]
        )
        index = torch.tensor([0, 2], device=device)
        value = torch.tensor(-3.0, device=device, dtype=float_dtype)
        output = torch.index_put(base, (index,), value, accumulate=False)
        reference = NT([torch.index_put(t, (index,), value) for t in base], **reference_options(base))
        assert_close(output, reference)

    def test_masked_fill(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, -2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([-4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        mask = nt > 0
        output = torch.masked_fill(nt, mask, 0.0)
        reference = NT([torch.masked_fill(t, m, 0.0) for t, m in zip(nt, mask)], **reference_options(nt))
        assert_close(output, reference)

        output = torch.masked_fill(nt, mask.tensor, 0.0)
        assert_close(output, reference)

        tensor_value = torch.tensor(0.0, device=device, dtype=float_dtype)
        output = torch.masked_fill(nt, mask, tensor_value)
        assert_close(output, reference)

    @pytest.mark.parametrize("entrypoint", ["namespace", "method", "aten", "packet"])
    @pytest.mark.parametrize("tensor_value", [False, True])
    def test_masked_fill_dense_gradient(self, device, entrypoint, tensor_value):
        source = torch.ones(2, 7, 3, device=device, dtype=torch.double, requires_grad=True)
        reference = source.detach().clone().requires_grad_()
        mask = NT.from_packed(
            torch.zeros(6, 3, device=device, dtype=torch.bool),
            torch.tensor([0, 2, 6]),
            torch.tensor([[2, 3], [4, 3]]),
            ragged_dims=(0,),
            outer_size=(2, 7, 3),
            padding_value=False,
        )
        value = torch.tensor(-0.5, device=device, dtype=torch.double) if tensor_value else -0.5
        if entrypoint == "namespace":
            output = torch.masked_fill(source, mask, value)
        elif entrypoint == "method":
            output = source.masked_fill(mask, value)
        elif entrypoint == "aten":
            operation = torch.ops.aten.masked_fill.Tensor if tensor_value else torch.ops.aten.masked_fill.Scalar
            output = operation(source, mask, value)
        else:
            output = torch.ops.aten.masked_fill(source, mask, value)
        expected = torch.cat((reference[0, :2], reference[1, :4]))
        assert_close(output.values(), expected)
        gradient = torch.autograd.grad(output.values().sum(), source)[0]
        expected_gradient = torch.autograd.grad(expected.sum(), reference)[0]
        assert type(gradient) is torch.Tensor
        assert_close(gradient, expected_gradient)
        assert_close(gradient.mean(), expected_gradient.mean())

    def test_masked_fill_broadcast_mask(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(5, 4, device=device, dtype=float_dtype),
            ]
        )
        nested_mask = NT([t[:, :1] > 0 for t in nt], **reference_options(nt))
        output = torch.masked_fill(nt, nested_mask, -7.0)
        reference = NT([torch.masked_fill(t, t[:, :1] > 0, -7.0) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        padded = nt.tensor
        lengths = [t.shape[0] for t in nt]
        for shape in ((2, 1, 4), (1, 5, 4), (5, 4), (2, 5, 1)):
            mask = torch.rand(*shape, device=device) > 0.5
            output = torch.masked_fill(nt, mask, -9.0)
            reference = padded.masked_fill(mask, -9.0)
            for index, length in enumerate(lengths):
                assert_close(output[index], reference[index, :length])

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_singleton_mask_compiled(self, device, float_dtype):
        shapes = ((2, 3, 4), (3, 2, 4))
        template = NT([torch.empty(shape, device=device, dtype=float_dtype) for shape in shapes], ragged_dims=(0, 1))
        values = torch.randn_like(template.values(), requires_grad=True)
        nested = template.packed_like(values)
        masks = [torch.rand(*shape[:-1], 1, device=device) > 0.5 for shape in shapes]
        mask = NT(masks, ragged_dims=(0, 1))

        eager = torch.masked_fill(nested, mask, -7.0)
        compiled = torch.compile(
            lambda input_, condition: torch.masked_fill(input_, condition, -7.0).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        output = compiled(nested, mask)
        packed_lengths = tuple(shape[0] * shape[1] for shape in shapes)
        elements = [part.reshape(shape) for part, shape in zip(values.split(packed_lengths), shapes)]
        reference = torch.cat(
            [
                torch.masked_fill(element, condition, -7.0).reshape(-1, shape[-1])
                for element, condition, shape in zip(elements, masks, shapes)
            ]
        )
        cotangent = torch.randn_like(reference)
        actual_gradient = torch.autograd.grad(output, values, cotangent, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(reference, values, cotangent)[0]

        assert eager.ragged_dims == (0, 1)
        assert eager.element_sizes().tolist() == [list(shape) for shape in shapes]
        assert_close(eager.values(), reference)
        assert_close(output, reference)
        assert_close(actual_gradient, expected_gradient)

    def test_dense_source_ragged_mask(self, device, float_dtype):
        bias = torch.randn(2, 4, 3, 3, device=device, dtype=float_dtype)
        mask = NT(
            [
                torch.rand(2, 2, device=device) > 0.5,
                torch.rand(3, 3, device=device) > 0.5,
            ]
        )
        output = torch.masked_fill(bias, mask, float("-inf"))
        reference = NT(
            [
                bias[index, :, : element.shape[0], : element.shape[1]].masked_fill(element, float("-inf"))
                for index, element in enumerate(mask)
            ],
            **reference_options(mask),
        )
        assert_close(output, reference)

        with pytest.raises(ValueError, match="batch length mismatch"):
            torch.masked_fill(torch.randn(5, 4, 3, 3, device=device, dtype=float_dtype), mask, -1.0)


class TestInnerProducts:

    @pytest.mark.parametrize("operation", [torch.dot, torch.vdot])
    def test_view_of_scalar_results_gradients(self, device, operation):
        left = [torch.randn(length, device=device, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        right = [torch.randn_like(part, requires_grad=True) for part in left]
        actual = operation(NT(left), NT(right)).unsqueeze(-1).unbind()
        expected = [operation(lhs, rhs).unsqueeze(-1) for lhs, rhs in zip(left, right)]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), (*left, *right)),
            torch.autograd.grad(sum(part.square().sum() for part in expected), (*left, *right)),
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_pairwise_outer_and_addr(self, batch_first):
        left_parts = [torch.arange(2.0), torch.arange(3.0)]
        right_parts = [torch.arange(4.0), torch.arange(2.0)]
        left = NT(left_parts, batch_first=batch_first)
        right = NT(right_parts, batch_first=batch_first)
        outer = torch.outer(left, right)
        biased = torch.addr(torch.tensor(2.0), left, right, beta=3, alpha=2)
        dim = 0 if batch_first else 1
        for actual, added, first, second in zip(
            outer.unbind(dim), biased.unbind(dim), left_parts, right_parts, strict=True
        ):
            assert_close(actual, torch.outer(first, second))
            assert_close(added, torch.addr(torch.tensor(2.0), first, second, beta=3, alpha=2))

    def test_dot_both_nested_ragged(self, device, float_dtype):
        lhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(3, device=device, dtype=float_dtype),
            ]
        )
        rhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(3, device=device, dtype=float_dtype),
            ]
        )
        result = torch.dot(lhs, rhs)
        reference = NT([torch.dot(a, b) for a, b in zip(lhs, rhs)], **reference_options(lhs))
        assert_close(result, reference)

    def test_inner_both_nested(self, device, float_dtype):
        a1 = torch.randn(3, 4, device=device, dtype=float_dtype)
        a2 = torch.randn(5, 4, device=device, dtype=float_dtype)
        b1 = torch.randn(3, 4, device=device, dtype=float_dtype)
        b2 = torch.randn(5, 4, device=device, dtype=float_dtype)
        nt1 = NT([a1, a2])
        nt2 = NT([b1, b2])
        result = torch.inner(nt1, nt2)
        reference = NT([torch.inner(a1, b1), torch.inner(a2, b2)], **reference_options(nt1))
        assert_close(result, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend,dense_left", [(None, False), (None, True), ("inductor", False)])
    def test_vector_inner(self, device, float_dtype, backend, dense_left):
        parts = [torch.randn(n, 4, device=device, dtype=float_dtype) for n in (3, 5)]
        vector = torch.randn(4, device=device, dtype=float_dtype)
        source = NT(parts)
        run = torch.inner if backend is None else torch.compile(torch.inner, backend=backend, fullgraph=True)
        output = run(vector, source) if dense_left else run(source, vector)
        expected = [torch.inner(vector, part) if dense_left else torch.inner(part, vector) for part in parts]
        assert_close(output, NT(expected))

    @pytest.mark.skipif(not hasattr(torch, "vdot"), reason="torch.vdot not available")
    def test_vdot_both_nested(self, device, float_dtype):
        lhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(4, device=device, dtype=float_dtype),
            ]
        )
        rhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(4, device=device, dtype=float_dtype),
            ]
        )
        result = torch.vdot(lhs, rhs)
        reference = NT([torch.vdot(a, b) for a, b in zip(lhs, rhs)], **reference_options(lhs))
        assert_close(result, reference)

    @pytest.mark.skipif(not hasattr(torch, "vdot"), reason="torch.vdot not available")
    def test_vdot_both_nested_ragged(self, device, float_dtype):
        lhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(3, device=device, dtype=float_dtype),
            ]
        )
        rhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(3, device=device, dtype=float_dtype),
            ]
        )
        result = torch.vdot(lhs, rhs)
        reference = NT([torch.vdot(a, b) for a, b in zip(lhs, rhs)], **reference_options(lhs))
        assert_close(result, reference)


class TestLikeCreators:

    def test_empty_like_preserves_shape(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = torch.empty_like(nt, dtype=torch.float64)
        assert output.dtype == torch.float64
        assert [t.shape for t in output] == [t.shape for t in nt]

    def test_full_like_dtype(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = torch.full_like(nt, 3.0, dtype=torch.float32)
        reference = NT([torch.full_like(t, 3.0, dtype=torch.float32) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_ones_like_dtype(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = torch.ones_like(nt, dtype=torch.float64)
        reference = NT([torch.ones_like(t, dtype=torch.float64) for t in nt], **reference_options(nt))
        assert_close(output, reference)
        assert output.dtype == torch.float64

    def test_randint_like(self, device):
        nt = NT([torch.zeros(3, device=device), torch.zeros(1, device=device)])
        torch.manual_seed(1016)
        output = torch.randint_like(nt, 10)
        torch.manual_seed(1016)
        reference = NT([torch.randint_like(t, 10) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_zeros_like(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )

        output = torch.zeros_like(nt)
        reference = NT([torch.zeros_like(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)


class TestLinalgOps:
    """Tests for torch.linalg ops registered in torch_functions.py."""

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    @pytest.mark.parametrize("operation", [torch.cross, torch.linalg.cross])
    def test_cross_gradients(self, device, backend, operation, float_dtype):
        template = NT([torch.empty(length, 3, device=device) for length in (2, 5)], ragged_dims=(0,))
        lhs = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)
        rhs = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)

        def cross(structure, left, right):
            return operation(structure.packed_like(left), structure.packed_like(right), dim=-1).values()

        run = cross if backend is None else torch.compile(cross, backend=backend, fullgraph=True)
        output = run(template, lhs, rhs)
        expected = operation(lhs, rhs, dim=-1)
        probe = torch.randn_like(expected)
        assert_close(output, expected)
        assert_close(
            torch.autograd.grad(output, (lhs, rhs), probe),
            torch.autograd.grad(expected, (lhs, rhs), probe),
        )

    def test_linalg_cholesky(self, device, float_dtype):
        # Create positive-definite matrices
        a_raw = torch.randn(3, 3, device=device, dtype=float_dtype)
        a = a_raw @ a_raw.T + 3 * torch.eye(3, device=device, dtype=float_dtype)
        b_raw = torch.randn(4, 4, device=device, dtype=float_dtype)
        b = b_raw @ b_raw.T + 3 * torch.eye(4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(
            lambda: torch.linalg.cholesky(nt),
            lambda: NT([torch.linalg.cholesky(a), torch.linalg.cholesky(b)], **reference_options(nt)),
        )
        if pair is None:
            return
        result, reference = pair
        assert_close(result, reference)

    def test_linalg_det(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(
            lambda: torch.linalg.det(nt), lambda: (torch.linalg.det(a), torch.linalg.det(b))
        )
        if pair is None:
            return
        result, reference = pair
        ref_a, ref_b = reference
        assert_close(result[0].squeeze(), ref_a)
        assert_close(result[1].squeeze(), ref_b)

    def test_linalg_eigh(self, device, float_dtype):
        # Create symmetric matrices
        a_raw = torch.randn(3, 3, device=device, dtype=float_dtype)
        a = a_raw + a_raw.T
        b_raw = torch.randn(4, 4, device=device, dtype=float_dtype)
        b = b_raw + b_raw.T
        nt = NT([a, b])
        try:
            w_a, _ = torch.linalg.eigh(a)
            w_b, _ = torch.linalg.eigh(b)
        except RuntimeError as error:
            with pytest.raises(type(error)):
                torch.linalg.eigh(nt)
            return
        eigenvalues, eigenvectors = torch.linalg.eigh(nt)
        assert_close(eigenvalues[0], w_a)
        assert_close(eigenvalues[1], w_b)

    def test_linalg_inv(self, device, float_dtype):
        a = torch.eye(3, device=device, dtype=float_dtype) + 0.1 * torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.eye(4, device=device, dtype=float_dtype) + 0.1 * torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(
            lambda: torch.linalg.inv(nt),
            lambda: NT([torch.linalg.inv(a), torch.linalg.inv(b)], **reference_options(nt)),
        )
        if pair is None:
            return
        result, reference = pair
        assert_close(result, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_linalg_norm_matrix_dims_compiled(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
                torch.randn(5, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(
            lambda x: torch.linalg.norm(x, ord="fro", dim=(2, 3)),
            backend="inductor",
            fullgraph=True,
        )
        result = compiled(nt)
        reference = NT([torch.linalg.norm(t, ord="fro", dim=(1, 2)) for t in nt], **reference_options(nt))
        assert_close(result, reference)

    def test_norm_negative_ord_ragged_dim(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])

        result = torch.linalg.norm(nt, ord=-1, dim=1)
        assert_close(result[0], torch.linalg.norm(a, ord=-1, dim=0))
        assert_close(result[1], torch.linalg.norm(b, ord=-1, dim=0))

    def test_linalg_norm_no_dim(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.linalg.norm(nt)
        assert_close(result[0].squeeze(), torch.linalg.norm(a))
        assert_close(result[1].squeeze(), torch.linalg.norm(b))

    def test_linalg_norm_with_dim(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(5, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.linalg.norm(nt, dim=1)
        assert_close(result[0], torch.linalg.norm(a, dim=0))
        assert_close(result[1], torch.linalg.norm(b, dim=0))

        global_result = torch.linalg.vector_norm(nt, ord=0)
        assert_close(global_result[0].squeeze(), torch.linalg.vector_norm(a, ord=0))
        assert_close(global_result[1].squeeze(), torch.linalg.vector_norm(b, ord=0))

    def test_linalg_qr(self, device, float_dtype):
        a = torch.randn(4, 3, device=device, dtype=float_dtype)
        b = torch.randn(5, 3, device=device, dtype=float_dtype)
        nt = NT([a, b])
        try:
            torch.linalg.qr(a)
            torch.linalg.qr(b)
        except RuntimeError as error:
            with pytest.raises(type(error)):
                torch.linalg.qr(nt)
            return
        Q, R = torch.linalg.qr(nt)
        # Verify Q @ R ≈ original
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-8, 1e-5),
            fp16=(5e-4, 5e-3),
            bf16=(5e-3, 3e-2),
        )
        assert_close(Q[0] @ R[0], a, atol=atol, rtol=rtol)
        assert_close(Q[1] @ R[1], b, atol=atol, rtol=rtol)

    def test_linalg_solve(self, device, float_dtype):
        a = torch.eye(3, device=device, dtype=float_dtype) + 0.1 * torch.randn(3, 3, device=device, dtype=float_dtype)
        b_vec = torch.randn(3, 1, device=device, dtype=float_dtype)
        a2 = torch.eye(4, device=device, dtype=float_dtype) + 0.1 * torch.randn(4, 4, device=device, dtype=float_dtype)
        b2_vec = torch.randn(4, 1, device=device, dtype=float_dtype)
        nt_a = NT([a, a2])
        nt_b = NT([b_vec, b2_vec])
        pair = _run_or_expect_unsupported(
            lambda: torch.linalg.solve(nt_a, nt_b),
            lambda: NT([torch.linalg.solve(a, b_vec), torch.linalg.solve(a2, b2_vec)], **reference_options(nt_a)),
        )
        if pair is None:
            return
        result, reference = pair
        assert_close(result, reference)

    def test_solve_mismatched_batch_lengths_raises(self, device, float_dtype):
        a = torch.eye(3, device=device, dtype=float_dtype)
        b = torch.randn(3, 1, device=device, dtype=float_dtype)
        nt_a = NT([a, a])
        nt_b = NT([b])
        with pytest.raises(ValueError, match="linalg.solve: NestedTensor batch length mismatch"):
            torch.linalg.solve(nt_a, nt_b)

    def test_linalg_svd(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 3, device=device, dtype=float_dtype)
        nt = NT([a, b])
        try:
            _, S_a, _ = torch.linalg.svd(a)
            _, S_b, _ = torch.linalg.svd(b)
        except RuntimeError as error:
            with pytest.raises(type(error)):
                torch.linalg.svd(nt)
            return
        U, S, Vh = torch.linalg.svd(nt)
        # SVD is unique up to sign, so compare singular values
        assert_close(S[0], S_a)
        assert_close(S[1], S_b)

    def test_matmul_and_linalg(self):
        a0 = torch.randn(2, 3, 3)
        a1 = torch.randn(3, 3, 3)
        b0 = torch.randn(2, 3, 4)
        b1 = torch.randn(3, 3, 4)
        nt_a = NT([a0, a1])
        nt_b = NT([b0, b1])

        matmul_out = torch.matmul(nt_a, nt_b)
        matmul_ref = NT([torch.matmul(x, y) for x, y in zip(nt_a, nt_b)], **reference_options(nt_a))
        assert_close(matmul_out, matmul_ref)

        sym_a0 = a0 + a0.transpose(-1, -2)
        sym_a1 = a1 + a1.transpose(-1, -2)
        nt_sym = NT([sym_a0, sym_a1])
        rhs0 = torch.randn(2, 3, 2)
        rhs1 = torch.randn(3, 3, 2)
        nt_rhs = NT([rhs0, rhs1])
        solve_out = torch.linalg.solve(nt_sym, nt_rhs)
        solve_ref = NT([torch.linalg.solve(x, y) for x, y in zip(nt_sym, nt_rhs)], **reference_options(nt_sym))
        assert_close(solve_out, solve_ref, rtol=1e-5, atol=1e-5)

        svd_u, svd_s, svd_vh = torch.linalg.svd(nt_a, full_matrices=True)
        for u_elem, s_elem, vh_elem, a_elem in zip(svd_u, svd_s, svd_vh, nt_a):
            ref_s = torch.linalg.svd(a_elem, full_matrices=True).S
            assert_close(s_elem, ref_s, rtol=1e-5, atol=1e-5)
            recon = u_elem @ torch.diag_embed(s_elem) @ vh_elem
            assert_close(recon, a_elem, rtol=1e-5, atol=1e-5)


class TestLogicOps:

    def test_bitwise_ops(self, device):
        nt = NestedTensor(
            [
                torch.tensor([1, 2, 3], device=device, dtype=torch.int64),
                torch.tensor([4, 5], device=device, dtype=torch.int64),
            ]
        )
        output = torch.bitwise_and(nt, 1)
        reference = NT([torch.bitwise_and(t, 1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.bitwise_or(nt, 1)
        reference = NT([torch.bitwise_or(t, 1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.bitwise_xor(nt, 1)
        reference = NT([torch.bitwise_xor(t, 1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_logical_ops_accept_python_scalars(self, device):
        nt = NestedTensor([torch.tensor([True, False], device=device), torch.tensor([True], device=device)])
        true_tensor = torch.tensor(True, device=device)
        false_tensor = torch.tensor(False, device=device)
        output = torch.logical_and(nt, true_tensor)
        assert_close(output, nt)

        output = torch.logical_or(nt, false_tensor)
        assert_close(output, nt)

        output = torch.logical_xor(nt, true_tensor)
        reference = NT([torch.logical_xor(t, true_tensor) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.logical_or(nt.tensor, nt)
        assert_close(output, nt)


class TestMatrixMultiplication:

    @pytest.mark.parametrize("operation", [torch.matmul, torch.bmm])
    @pytest.mark.parametrize("autocast", [False, True])
    @pytest.mark.parametrize("contract", [False, True])
    def test_jagged_accumulation(self, device, operation, autocast, contract):
        dtype = torch.float32 if autocast else torch.float16
        left = [
            torch.full((n, n if contract else 2), 300, device=device, dtype=dtype, requires_grad=True) for n in (2, 4)
        ]
        signs = torch.tensor([[300, -300], [-300, 300]], device=device, dtype=dtype)
        right = [signs.repeat(n // 2, 1) if contract else signs.repeat(1, n // 2) for n in (2, 4)]
        with torch.autocast(device_type=device.type, enabled=autocast):
            actual = operation(NT(left), NT(right)).unbind()
            expected = [a @ b for a, b in zip(left, right)]
        torch.testing.assert_close(actual, expected)
        probes = [torch.full_like(part, 300) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, left, probes), torch.autograd.grad(expected, left, probes)
        )

    def test_rectangular_gram(self, device):
        parts = [torch.randn(m, n, device=device, requires_grad=True) for m, n in ((5, 3), (4, 2))]
        matrices = NT(parts)
        actual = (matrices @ matrices.transpose(-1, -2)).unbind()
        expected = [part @ part.T for part in parts]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, parts, probes), torch.autograd.grad(expected, parts, probes)
        )

    @pytest.mark.parametrize("operation", [torch.bmm, torch.matmul])
    @pytest.mark.parametrize("square", [True, False])
    def test_transposed_scores(self, device, square, operation):
        lengths = (2, 4, 2)
        left = [torch.randn(n, n, dtype=torch.float64, device=device, requires_grad=True) for n in lengths]
        right = [
            torch.randn(n, n if square else 3, dtype=torch.float64, device=device, requires_grad=True) for n in lengths
        ]
        actual = operation(NT(left).transpose(1, 2), NT(right)).unbind()
        expected = [a.T @ b for a, b in zip(left, right)]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        inputs = (*left, *right)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
        )

    @staticmethod
    def _complementary_matmul_inputs(lengths, device):
        left = [torch.randn(length, 3, 2, device=device, requires_grad=True) for length in lengths]
        right = [torch.randn(length, 2, 1, device=device, requires_grad=True) for length in lengths]
        return left, right

    @staticmethod
    def _complementary_matmul_reference(left, right):
        outputs = [torch.matmul(lhs.unsqueeze(1), rhs.unsqueeze(0)) for lhs, rhs in zip(left, right)]
        return torch.cat([output.flatten(0, 1) for output in outputs])

    def test_complementary_ragged_matmul_parity_gradients(self, device):
        lengths = (2, 4)
        left_parts, right_parts = self._complementary_matmul_inputs(lengths, device)
        reference_left = [part.detach().clone().requires_grad_() for part in left_parts]
        reference_right = [part.detach().clone().requires_grad_() for part in right_parts]
        left = NT(left_parts, ragged_dims=(0,)).unsqueeze(2)
        right = NT(right_parts, ragged_dims=(0,)).unsqueeze(2).transpose(1, 2)

        output = torch.matmul(left, right)

        reference = self._complementary_matmul_reference(reference_left, reference_right)
        cotangent = torch.randn_like(reference)
        actual_gradients = torch.autograd.grad(output.values(), (*left_parts, *right_parts), cotangent)
        expected_gradients = torch.autograd.grad(reference, (*reference_left, *reference_right), cotangent)

        assert output.ragged_dims == (0, 1)
        assert output.element_sizes().tolist() == [[length, length, 3, 1] for length in lengths]
        assert_close(output.values(), reference)
        for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
            assert_close(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_complementary_ragged_matmul_dynamic_fullgraph(self, device):
        def pairwise_matmul(left, right):
            return torch.matmul(left.unsqueeze(2), right.unsqueeze(2).transpose(1, 2))

        compiled = torch.compile(pairwise_matmul, backend="aot_eager", fullgraph=True, dynamic=True)

        for lengths in ((2, 3), (1, 4, 2)):
            left_parts, right_parts = self._complementary_matmul_inputs(lengths, device)
            left_parts = [part.detach() for part in left_parts]
            right_parts = [part.detach() for part in right_parts]

            output = compiled(NT(left_parts, ragged_dims=(0,)), NT(right_parts, ragged_dims=(0,)))
            reference = self._complementary_matmul_reference(left_parts, right_parts)

            assert output.ragged_dims == (0, 1)
            assert output.element_sizes().tolist() == [[length, length, 3, 1] for length in lengths]
            assert_close(output.values(), reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_complementary_wrapper_gradients(self, device):
        def pairwise_matmul(left, right):
            return torch.matmul(left.unsqueeze(2), right.unsqueeze(2).transpose(1, 2))

        compiled = torch.compile(pairwise_matmul, backend="aot_eager", fullgraph=True, dynamic=True)

        for lengths in ((2, 3), (1, 4, 2)):
            left_parts, right_parts = self._complementary_matmul_inputs(lengths, device)
            reference_left = [part.detach().clone().requires_grad_() for part in left_parts]
            reference_right = [part.detach().clone().requires_grad_() for part in right_parts]
            left = NT(left_parts, ragged_dims=(0,))
            right = NT(right_parts, ragged_dims=(0,))

            output = compiled(left, right)
            reference = self._complementary_matmul_reference(reference_left, reference_right)
            cotangent = torch.randn_like(reference)
            actual_gradients = torch.autograd.grad(output.values(), (*left_parts, *right_parts), cotangent)
            expected_gradients = torch.autograd.grad(reference, (*reference_left, *reference_right), cotangent)

            assert output.ragged_dims == (0, 1)
            assert output.element_sizes().tolist() == [[length, length, 3, 1] for length in lengths]
            assert_close(output.values(), reference)
            for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
                assert_close(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_addmm_compile_fullgraph_tensor_lhs(self, device, float_dtype):
        bias = torch.randn(5, 1, device=device, dtype=float_dtype)
        left = torch.randn(5, 4, device=device, dtype=float_dtype)
        right = NT(
            [
                torch.randn(4, 3, device=device, dtype=float_dtype),
                torch.randn(4, 2, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(lambda x, y, z: torch.addmm(x, y, z), backend="inductor", fullgraph=True)
        output = compiled(bias, left, right)
        reference = NT([torch.addmm(bias, left, b) for b in right], **reference_options(right))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compiled_dense_addr(self, device, float_dtype):
        bias = torch.randn(4, 1, device=device, dtype=float_dtype)
        left = torch.randn(4, device=device, dtype=float_dtype)
        right = NT(
            [
                torch.randn(3, device=device, dtype=float_dtype),
                torch.randn(2, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(lambda x, y, z: torch.addr(x, y, z), backend="inductor", fullgraph=True)
        output = compiled(bias, left, right)
        reference = NT([torch.addr(bias, left, b) for b in right], **reference_options(right))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_addr_compile_fullgraph_nested_vector(self, device, float_dtype):
        bias = torch.randn(1, 4, device=device, dtype=float_dtype)
        left = NT(
            [
                torch.randn(3, device=device, dtype=float_dtype),
                torch.randn(2, device=device, dtype=float_dtype),
            ]
        )
        right = torch.randn(4, device=device, dtype=float_dtype)
        compiled = torch.compile(lambda x, y, z: torch.addr(x, y, z), backend="inductor", fullgraph=True)
        output = compiled(bias, left, right)
        reference = NT([torch.addr(bias, a, right) for a in left], **reference_options(left))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_baddbmm_compile(self, device, float_dtype):
        bias = torch.randn(2, 3, 1, device=device, dtype=float_dtype)
        left = torch.randn(2, 3, 4, device=device, dtype=float_dtype)
        right_parts = [torch.randn(4, n, device=device, dtype=float_dtype) for n in (5, 3)]
        right = NT(right_parts, ragged_dims=(1,))
        compiled = torch.compile(lambda x, y, z: torch.baddbmm(x, y, z), backend="inductor", fullgraph=True)
        output = compiled(bias, left, right)
        expected = [
            torch.baddbmm(bias[index], left[index].unsqueeze(0), part.unsqueeze(0)).squeeze(0)
            for index, part in enumerate(right_parts)
        ]
        for actual, reference in zip(output.unbind(), expected):
            assert_close(actual, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize("operation", [torch.bmm, torch.matmul])
    def test_bmm_compile(self, device, float_dtype, operation):
        left = torch.randn(2, 3, 4, device=device, dtype=float_dtype)
        right_parts = [torch.randn(4, n, device=device, dtype=float_dtype) for n in (5, 3)]
        right = NT(right_parts, ragged_dims=(1,))
        compiled = torch.compile(lambda x, y: operation(x, y), backend="inductor", fullgraph=True)
        output = compiled(left, right)
        for actual, reference in zip(output.unbind(), [left[index] @ part for index, part in enumerate(right_parts)]):
            assert_close(actual, reference)

    @pytest.mark.parametrize("ordering", ["left", "right", "both"])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("operation", [torch.bmm, torch.matmul])
    def test_bmm(self, device, ordering, batch_first, operation):
        dtype = torch.float64
        lengths = (2, 5)
        if ordering == "right":
            left = torch.randn(2, 4, 3, device=device, dtype=dtype, requires_grad=True)
            right_parts = [torch.randn(3, n, device=device, dtype=dtype, requires_grad=True) for n in lengths]
            right = NT(right_parts, ragged_dims=(1,), batch_first=batch_first)
            reference_left = left.detach().clone().requires_grad_()
            reference_right = [part.detach().clone().requires_grad_() for part in right_parts]
            actual_inputs, reference_inputs = (left, *right_parts), (reference_left, *reference_right)
            expected = [reference_left[index] @ part for index, part in enumerate(reference_right)]
        else:
            left_parts = [torch.randn(n, 3, device=device, dtype=dtype, requires_grad=True) for n in lengths]
            left = NT(left_parts, ragged_dims=(0,), batch_first=batch_first)
            reference_left = [part.detach().clone().requires_grad_() for part in left_parts]
            if ordering == "both":
                right_parts = [torch.randn(3, 4, device=device, dtype=dtype, requires_grad=True) for _ in lengths]
                right = NT(right_parts, ragged_dims=(0,), batch_first=batch_first)
                reference_right = [part.detach().clone().requires_grad_() for part in right_parts]
                actual_inputs, reference_inputs = (*left_parts, *right_parts), (*reference_left, *reference_right)
            else:
                right = torch.randn(2, 3, 4, device=device, dtype=dtype, requires_grad=True)
                reference_right = right.detach().clone().requires_grad_()
                actual_inputs, reference_inputs = (*left_parts, right), (*reference_left, reference_right)
            expected = [part @ reference_right[index] for index, part in enumerate(reference_left)]
        output = operation(left, right)
        assert output.batch_first is batch_first
        samples = output.unbind(0 if batch_first else 1)
        torch.testing.assert_close(samples, expected)
        probes = [torch.randn_like(part) for part in expected]
        gradients = torch.autograd.grad(
            sum((part * probe).sum() for part, probe in zip(samples, probes)), actual_inputs
        )
        references = torch.autograd.grad(
            sum((part * probe).sum() for part, probe in zip(expected, probes)), reference_inputs
        )
        torch.testing.assert_close(gradients, references)

    @pytest.mark.parametrize("ordering", ["left", "right"])
    def test_matmul_hvp(self, device, ordering):
        parts = [torch.randn(3, 3, device=device, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        dense = torch.randn(2, 3, 3, device=device, dtype=torch.float64, requires_grad=True)
        reference_parts = [part.detach().clone().requires_grad_() for part in parts]
        reference_dense = dense.detach().clone().requires_grad_()
        nested = NT(parts, ragged_dims=(0,) if ordering == "left" else (1,))
        output = torch.matmul(nested, dense) if ordering == "left" else torch.matmul(dense, nested)
        expected = [
            part @ reference_dense[index] if ordering == "left" else reference_dense[index] @ part
            for index, part in enumerate(reference_parts)
        ]
        inputs, reference_inputs = (*parts, dense), (*reference_parts, reference_dense)
        gradients = torch.autograd.grad(output.values().square().sum(), inputs, create_graph=True)
        references = torch.autograd.grad(
            sum(part.square().sum() for part in expected), reference_inputs, create_graph=True
        )
        vectors = [torch.randn_like(part) for part in inputs]
        actual = torch.autograd.grad(sum((grad * vector).sum() for grad, vector in zip(gradients, vectors)), inputs)
        reference = torch.autograd.grad(
            sum((grad * vector).sum() for grad, vector in zip(references, vectors)), reference_inputs
        )
        torch.testing.assert_close(actual, reference)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("beta", [0, 0.7])
    def test_baddbmm(self, device, batch_first, beta):
        parts = [torch.randn(n, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 5)]
        right = torch.randn(2, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(2, 1, 4, device=device, dtype=torch.float64, requires_grad=True)
        if beta == 0:
            with torch.no_grad():
                bias.fill_(float("nan"))
        reference_parts = [part.detach().clone().requires_grad_() for part in parts]
        reference_right = right.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        output = torch.baddbmm(bias, NT(parts, ragged_dims=(0,), batch_first=batch_first), right, alpha=0.5, beta=beta)
        expected = [
            torch.baddbmm(
                reference_bias[index], part.unsqueeze(0), reference_right[index].unsqueeze(0), alpha=0.5, beta=beta
            ).squeeze(0)
            for index, part in enumerate(reference_parts)
        ]
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
        gradients = torch.autograd.grad(output.values().square().sum(), (*parts, right, bias))
        references = torch.autograd.grad(
            sum(part.square().sum() for part in expected), (*reference_parts, reference_right, reference_bias)
        )
        torch.testing.assert_close(gradients, references)

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
    def test_baddbmm_integer_coefficients(self, device, dtype):
        parts = [torch.arange(1, n * 3 + 1, dtype=dtype, device=device).reshape(n, 3) for n in (2, 4)]
        right = torch.ones(2, 3, 2, dtype=dtype, device=device)
        bias = torch.full((2, 1, 2), 2, dtype=dtype, device=device)
        nested = NT(parts, ragged_dims=(0,))
        try:
            torch.baddbmm(bias[0], parts[0].unsqueeze(0), right[:1])
        except NotImplementedError as error:
            pytest.skip(f"Native baddbmm does not support {device}/{dtype}: {error}")
        for alpha, beta in (
            (1.5, 1.5),
            (0.5, 0.5),
            (-1, 1),
            (-1.5, -0.5),
            (1 + 0j, 1 + 0j),
            (float(torch.iinfo(dtype).max) + 0.9, 0),
            (torch.iinfo(dtype).max + 1, 1),
            (1, float("nan")),
        ):
            try:
                expected = [
                    torch.baddbmm(
                        bias[index], part.unsqueeze(0), right[index : index + 1], alpha=alpha, beta=beta
                    ).squeeze(0)
                    for index, part in enumerate(parts)
                ]
            except RuntimeError:
                with pytest.raises(RuntimeError, match="overflow"):
                    torch.baddbmm(bias, nested, right, alpha=alpha, beta=beta)
            else:
                output = torch.baddbmm(bias, nested, right, alpha=alpha, beta=beta)
                assert output.dtype == dtype
                torch.testing.assert_close(output.unbind(), expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_baddbmm_integer_coefficients_compile(self, device, backend):
        dtype = torch.int64
        dense = torch.ones(2, 2, 2, device=device, dtype=dtype)
        bias = 2 * dense
        try:
            expected = torch.baddbmm(bias, dense, dense, alpha=1.5, beta=1.5)
        except NotImplementedError as error:
            pytest.skip(f"Native baddbmm does not support {device}/{dtype}: {error}")
        operation = torch.compile(
            lambda input, lhs, rhs: torch.baddbmm(input, lhs, rhs, alpha=1.5, beta=1.5),
            backend=backend,
            fullgraph=True,
        )
        actual = operation(bias, NT(dense.unbind(), ragged_dims=(0,)), dense)
        torch.testing.assert_close(actual.tensor, expected)
        assert actual.dtype == dtype

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    def test_baddbmm_inexact_coefficients(self, device, dtype):
        parts = [torch.randn(n, 3, device=device, dtype=dtype, requires_grad=True) for n in (2, 4)]
        right = torch.randn(2, 3, 2, device=device, dtype=dtype, requires_grad=True)
        bias = torch.randn(2, 1, 2, device=device, dtype=dtype, requires_grad=True)
        references = [part.detach().clone().requires_grad_() for part in parts]
        reference_right = right.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        alpha, beta = (1.5 + 0.25j, 0.5 - 0.75j) if dtype.is_complex else (1.5, 0.5)
        actual = torch.baddbmm(bias, NT(parts, ragged_dims=(0,)), right, alpha=alpha, beta=beta)
        expected = [
            torch.baddbmm(
                reference_bias[index], part.unsqueeze(0), reference_right[index : index + 1], alpha=alpha, beta=beta
            ).squeeze(0)
            for index, part in enumerate(references)
        ]
        torch.testing.assert_close(actual.unbind(), expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().abs().square().sum(), (*parts, right, bias)),
            torch.autograd.grad(
                sum(part.abs().square().sum() for part in expected), (*references, reference_right, reference_bias)
            ),
        )

    @staticmethod
    def _baddbmm_nested_matrix(value):
        # A zero batch still carries its physical matrix shape and source edge.
        if value.shape[0]:
            return NT(value.unbind(), ragged_dims=(0,))
        batch, rows, columns = value.shape
        return NT.from_packed(
            value.reshape(batch * rows, columns),
            torch.zeros(1, dtype=torch.long, device="cpu"),
            torch.empty(0, 2, dtype=torch.long, device="cpu"),
            ragged_dims=(0,),
            outer_size=tuple(value.shape),
        )

    @pytest.mark.parametrize("argument", ["alpha", "beta"])
    def test_baddbmm_scalars(self, device, argument):
        dtype = torch.float32
        left = torch.ones(2, 2, 3, device=device, dtype=dtype)
        right = torch.ones(2, 3, 2, device=device, dtype=dtype)
        bias = torch.ones(2, 2, 2, device=device, dtype=dtype)
        nested = self._baddbmm_nested_matrix(left)
        for coefficient in (1 + 1j, 1e40):
            kwargs = {argument: coefficient}
            try:
                expected = torch.baddbmm(bias, left, right, **kwargs)
            except RuntimeError:
                with pytest.raises(RuntimeError, match="overflow"):
                    torch.baddbmm(bias, nested, right, **kwargs)
            else:
                actual = torch.baddbmm(bias, nested, right, **kwargs)
                assert actual.dtype == dtype
                torch.testing.assert_close(actual.tensor, expected, equal_nan=True)

    @pytest.mark.parametrize(
        "dtype,rows,inner,alpha,beta",
        [
            (torch.uint8, 2, 0, 256, 0),
            (torch.uint8, 0, 2, 256, 0),
            (torch.int64, 0, 2, float("inf"), 1),
            (torch.float32, 2, 0, float("inf"), 0.5),
            (torch.float32, 2, 0, float("nan"), 0),
            (torch.float32, 2, 0, 1e40, 1),
            (torch.float32, 2, 0, 1, 1e40),
            (torch.float32, 2, 0, 1, 1 + 1j),
        ],
    )
    def test_baddbmm_empty(self, device, dtype, rows, inner, alpha, beta):
        left = torch.empty(1, rows, inner, device=device, dtype=dtype)
        right = torch.ones(1, inner, 2, device=device, dtype=dtype)
        bias = torch.full((1, rows, 2), 2, device=device, dtype=dtype)
        nested = self._baddbmm_nested_matrix(left)
        try:
            expected = torch.baddbmm(bias, left, right, alpha=alpha, beta=beta)
        except RuntimeError:
            with pytest.raises(RuntimeError):
                torch.baddbmm(bias, nested, right, alpha=alpha, beta=beta)
        else:
            actual = torch.baddbmm(bias, nested, right, alpha=alpha, beta=beta)
            assert actual.dtype == dtype
            torch.testing.assert_close(actual.tensor, expected, equal_nan=True)

    @pytest.mark.parametrize(
        "shape,bias_kind,nested_side",
        [
            ((1, 0, 2, 3), "scalar", "left"),
            ((1, 2, 2, 0), "dense", "right"),
            ((0, 2, 2, 3), "nested", "left"),
            ((1, 0, 2, 3), "nested", "bias"),
        ],
    )
    def test_baddbmm_empty_grad(self, device, shape, bias_kind, nested_side):
        alpha = beta = float("inf")
        batch, rows, inner, columns = shape
        left = torch.ones(batch, rows, inner, device=device, requires_grad=True)
        right = torch.ones(batch, inner, columns, device=device, requires_grad=True)
        bias = torch.ones(() if bias_kind == "scalar" else (batch, 1, columns), device=device, requires_grad=True)
        references = tuple(value.detach().clone().requires_grad_() for value in (bias, left, right))
        operands = [bias, left, right]
        if nested_side != "bias":
            index = 1 if nested_side == "left" else 2
            operands[index] = self._baddbmm_nested_matrix(operands[index])
        if bias_kind == "nested":
            operands[0] = self._baddbmm_nested_matrix(bias)
        actual = torch.baddbmm(*operands, alpha=alpha, beta=beta)
        expected = torch.baddbmm(*references, alpha=alpha, beta=beta)
        torch.testing.assert_close(actual.tensor, expected, equal_nan=True)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().sum(), (bias, left, right)),
            torch.autograd.grad(expected.sum(), references),
            equal_nan=True,
        )

    @pytest.mark.parametrize("mapped,batch,alpha", [("right", 3, 0.5), ("right", 0, 1e40), ("bias", 0, 1e40)])
    def test_baddbmm_vmap_scalars(self, device, mapped, batch, alpha):
        left = torch.ones(2, 2, 3, device=device)
        right = torch.ones(2, 3, 2, device=device)
        bias = torch.zeros(2, 2, 2, device=device)
        nested = self._baddbmm_nested_matrix(left)
        mapped_value = (right if mapped == "right" else bias).unsqueeze(0).expand(batch, -1, -1, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            if mapped == "right":
                actual = torch.vmap(lambda value: torch.baddbmm(bias, nested, value, alpha=alpha).values())(
                    mapped_value
                )
                expected = torch.vmap(lambda value: torch.baddbmm(bias, left, value, alpha=alpha))(mapped_value)
            else:
                actual = torch.vmap(lambda value: torch.baddbmm(value, nested, right, alpha=alpha).values())(
                    mapped_value
                )
                expected = torch.vmap(lambda value: torch.baddbmm(value, left, right, alpha=alpha))(mapped_value)
        torch.testing.assert_close(actual.reshape_as(expected), expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_baddbmm_partial_grad(self, device, side):
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        fill = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            left = torch.ones(1, 2, 3, device=device, requires_grad=side == "left")
            right = torch.ones(1, 3, 2, device=device, requires_grad=side == "right")
            bias = torch.ones(1, 2, 2, device=device)
            references = tuple(value.detach().clone().requires_grad_(value.requires_grad) for value in (left, right))
            target = left if side == "left" else right
            reference_target = references[0] if side == "left" else references[1]
            with torch.autograd.set_detect_anomaly(True):
                actual = torch.baddbmm(bias, self._baddbmm_nested_matrix(left), right, alpha=1.5)
                expected = torch.baddbmm(bias, *references, alpha=1.5)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.values().sum(), target),
                    torch.autograd.grad(expected.sum(), reference_target),
                )
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.utils.deterministic.fill_uninitialized_memory = fill

    def test_baddbmm_partial_target(self, device):
        # Both matrices require gradients, but the unrequested right VJP
        # overflows before multiplying by zero. Native never evaluates it.
        left = torch.full(
            (1, 2, 1), torch.finfo(torch.float64).max, device=device, dtype=torch.float64, requires_grad=True
        )
        right = torch.zeros(1, 1, 1, device=device, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros_like(left)
        references = tuple(value.detach().clone().requires_grad_() for value in (left, right))
        with torch.autograd.set_detect_anomaly(True):
            actual = torch.baddbmm(bias, self._baddbmm_nested_matrix(left), right, alpha=0)
            expected = torch.baddbmm(bias, *references, alpha=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual.values(), left, torch.full_like(actual.values(), 2)),
                torch.autograd.grad(expected, references[0], torch.full_like(expected, 2)),
            )

    @pytest.mark.parametrize("batch,columns,bias_shape", [(1, 2, (2, 2)), (2, 4, (4,))])
    def test_baddbmm_column_bias(self, device, batch, columns, bias_shape):
        left = torch.ones(batch, 2, 3, device=device, requires_grad=True)
        right = torch.ones(batch, 3, columns, device=device, requires_grad=True)
        bias = (
            torch.arange(math.prod(bias_shape), device=device, dtype=torch.float32).reshape(bias_shape) - 1
        ).requires_grad_()
        references = tuple(value.detach().clone().requires_grad_() for value in (bias, left, right))
        actual = torch.baddbmm(bias, left, NT(right.unbind(), ragged_dims=(1,)))
        expected = torch.baddbmm(*references)
        torch.testing.assert_close(actual.tensor, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().square().sum(), (bias, left, right)),
            torch.autograd.grad(expected.square().sum(), references),
        )

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("broadcast", [False, True])
    def test_baddbmm_nested_bias(self, device, axis, broadcast):
        shapes = [(length, 3) if axis == 0 else (3, length) for length in ((0, 4) if broadcast else (2, 2))]
        left = [torch.randn(rows, 2, device=device, dtype=torch.float64, requires_grad=True) for rows, _ in shapes]
        right = [
            torch.randn(2, columns, device=device, dtype=torch.float64, requires_grad=True) for _, columns in shapes
        ]
        bias = [
            torch.randn(
                *((1 if broadcast and dim == axis else size) for dim, size in enumerate(shape)),
                device=device,
                dtype=torch.float64,
                requires_grad=True,
            )
            for shape in shapes
        ]
        references = [
            tuple(value.detach().clone().requires_grad_() for value in group) for group in (bias, left, right)
        ]
        lhs = NT(left, ragged_dims=(0,)) if axis == 0 else torch.stack(left)
        rhs = NT(right, ragged_dims=(1,)) if axis == 1 else torch.stack(right)
        actual = torch.baddbmm(NT(bias, ragged_dims=(1 - axis,)), lhs, rhs, alpha=0.5, beta=0.7)
        expected = [
            torch.baddbmm(b, l.unsqueeze(0), r.unsqueeze(0), alpha=0.5, beta=0.7).squeeze(0)
            for b, l, r in zip(*references)
        ]
        torch.testing.assert_close(actual.unbind(), expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().square().sum(), (*bias, *left, *right)),
            torch.autograd.grad(sum(value.square().sum() for value in expected), sum(references, ())),
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_baddbmm_jvp_order(self, device, dtype, axis):
        values = tuple(torch.ones(1, 1, 1, device=device, dtype=dtype) for _ in range(3))
        large = 4 / torch.finfo(dtype).eps
        directions = (torch.full_like(values[0], large), torch.full_like(values[1], -large), torch.ones_like(values[2]))

        def operation(bias, left, right):
            if axis == 0:
                left = NT(left.unbind(), ragged_dims=(0,))
            else:
                right = NT(right.unbind(), ragged_dims=(1,))
            return torch.baddbmm(bias, left, right).tensor

        torch.testing.assert_close(
            torch.func.jvp(operation, values, directions),
            torch.func.jvp(torch.baddbmm, values, directions),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_baddbmm_captured(self, device, axis, requires_grad):
        bias = torch.randn(2, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
        left = torch.randn(2, 3, 2, device=device, dtype=torch.float64, requires_grad=requires_grad)
        right = torch.randn(2, 2, 4, device=device, dtype=torch.float64, requires_grad=requires_grad)
        references = tuple(value.detach().clone().requires_grad_(value.requires_grad) for value in (bias, left, right))
        captured = NT((left if axis == 0 else right).unbind(), ragged_dims=(axis,))

        def operation(value):
            return torch.baddbmm(
                NT(value.unbind(), ragged_dims=(0,)), captured if axis == 0 else left, right if axis == 0 else captured
            ).tensor

        direction = torch.randn_like(bias)
        actual = torch.func.jvp(operation, (bias,), (direction,))
        expected = torch.func.jvp(lambda value: torch.baddbmm(value, *references[1:]), references[:1], (direction,))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(value.square().sum() for value in actual), bias),
            torch.autograd.grad(sum(value.square().sum() for value in expected), references[0]),
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("autocast", [False, True])
    def test_baddbmm_precision(self, device, dtype, autocast):
        input_dtype = torch.float32 if autocast else dtype
        left = torch.tensor([[[1.0, 0.001]]], device=device, dtype=input_dtype, requires_grad=True)
        right = torch.ones(1, 2, 1, device=device, dtype=input_dtype, requires_grad=True)
        bias = torch.full((1, 1, 1), -1, device=device, dtype=input_dtype, requires_grad=True)
        references = tuple(value.detach().clone().requires_grad_() for value in (bias, left, right))
        with torch.autocast(device.type, dtype=dtype, enabled=autocast):
            actual = torch.baddbmm(bias, self._baddbmm_nested_matrix(left), right)
            expected = torch.baddbmm(*references)
        assert actual.dtype == expected.dtype == dtype
        torch.testing.assert_close(actual.tensor, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().sum(), (bias, left, right)),
            torch.autograd.grad(expected.sum(), references),
        )

        # Matrix derivatives round before alpha, even with FP32 autocast inputs.
        denominator = 1024 if dtype == torch.float16 else 128
        alpha = (denominator - 1) / denominator
        unit = torch.ones((), device=device, dtype=dtype)
        upstream = torch.nextafter(unit, torch.full_like(unit, float("inf")))
        maximum = torch.full((), torch.finfo(dtype).max, device=device, dtype=dtype)
        if dtype == torch.bfloat16:
            maximum = torch.nextafter(maximum, torch.zeros_like(maximum))
        left = torch.zeros(1, 1, 1, device=device, dtype=input_dtype, requires_grad=True)
        right = maximum.to(input_dtype).reshape(1, 1, 1)
        bias = torch.zeros_like(left)
        reference = left.detach().clone().requires_grad_()
        with torch.autocast(device.type, dtype=dtype, enabled=autocast):
            actual = torch.baddbmm(bias, self._baddbmm_nested_matrix(left), right, alpha=alpha)
            expected = torch.baddbmm(bias, reference, right, alpha=alpha)
        torch.testing.assert_close(actual.tensor, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values(), left, upstream.expand_as(actual.values())),
            torch.autograd.grad(expected, reference, upstream.expand_as(expected)),
        )
        primal = left.detach()
        direction = upstream.to(input_dtype).expand_as(primal)
        with torch.autocast(device.type, dtype=dtype, enabled=autocast):
            actual_tangent = torch.func.jvp(
                lambda value: torch.baddbmm(bias, self._baddbmm_nested_matrix(value), right, alpha=alpha).values(),
                (primal,),
                (direction,),
            )[1]
            expected_tangent = torch.func.jvp(
                lambda value: torch.baddbmm(bias, value, right, alpha=alpha),
                (primal,),
                (direction,),
            )[1]
        torch.testing.assert_close(actual_tangent.reshape_as(expected_tangent), expected_tangent)

        # Bias scaling rounds before broadcast reduction: opposite overflows
        # must remain NaN rather than canceling in a wider accumulator.
        left = torch.zeros(1, 2, 1, device=device, dtype=input_dtype)
        right = torch.ones(1, 1, 1, device=device, dtype=input_dtype)
        bias = torch.zeros(1, 1, 1, device=device, dtype=input_dtype, requires_grad=True)
        reference = bias.detach().clone().requires_grad_()
        beta = (denominator + 1) / denominator
        with torch.autocast(device.type, dtype=dtype, enabled=autocast):
            actual = torch.baddbmm(bias, self._baddbmm_nested_matrix(left), right, beta=beta)
            expected = torch.baddbmm(reference, left, right, beta=beta)
        probe = torch.stack((maximum, -maximum)).reshape_as(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values(), bias, probe.reshape_as(actual.values())),
            torch.autograd.grad(expected, reference, probe),
            equal_nan=True,
        )

    @pytest.mark.parametrize("alpha", [1.5, float("inf")])
    def test_baddbmm_derivatives(self, device, alpha):
        left = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]], device=device, dtype=torch.float64, requires_grad=True)
        right = torch.ones(1, 2, 1, device=device, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(1, 2, 1, device=device, dtype=torch.float64)
        references = tuple(value.detach().clone().requires_grad_() for value in (left, right))
        nested = self._baddbmm_nested_matrix(left)
        actual = torch.baddbmm(bias, nested, right, alpha=alpha).values()
        expected = torch.baddbmm(bias, *references, alpha=alpha)
        higher = alpha == 1.5
        gradients = torch.autograd.grad(actual, (left, right), torch.ones_like(actual), create_graph=higher)
        reference_gradients = torch.autograd.grad(expected, references, torch.ones_like(expected), create_graph=higher)
        torch.testing.assert_close(gradients, reference_gradients, equal_nan=True)
        if higher:
            torch.testing.assert_close(
                torch.autograd.grad(gradients[0].sum(), right),
                torch.autograd.grad(reference_gradients[0].sum(), references[1]),
            )
        else:
            # A bias-only dual still has both native zero matrix directions.
            left, right = left.detach(), right.detach()
            actual = torch.func.jvp(
                lambda value: torch.baddbmm(value, self._baddbmm_nested_matrix(left), right, alpha=alpha).values(),
                (bias,),
                (torch.ones_like(bias),),
            )
            expected = torch.func.jvp(
                lambda value: torch.baddbmm(value, left, right, alpha=alpha),
                (bias,),
                (torch.ones_like(bias),),
            )
            torch.testing.assert_close(actual[1].reshape_as(expected[1]), expected[1], equal_nan=True)

    def test_baddbmm_unit_derivatives(self, device):
        for coefficient in (1, 1 + 0j):
            operands = tuple(
                torch.ones(1, 1, 1, device=device, dtype=torch.complex128, requires_grad=True) for _ in range(3)
            )
            references = tuple(value.detach().clone().requires_grad_() for value in operands)

            def operation(bias, left, right, coefficient=coefficient):
                return torch.baddbmm(
                    bias, self._baddbmm_nested_matrix(left), right, alpha=coefficient, beta=coefficient
                ).values()

            actual = operation(*operands)
            expected = torch.baddbmm(*references, alpha=coefficient, beta=coefficient)
            cotangent = torch.full_like(expected, complex(float("inf"), 0))
            gradients = torch.autograd.grad(actual, operands, cotangent.reshape_as(actual))
            reference_gradients = torch.autograd.grad(expected, references, cotangent)
            torch.testing.assert_close(
                tuple(torch.view_as_real(value) for value in gradients),
                tuple(torch.view_as_real(value) for value in reference_gradients),
                equal_nan=True,
            )
            for active in range(3):
                values = tuple(value.detach() for value in operands)

                def nested(value, active=active, values=values, operation=operation):
                    args = list(values)
                    args[active] = value
                    return operation(*args)

                def native(value, active=active, coefficient=coefficient, values=values):
                    args = list(values)
                    args[active] = value
                    return torch.baddbmm(*args, alpha=coefficient, beta=coefficient)

                primal = values[active]
                tangent = torch.full_like(primal, complex(float("inf"), 0))
                actual = torch.func.jvp(nested, (primal,), (tangent,))[1]
                expected = torch.func.jvp(native, (primal,), (tangent,))[1]
                torch.testing.assert_close(
                    torch.view_as_real(actual.reshape_as(expected)),
                    torch.view_as_real(expected),
                    equal_nan=True,
                )

    @pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
    def test_baddbmm_zero_beta(self, device, dtype):
        left = torch.ones(1, 2, 2, device=device, dtype=dtype)
        right = torch.ones_like(left)
        bias = torch.full_like(left, float("nan"), requires_grad=True)
        reference_bias = bias.detach().clone().requires_grad_()
        nested = self._baddbmm_nested_matrix(left)
        actual = torch.baddbmm(bias, nested, right, beta=0)
        expected = torch.baddbmm(reference_bias, left, right, beta=0)
        torch.testing.assert_close(actual.tensor, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.values(), bias, torch.full_like(actual.values(), float("inf")))[0],
            torch.autograd.grad(expected, reference_bias, torch.full_like(expected, float("inf")))[0],
            equal_nan=True,
        )
        with torch.autograd.forward_ad.dual_level():
            dual_bias = torch.autograd.forward_ad.make_dual(bias, torch.full_like(bias, float("inf")))
            actual = torch.baddbmm(dual_bias, nested, right, beta=0)
            expected = torch.baddbmm(dual_bias, left, right, beta=0)
            actual_tangent = torch.autograd.forward_ad.unpack_dual(actual.values()).tangent
            expected_tangent = torch.autograd.forward_ad.unpack_dual(expected).tangent
            torch.testing.assert_close(actual_tangent, expected_tangent.reshape_as(actual_tangent), equal_nan=True)

    @pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_baddbmm_scalars_compile(self, device, backend, run_isolated):
        run_isolated(f"""
            import torch
            from danling.tensors import NestedTensor as NT
            for coefficient in (1e40, 1 + 1j):
                torch.compiler.reset()
                value = torch.ones(1, 2, 2, device={str(device)!r})
                source = NT(value.unbind(), ragged_dims=(0,))
                def operation(bias, lhs, rhs):
                    return torch.baddbmm(bias, lhs, rhs, alpha=coefficient)
                run = torch.compile(operation, backend={backend!r}, fullgraph=True, dynamic=True)
                try:
                    run(value, source, value)
                except RuntimeError as error:
                    assert 'overflow' in str(error), str(error)
                else:
                    raise AssertionError('compiled baddbmm accepted an invalid Scalar')
            """)

    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("zero_contraction", [False, True])
    def test_baddbmm_empty_compile(self, device, backend, zero_contraction, run_isolated):
        rows, inner = (2, 0) if zero_contraction else (0, 3)
        run_isolated(f"""
            import torch
            from danling.tensors import NestedTensor as NT
            torch.compiler.reset()
            bias = torch.ones((), device={str(device)!r}, requires_grad=True)
            lhs = torch.ones(2, {rows}, {inner}, device={str(device)!r}, requires_grad=True)
            rhs = torch.ones(2, {inner}, 2, device={str(device)!r}, requires_grad=True)
            references = tuple(x.detach().clone().requires_grad_() for x in (bias, lhs, rhs))
            def operation(input, left, right):
                return torch.baddbmm(input, left, right, alpha=float('inf'), beta=0.5)
            run = torch.compile(operation, backend={backend!r}, fullgraph=True, dynamic=True)
            actual = run(bias, NT(lhs.unbind(), ragged_dims=(0,)), rhs)
            expected = operation(*references)
            torch.testing.assert_close(actual.tensor, expected, equal_nan=True)
            torch.testing.assert_close(
                torch.autograd.grad(actual.values().sum(), (bias, lhs, rhs)),
                torch.autograd.grad(expected.sum(), references), equal_nan=True,
            )
            """)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_baddbmm_partition_compile(self, device, backend):
        for alpha in (float("inf"), 1e40):
            torch.compiler.reset()

            def operation(value, matrix, bias, alpha=alpha):
                return torch.baddbmm(bias, value[:, 1:], matrix, alpha=alpha, beta=0.5)

            run = torch.compile(operation, backend=backend, fullgraph=True, dynamic=True)
            for lengths in ((1, 1), (0, 2), (2, 4)):
                parts = [torch.ones(n, 3, device=device) for n in lengths]
                for part in parts:
                    if part.shape[0] > 1:
                        part[1].zero_()
                    part.requires_grad_()
                matrix = torch.ones(2, 3, 2, device=device, requires_grad=True)
                bias = torch.ones(2, device=device, requires_grad=True)
                references = [part.detach().clone().requires_grad_() for part in parts]
                reference_matrix = matrix.detach().clone().requires_grad_()
                reference_bias = bias.detach().clone().requires_grad_()
                source = NT(parts, ragged_dims=(0,))
                if alpha == 1e40 and any(n > 1 for n in lengths):
                    with pytest.raises(RuntimeError, match="overflow"):
                        run(source, matrix, bias)
                    continue
                actual = run(source, matrix, bias)
                expected = [
                    torch.baddbmm(
                        reference_bias,
                        part[1:].unsqueeze(0),
                        reference_matrix[index : index + 1],
                        alpha=alpha,
                        beta=0.5,
                    ).squeeze(0)
                    for index, part in enumerate(references)
                ]
                torch.testing.assert_close(actual.unbind(), expected, equal_nan=True)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.values().sum(), (*parts, matrix, bias)),
                    torch.autograd.grad(
                        sum(part.sum() for part in expected), (*references, reference_matrix, reference_bias)
                    ),
                    equal_nan=True,
                )

    @pytest.mark.parametrize("operation", [torch.bmm, torch.baddbmm])
    def test_bmm_errors(self, device, operation):
        left = NT([torch.randn(n, 3, device=device) for n in (2, 5)], ragged_dims=(0,))
        right = torch.randn(2, 3, 4, device=device)

        def call(a, b, **kwargs):
            return (
                operation(a, b, **kwargs)
                if operation is torch.bmm
                else operation(torch.zeros((), device=device), a, b, **kwargs)
            )

        for invalid in (NT([torch.randn(3, device=device)]), NT([torch.randn(2, 3, 4, device=device)])):
            with pytest.raises(RuntimeError, match="3-D"):
                call(invalid, right)
        with pytest.raises(RuntimeError, match="batch"):
            call(left, torch.randn(1, 3, 4, device=device))
        with pytest.raises(RuntimeError, match="contracted"):
            call(left, torch.randn(2, 2, 4, device=device))
        with pytest.raises(NotImplementedError, match="out"):
            call(left, right, out=torch.empty(2, 5, 4, device=device))

    def test_jagged_attention_matmul(self, device, float_dtype):
        query = NT(
            [
                torch.randn(2, 5, 4, device=device, dtype=float_dtype),
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        key = NT(
            [
                torch.randn(2, 4, 5, device=device, dtype=float_dtype),
                torch.randn(2, 4, 3, device=device, dtype=float_dtype),
            ]
        )
        value = NT(
            [
                torch.randn(2, 5, 6, device=device, dtype=float_dtype),
                torch.randn(2, 3, 6, device=device, dtype=float_dtype),
            ]
        )

        scores = torch.matmul(query, key)
        probs = torch.softmax(scores, dim=-1)
        log_probs = torch.log_softmax(scores, dim=-1)
        context = torch.matmul(probs, value)

        score_ref = NT([torch.matmul(q, k) for q, k in zip(query, key)], **reference_options(query))
        prob_ref = NT([torch.softmax(score, dim=-1) for score in score_ref], **reference_options(query))
        log_prob_ref = NT([torch.log_softmax(score, dim=-1) for score in score_ref], **reference_options(query))
        context_ref = NT([torch.matmul(prob, val) for prob, val in zip(prob_ref, value)], **reference_options(query))
        stage_atol, stage_rtol = low_precision_cuda_tolerances(
            device, float_dtype, default=(1e-5, 1e-5), fp16=(3e-3, 3e-3), bf16=(8e-3, 2e-2)
        )
        context_atol, context_rtol = low_precision_cuda_tolerances(
            device, float_dtype, default=(1e-5, 1e-5), fp16=(3e-3, 3e-3), bf16=(2e-2, 3e-2)
        )
        assert_close(scores, score_ref, atol=stage_atol, rtol=stage_rtol)
        assert_close(probs, prob_ref, atol=stage_atol, rtol=stage_rtol)
        assert_close(log_probs, log_prob_ref, atol=stage_atol, rtol=stage_rtol)
        assert_close(context, context_ref, atol=context_atol, rtol=context_rtol)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_jagged_attention_matmul_compile(self, device, float_dtype):
        query = NT(
            [
                torch.randn(2, 5, 4, device=device, dtype=float_dtype),
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        key = NT(
            [
                torch.randn(2, 4, 5, device=device, dtype=float_dtype),
                torch.randn(2, 4, 3, device=device, dtype=float_dtype),
            ]
        )
        value = NT(
            [
                torch.randn(2, 5, 6, device=device, dtype=float_dtype),
                torch.randn(2, 3, 6, device=device, dtype=float_dtype),
            ]
        )

        def attention(query, key, value):
            scores = torch.matmul(query, key)
            probs = torch.softmax(scores, dim=-1)
            return torch.matmul(probs, value)

        compiled = torch.compile(attention, backend="inductor", fullgraph=True)
        output = compiled(query, key, value)

        reference = NT(
            [torch.matmul(torch.softmax(torch.matmul(q, k), dim=-1), v) for q, k, v in zip(query, key, value)],
            **reference_options(query),
        )
        context_atol, context_rtol = low_precision_cuda_tolerances(
            device, float_dtype, default=(1e-5, 1e-5), fp16=(3e-3, 3e-3), bf16=(2e-2, 3e-2)
        )
        assert_close(output, reference, atol=context_atol, rtol=context_rtol)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_matmul_compile_fullgraph_tensor_lhs(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 4, 5, device=device, dtype=float_dtype),
                torch.randn(1, 4, 5, device=device, dtype=float_dtype),
            ]
        )
        weight = torch.randn(3, 4, device=device, dtype=float_dtype)
        compiled = torch.compile(lambda x, y: torch.matmul(x, y), backend="inductor", fullgraph=True)
        output = compiled(weight, nt)
        reference = NT([torch.matmul(weight, t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_matmul_compile_fullgraph_tensor_rhs(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 4, device=device, dtype=float_dtype),
                torch.randn(1, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        weight = torch.randn(4, 5, device=device, dtype=float_dtype)
        compiled = torch.compile(lambda x, y: torch.matmul(x, y), backend="inductor", fullgraph=True)
        output = compiled(nt, weight)
        reference = NT([torch.matmul(t, weight) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_matmul_supports_tensor_lhs(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(2, 4, device=device, dtype=float_dtype),
            ]
        )
        weight = torch.randn(5, 2, device=device, dtype=float_dtype)
        output = torch.matmul(weight, nt)
        reference = NT([torch.matmul(weight, t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_matmul_supports_tensor_rhs(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ],
            padding_value=-1.0,
        )
        weight = torch.randn(3, 4, device=device, dtype=float_dtype)
        output = torch.matmul(nt, weight)
        reference = NT([torch.matmul(t, weight) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_mm_compile_fullgraph_tensor_lhs(self, device, float_dtype):
        left = torch.randn(5, 4, device=device, dtype=float_dtype)
        right = NT(
            [
                torch.randn(4, 3, device=device, dtype=float_dtype),
                torch.randn(4, 2, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(lambda x, y: torch.mm(x, y), backend="inductor", fullgraph=True)
        output = compiled(left, right)
        reference = NT([torch.mm(left, b) for b in right], **reference_options(right))
        assert_close(output, reference)

    def test_mm(self, device, float_dtype):
        left = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 2, device=device, dtype=float_dtype),
            ]
        )
        right = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(2, 5, device=device, dtype=float_dtype),
            ],
            **reference_options(left),
        )
        output = torch.mm(left, right)
        reference = NT([torch.mm(a, b) for a, b in zip(left, right)], **reference_options(left))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compiled_dense_outer(self, device, float_dtype):
        left = torch.randn(4, device=device, dtype=float_dtype)
        right = NT(
            [
                torch.randn(3, device=device, dtype=float_dtype),
                torch.randn(2, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(lambda x, y: torch.outer(x, y), backend="inductor", fullgraph=True)
        output = compiled(left, right)
        reference = NT([torch.outer(left, b) for b in right], **reference_options(right))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_outer_compile_fullgraph_nested_vector(self, device, float_dtype):
        left = NT(
            [
                torch.randn(3, device=device, dtype=float_dtype),
                torch.randn(2, device=device, dtype=float_dtype),
            ]
        )
        right = torch.randn(4, device=device, dtype=float_dtype)
        compiled = torch.compile(lambda x, y: torch.outer(x, y), backend="inductor", fullgraph=True)
        output = compiled(left, right)
        reference = NT([torch.outer(a, right) for a in left], **reference_options(left))
        assert_close(output, reference)

    def test_mv_dense_matrix_nested_vector(self, device, float_dtype):
        lhs = torch.randn(6, 4, device=device, dtype=float_dtype)
        rhs = NT(
            [
                torch.randn(4, device=device, dtype=float_dtype),
                torch.randn(4, device=device, dtype=float_dtype),
            ]
        )
        result = torch.mv(lhs, rhs)
        reference = NT([torch.mv(lhs, vec) for vec in rhs], **reference_options(rhs))
        assert_close(result, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "inductor"])
    def test_vector_product(self, device, float_dtype, backend):
        parts = [torch.randn(n, 4, device=device, dtype=float_dtype) for n in (3, 5)]
        vector = torch.randn(4, device=device, dtype=float_dtype)
        run = torch.mv if backend is None else torch.compile(torch.mv, backend=backend, fullgraph=True)
        assert_close(run(NT(parts), vector), NT([torch.mv(part, vector) for part in parts]))


class TestMatrixOps:
    """Tests for matrix/linalg ops registered in torch_functions.py."""

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("batch_first", [False, True])
    @pytest.mark.parametrize(
        "operation", ["solve", "inv", "svd", "svd_u", "qr", "eigh", "cholesky", "matrix_power", "matrix_exp", "exp"]
    )
    def test_square_derivatives(self, device, operation, batched, batch_first):
        shapes = [(n, 3, 3) if batched else (n, n) for n in (2, 3)]
        bases = [torch.randn(shape, device=device, dtype=torch.float64) for shape in shapes]
        parts = [(x @ x.mT / 10 + torch.eye(x.size(-1), device=device)).requires_grad_() for x in bases]

        def apply(x):
            if operation == "solve":
                return torch.linalg.solve(x, x.square() if batch_first else x[..., :1].square())
            if operation == "svd":
                return torch.linalg.svd(x)[1]
            if operation == "svd_u":
                return torch.linalg.svd(x)[0]
            if operation in ("qr", "eigh"):
                return getattr(torch.linalg, operation)(x)[0]
            if operation == "exp":
                return torch.linalg.matrix_exp(x)
            if operation == "matrix_power":
                return torch.linalg.matrix_power(x, 2)
            if operation == "matrix_exp":
                return torch.matrix_exp(x)
            return getattr(torch.linalg, operation)(x)

        actual = apply(NT(parts, batch_first=batch_first)).unbind(0 if batch_first else 1)
        expected = [apply(part) for part in parts]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, parts, probes), torch.autograd.grad(expected, parts, probes)
        )

    def test_transposed_solve(self, device):
        left = [torch.randn(n, 3, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 4)]
        right = [torch.randn_like(x, requires_grad=True) for x in left]
        actual = torch.linalg.solve(NT(left).transpose(-2, -1), NT(right)).unbind()
        expected = [torch.linalg.solve(x.mT, y) for x, y in zip(left, right)]
        torch.testing.assert_close(actual, expected)
        probes = [torch.randn_like(part) for part in expected]
        inputs = (*left, *right)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
        )

    @pytest.mark.parametrize("operation", [torch.det, torch.linalg.det])
    def test_view_of_determinants_gradients(self, device, operation):
        parts = [torch.randn(n, n, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 3)]
        actual = operation(NT(parts)).unsqueeze(-1).unbind()
        expected = [operation(part).unsqueeze(-1) for part in parts]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )

    def test_det(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(lambda: torch.det(nt), lambda: (torch.det(a), torch.det(b)))
        if pair is None:
            return
        result, reference = pair
        ref_a, ref_b = reference
        assert_close(result[0].squeeze(), ref_a)
        assert_close(result[1].squeeze(), ref_b)

    def test_diag_1d_to_2d(self, device, float_dtype):
        a = torch.randn(3, device=device, dtype=float_dtype)
        b = torch.randn(4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.diag(nt)
        assert_close(result[0], torch.diag(a))
        assert_close(result[1], torch.diag(b))

    def test_diag_2d_to_1d(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.diag(nt)
        assert_close(result[0], torch.diag(a))
        assert_close(result[1], torch.diag(b))

    def test_diagflat(self, device, float_dtype):
        a = torch.randn(3, device=device, dtype=float_dtype)
        b = torch.randn(4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.diagflat(nt)
        assert_close(result[0], torch.diagflat(a))
        assert_close(result[1], torch.diagflat(b))

    def test_diagonal(self, device, float_dtype):
        a = torch.randn(3, 4, 5, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, 5, device=device, dtype=float_dtype)
        nt = NT([a, b])
        # dim1=1, dim2=2 in NestedTensor → dim1=0, dim2=1 in element
        result = torch.diagonal(nt, dim1=1, dim2=2)
        assert_close(result[0], torch.diagonal(a, dim1=0, dim2=1))
        assert_close(result[1], torch.diagonal(b, dim1=0, dim2=1))

    def test_diagonal_static_dims(self, device, float_dtype):
        a = torch.randn(2, 3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 3, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.diagonal(nt, dim1=2, dim2=3)
        assert_close(result[0], torch.diagonal(a, dim1=1, dim2=2))
        assert_close(result[1], torch.diagonal(b, dim1=1, dim2=2))

    def test_diagonal_mutation(self, device):
        values = torch.randn(5, 3, 4, device=device, requires_grad=True)
        x = NT(values.split((2, 3))) * 1
        result = x.diagonal(1, 2, 3)
        reference = values.clone()
        expected = reference.diagonal(1, 1, 2)
        probe = torch.randn_like(expected)
        assert_close(
            torch.autograd.grad(result, values, NT(probe.split((2, 3))), retain_graph=True),
            torch.autograd.grad(expected, values, probe, retain_graph=True),
        )
        result.mul_(2)
        expected.mul_(2)
        assert_close(x.values(), reference)
        for actual, target in ((x.values(), reference), (result.values(), expected)):
            assert_close(
                torch.autograd.grad(actual.sum(), values, retain_graph=True),
                torch.autograd.grad(target.sum(), values, retain_graph=True),
            )
        with torch.no_grad(), pytest.raises(RuntimeError, match="gathered"):
            torch.diagonal(x[:, 1:], dim1=2, dim2=3).zero_()

    @pytest.mark.parametrize("dim", [1, 2], ids=["ragged", "static"])
    def test_diagonal_method_gradients(self, device, dim):
        parts = [torch.randn(n, 3, 4, device=device, requires_grad=True) for n in (2, 5)]
        actual = NT(parts, ragged_dims=(0,)).diagonal(dim1=dim, dim2=-1).unbind()
        expected = [part.diagonal(dim1=dim - 1, dim2=-1) for part in parts]
        torch.testing.assert_close(actual, expected)
        gradients = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, parts, gradients), torch.autograd.grad(expected, parts, gradients)
        )

    def test_inverse(self, device, float_dtype):
        # Use well-conditioned matrices
        a = torch.eye(3, device=device, dtype=float_dtype) + 0.1 * torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.eye(4, device=device, dtype=float_dtype) + 0.1 * torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(
            lambda: torch.inverse(nt),
            lambda: NT([torch.inverse(a), torch.inverse(b)], **reference_options(nt)),
        )
        if pair is None:
            return
        result, reference = pair
        assert_close(result, reference)

    def test_matrix_exp(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(2, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        pair = _run_or_expect_unsupported(
            lambda: torch.matrix_exp(nt),
            lambda: NT([torch.matrix_exp(a), torch.matrix_exp(b)], **reference_options(nt)),
        )
        if pair is None:
            return
        result, reference = pair
        assert_close(result, reference, equal_nan=True)

    def test_matrix_power(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.matrix_power(nt, 3)
        assert_close(result[0], torch.matrix_power(a, 3))
        assert_close(result[1], torch.matrix_power(b, 3))

    def test_matrix_power_batched_ragged(self, device, float_dtype):
        a = torch.randn(2, 3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 3, 3, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.matrix_power(nt, 3)
        reference = NT([torch.matrix_power(a, 3), torch.matrix_power(b, 3)], **reference_options(nt))
        assert_close(result, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_matrix_power_compiled_batched_ragged(self, device, float_dtype):
        a = torch.randn(2, 3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 3, 3, device=device, dtype=float_dtype)
        nt = NT([a, b])
        compiled = torch.compile(lambda x: torch.matrix_power(x, 3), backend="inductor", fullgraph=True)
        result = compiled(nt)
        reference = NT([torch.matrix_power(a, 3), torch.matrix_power(b, 3)], **reference_options(nt))
        assert_close(result, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_repeat_interleave_compile_fullgraph(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(4, 3, device=device, dtype=float_dtype),
            ]
        )
        compiled = torch.compile(lambda x: torch.repeat_interleave(x, 2, dim=2), backend="inductor", fullgraph=True)
        result = compiled(nt)
        reference = NT([torch.repeat_interleave(t, 2, dim=1) for t in nt], **reference_options(nt))
        assert_close(result, reference)

    def test_repeat_interleave_no_dim(self, device, float_dtype):
        a = torch.randn(2, 3, device=device, dtype=float_dtype)
        b = torch.randn(3, 2, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.repeat_interleave(nt, 2)
        assert_close(result[0], torch.repeat_interleave(a, 2))
        assert_close(result[1], torch.repeat_interleave(b, 2))

    def test_repeat_interleave_with_dim(self, device, float_dtype):
        a = torch.randn(2, 3, device=device, dtype=float_dtype)
        b = torch.randn(2, 3, device=device, dtype=float_dtype)
        nt = NT([a, b])
        # dim=1 in NestedTensor → dim=0 in element
        result = torch.repeat_interleave(nt, 2, dim=1)
        assert_close(result[0], torch.repeat_interleave(a, 2, dim=0))
        assert_close(result[1], torch.repeat_interleave(b, 2, dim=0))

    def test_trace(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.trace(nt)
        # Scalar results get packed as 1-D elements in NestedTensor
        assert_close(result[0].squeeze(), torch.trace(a))
        assert_close(result[1].squeeze(), torch.trace(b))

    def test_tril(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.tril(nt)
        assert_close(result[0], torch.tril(a))
        assert_close(result[1], torch.tril(b))

    def test_triu(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.triu(nt)
        assert_close(result[0], torch.triu(a))
        assert_close(result[1], torch.triu(b))

    def test_triu_diagonal(self, device, float_dtype):
        a = torch.randn(3, 3, device=device, dtype=float_dtype)
        b = torch.randn(4, 4, device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.triu(nt, diagonal=1)
        assert_close(result[0], torch.triu(a, diagonal=1))
        assert_close(result[1], torch.triu(b, diagonal=1))


class TestNonzeroAndTake:

    def test_as_tuple_requires_matching_ndim(self, device):
        with pytest.raises(ValueError, match="same number of dimensions"):
            NT([torch.tensor([1, 0], device=device), torch.tensor([[1], [0]], device=device)])

    def test_nonzero_flattened(self, device):
        nt = NT(
            [
                torch.tensor([[1.0], [0.0]], device=device),
                torch.tensor([[0.0, 2.0]], device=device),
            ]
        )

        output = torch.nonzero(nt, as_tuple=False)
        reference = NT([torch.nonzero(t, as_tuple=False) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_nonzero_ignores_padding_value(self, device):
        nt = NT([torch.tensor([0, 1, 0], device=device), torch.tensor([2], device=device)], padding_value=9)
        output = torch.nonzero(nt, as_tuple=False)
        reference = NT([torch.nonzero(t, as_tuple=False) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.nonzero(nt, as_tuple=True)
        reference = (NT([torch.nonzero(t, as_tuple=True)[0] for t in nt], **reference_options(nt)),)
        assert isinstance(output, tuple)
        assert len(output) == 1
        assert_close(output[0], reference[0])

    def test_nonzero_parity_empty_result_dtype(self, device):
        nt = NT([torch.zeros(3, device=device), torch.zeros(1, device=device)], padding_value=7)
        output = torch.nonzero(nt, as_tuple=False)
        reference = NT([torch.nonzero(t, as_tuple=False) for t in nt], **reference_options(nt))

        assert_close(output, reference)
        assert output.dtype == torch.long
        assert output[0].shape == torch.Size([0, 1])
        assert output[1].shape == torch.Size([0, 1])

    def test_nonzero_multi_ragged(self, device):
        nt = NT(
            [
                torch.tensor([[1, 0, 0], [0, 1, 1]], device=device),
                torch.tensor([[0, 2, 0, 3]], device=device),
            ]
        )
        output = torch.nonzero(nt, as_tuple=False)
        reference = NT([torch.nonzero(t, as_tuple=False) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_nested_index_is_per_sample(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        index = NT([torch.tensor([1], device=device), torch.tensor([0, 2], device=device)], **reference_options(nt))
        output = torch.take(nt, index)
        reference = NT([torch.take(t.reshape(-1), i) for t, i in zip(nt, index)], **reference_options(nt))
        assert_close(output, reference)

    def test_take_tensor_index(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ],
            padding_value=99.0,
        )
        index = torch.tensor([0, 2], device=device)
        output = torch.take(nt, index)
        reference = torch.take(torch.cat([t.reshape(-1) for t in nt]), index)
        assert_close(output, reference)

    def test_count_nonzero(self, device):
        nt = NT([torch.tensor([1, 0, 2], device=device), torch.tensor([0], device=device)])
        output = torch.count_nonzero(nt)
        assert_close(output, torch.tensor(2, device=device))

        output = torch.count_nonzero(nt, dim=1)
        assert_close(output, torch.tensor([2, 0], device=device))

        with pytest.raises(ValueError):
            torch.count_nonzero(nt, dim=0)


class TestOrderStatistics:

    def test_kthvalue(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([3.0, 1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 0.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.kthvalue(nt, k=2, dim=1)
        reference = tuple(torch.stack([torch.kthvalue(t, k=2, dim=0)[idx] for t in nt]) for idx in range(2))
        assert_close(output[0], reference[0])
        assert_close(output[1], reference[1])

    def test_median_dim_none_and_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 2.0, 10.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ],
            padding_value=-123.0,
        )
        output = torch.median(nt)
        reference = torch.median(torch.cat([t.reshape(-1) for t in nt]))
        assert_close(output, reference)

        output = torch.median(nt, dim=1, keepdim=True)
        reference = tuple(torch.stack([torch.median(t, dim=0, keepdim=True)[idx] for t in nt]) for idx in range(2))
        assert_close(output[0], reference[0])
        assert_close(output[1], reference[1])

    def test_mode(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, float("nan"), 3.0], device=device, dtype=float_dtype),
                torch.tensor([float("nan"), 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.mode(nt, dim=1)
        reference = tuple(torch.stack([torch.mode(t, dim=0)[idx] for t in nt]) for idx in range(2))
        assert_close(output[0], reference[0], equal_nan=True)
        assert_close(output[1], reference[1])

    def test_nanmedian(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, float("nan"), 3.0], device=device, dtype=float_dtype),
                torch.tensor([float("nan"), 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.nanmedian(nt)
        reference = torch.nanmedian(torch.cat([t.reshape(-1) for t in nt]))
        assert_close(output, reference, equal_nan=True)

        nt_static = NT(
            [
                torch.tensor([[1.0, float("nan"), 3.0], [2.0, 4.0, float("nan")]], device=device, dtype=float_dtype),
                torch.tensor(
                    [[float("nan"), 7.0, 8.0], [0.0, float("nan"), 1.0], [6.0, 5.0, 4.0]],
                    device=device,
                    dtype=float_dtype,
                ),
            ]
        )
        output = torch.nanmedian(nt_static, dim=2)
        reference = tuple(
            NT([torch.nanmedian(t, dim=1)[i] for t in nt_static], **reference_options(nt_static)) for i in range(2)
        )
        assert_close(output[0], reference[0], equal_nan=True)
        assert_close(output[1], reference[1])

    def test_nanquantile(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, float("nan"), 3.0], device=device, dtype=float_dtype),
                torch.tensor([float("nan"), 5.0], device=device, dtype=float_dtype),
            ]
        )
        pair = _run_or_expect_unsupported(
            lambda: torch.nanquantile(nt, 0.5),
            lambda: torch.nanquantile(torch.cat([t.reshape(-1) for t in nt]), 0.5),
        )
        if pair is None:
            return
        output, reference = pair
        assert_close(output, reference, equal_nan=True)

    def test_order_statistics_static_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([[3.0, 1.0, 2.0], [5.0, 4.0, 6.0]], device=device, dtype=float_dtype),
                torch.tensor([[9.0, 7.0, 8.0], [0.0, 2.0, 1.0], [6.0, 5.0, 4.0]], device=device, dtype=float_dtype),
            ]
        )

        kthvalue_out = torch.kthvalue(nt, k=2, dim=2)
        kthvalue_ref = tuple(
            NT([torch.kthvalue(t, k=2, dim=1)[i] for t in nt], **reference_options(nt)) for i in range(2)
        )
        assert_close(kthvalue_out[0], kthvalue_ref[0])
        assert_close(kthvalue_out[1], kthvalue_ref[1])

        median_out = torch.median(nt, dim=2, keepdim=True)
        median_ref = tuple(
            NT([torch.median(t, dim=1, keepdim=True)[i] for t in nt], **reference_options(nt)) for i in range(2)
        )
        assert_close(median_out[0], median_ref[0])
        assert_close(median_out[1], median_ref[1])

        mode_out = torch.mode(nt, dim=2)
        mode_ref = tuple(NT([torch.mode(t, dim=1)[i] for t in nt], **reference_options(nt)) for i in range(2))
        assert_close(mode_out[0], mode_ref[0])
        assert_close(mode_out[1], mode_ref[1])

    def test_quantile(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, float("nan"), 3.0], device=device, dtype=float_dtype),
                torch.tensor([float("nan"), 5.0], device=device, dtype=float_dtype),
            ]
        )
        pair = _run_or_expect_unsupported(
            lambda: torch.quantile(nt, 0.5),
            lambda: torch.quantile(torch.cat([t.reshape(-1) for t in nt]), 0.5),
        )
        if pair is None:
            return
        output, reference = pair
        assert_close(output, reference, equal_nan=True)

        output = torch.quantile(nt, 0.5, keepdim=True)
        assert output.shape == (1, 1)


class TestRandomOps:

    def test_dropout_and_bernoulli(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.ones(4, device=device, dtype=float_dtype),
                torch.ones(2, device=device, dtype=float_dtype),
            ]
        )
        output = torch.dropout(nt, p=1.0, train=True)
        assert_close(output, torch.zeros_like(nt))

        output = torch.bernoulli(nt)
        assert_close(output, nt)

    def test_random_like_options(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.zeros(2, 3, device=device, dtype=float_dtype),
                torch.zeros(1, 3, device=device, dtype=float_dtype),
            ]
        )
        torch.manual_seed(1016)
        output = torch.rand_like(nt, dtype=torch.float64)
        assert output.dtype == torch.float64

        torch.manual_seed(1016)
        reference = NT([torch.rand_like(t, dtype=torch.float64) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        torch.manual_seed(1016)
        output = torch.randn_like(nt)
        torch.manual_seed(1016)
        reference = NT([torch.randn_like(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)


class TestReductionOps:

    @pytest.mark.parametrize(
        ("shapes", "ragged_dims", "dim", "element_dim", "operation", "keepdim"), _BOOLEAN_REDUCTION_CASES
    )
    def test_boolean_ragged_reduction_per_sample(
        self, device, shapes, ragged_dims, dim, element_dim, operation, keepdim
    ):
        elements = boolean_reduction_elements(shapes, operation, device)
        nested = NT(elements, ragged_dims=ragged_dims)
        function = getattr(torch, operation)

        output = (
            nested.any(dim=dim, keepdim=keepdim) if operation == "any" else torch.all(nested, dim=dim, keepdim=keepdim)
        )
        reference_parts = [function(element, dim=element_dim, keepdim=keepdim) for element in elements]
        reference = ragged_reduction_reference(reference_parts, ragged_dims, element_dim, keepdim)

        if isinstance(reference, NT):
            assert output.ragged_dims == reference.ragged_dims
            assert_close(output.element_sizes(), reference.element_sizes())
        assert_close(output, reference)

        if len(ragged_dims) > 1 and keepdim:
            broadcast = torch.logical_and(nested, output)
            broadcast_reference = NT(
                [torch.logical_and(element, part) for element, part in zip(elements, reference_parts)],
                ragged_dims=ragged_dims,
            )
            assert_close(broadcast, broadcast_reference)

    @pytest.mark.parametrize(
        ("shapes", "ragged_dims", "dim", "element_dim", "operation", "keepdim"), _BOOLEAN_GRAPH_CASES
    )
    def test_boolean_ragged_reduction_fake_tensor(self, shapes, ragged_dims, dim, element_dim, operation, keepdim):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")
        symbolic_shapes = pytest.importorskip("torch.fx.experimental.symbolic_shapes")
        nested = NT([torch.empty(shape, dtype=torch.bool) for shape in shapes], ragged_dims=ragged_dims)
        function = getattr(torch, operation)

        shape_env = symbolic_shapes.ShapeEnv(allow_dynamic_output_shape_ops=True)
        with fake_tensor_mod.FakeTensorMode(shape_env=shape_env) as mode:
            output = function(mode.from_tensor(nested), dim=dim, keepdim=keepdim)

        assert fake_tensor_mod.is_fake(output.values() if isinstance(output, NT) else output)
        reference_parts = [
            function(torch.empty(shape, dtype=torch.bool), dim=element_dim, keepdim=keepdim) for shape in shapes
        ]
        reference = ragged_reduction_reference(reference_parts, ragged_dims, element_dim, keepdim)
        assert output.shape == reference.shape
        if isinstance(reference, NT):
            assert output.ragged_dims == reference.ragged_dims
            assert output.element_sizes().shape == reference.element_sizes().shape

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize(
        ("shapes", "ragged_dims", "dim", "element_dim", "operation", "keepdim"), _BOOLEAN_GRAPH_CASES
    )
    def test_boolean_ragged_reduction_compiles_fullgraph(
        self, device, shapes, ragged_dims, dim, element_dim, operation, keepdim
    ):
        elements = boolean_reduction_elements(shapes, operation, device)
        nested = NT(elements, ragged_dims=ragged_dims)
        function = getattr(torch, operation)
        reducer = partial(function, dim=dim, keepdim=keepdim)
        reference_parts = [function(element, dim=element_dim, keepdim=keepdim) for element in elements]
        reference = ragged_reduction_reference(reference_parts, ragged_dims, element_dim, keepdim)

        if len(ragged_dims) > 1 and keepdim:

            def consume(structure, values):
                source = structure.packed_like(values)
                return torch.logical_and(source, reducer(source)).values()

            expected = NT(
                [torch.logical_and(element, part) for element, part in zip(elements, reference_parts)],
                ragged_dims=ragged_dims,
            ).values()
        elif isinstance(reference, NT):

            def consume(structure, values):
                return reducer(structure.packed_like(values)).values()

            expected = reference.values()
        else:

            def consume(structure, values):
                return reducer(structure.packed_like(values))

            expected = reference

        compiled = torch.compile(consume, backend="aot_eager", fullgraph=True, dynamic=True)

        assert_close(compiled(nested, nested.values()), expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_boolean_joint_axes_compiled(self):
        elements = boolean_reduction_elements(((2, 4, 2), (3, 2, 2)), "any")
        nested = NT(elements, ragged_dims=(0, 1))
        compiled = torch.compile(
            lambda structure, values: torch.any(structure.packed_like(values), dim=(1, 2)),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(nested, nested.values())
        reference = torch.stack([torch.any(element, dim=(0, 1)) for element in elements])
        assert_close(output, reference)

    def test_all_any_axes_ignores_padding(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.ones(2, 2, device=device, dtype=float_dtype),
                torch.ones(1, 2, device=device, dtype=float_dtype),
            ]
        )
        output = torch.all(nt, dim=(0, 1))
        assert_close(output, torch.tensor([True, True], device=device))
        output = torch.any(nt, dim=(0, 1))
        assert_close(output, torch.tensor([True, True], device=device))

    def test_all_ignores_padding(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.ones(3, device=device, dtype=float_dtype),
                torch.ones(1, device=device, dtype=float_dtype),
            ]
        )
        output = torch.all(nt)
        assert_close(output, torch.tensor(True, device=device))

    @pytest.mark.parametrize("op", [torch.amax, torch.amin])
    def test_extrema_keep_batch_axis(self, op):
        parts = [torch.randn(length, 3) for length in (3, 5)]
        output = op(NT(parts, batch_first=False), dim=(), keepdim=True)
        expected = torch.stack([op(part, dim=(), keepdim=True) for part in parts], dim=1)
        torch.testing.assert_close(output, expected)

    def test_amax_amin_aminmax_ignore_padding(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ],
            padding_value=100.0,
        )
        output = torch.amax(nt)
        assert_close(output, torch.tensor(3.0, device=device, dtype=float_dtype))
        output = torch.amax(nt, keepdim=True)
        assert output.shape == (1, 1)
        assert_close(output, torch.tensor(3.0, device=device, dtype=float_dtype).reshape(1, 1))

        output = torch.amin(nt)
        assert_close(output, torch.tensor(1.0, device=device, dtype=float_dtype))

        output = torch.amax(nt, dim=0)
        assert_close(output, torch.tensor([2.0, 3.0], device=device, dtype=float_dtype))
        output = torch.amin(nt, dim=0)
        assert_close(output, torch.tensor([1.0, 3.0], device=device, dtype=float_dtype))

        output = torch.aminmax(nt)
        assert_close(output[0], torch.tensor(1.0, device=device, dtype=float_dtype))
        assert_close(output[1], torch.tensor(3.0, device=device, dtype=float_dtype))

        output = torch.aminmax(nt, dim=0)
        assert_close(output[0], torch.tensor([1.0, 3.0], device=device, dtype=float_dtype))
        assert_close(output[1], torch.tensor([2.0, 3.0], device=device, dtype=float_dtype))

    def test_reduce_ragged_last_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(3, 7, device=device, dtype=float_dtype),
            ]
        )
        mean_reference = torch.stack([torch.mean(t, dim=-1) for t in nt])
        sum_reference = torch.stack([torch.sum(t, dim=-1) for t in nt])
        amax_reference = torch.stack([torch.amax(t, dim=-1) for t in nt])
        amin_reference = torch.stack([torch.amin(t, dim=-1) for t in nt])

        assert_close(torch.mean(nt, dim=-1), mean_reference)
        assert_close(torch.sum(nt, dim=-1), sum_reference)
        assert_close(torch.amax(nt, dim=-1), amax_reference)
        assert_close(torch.amin(nt, dim=-1), amin_reference)
        assert_close(torch.sum(nt, dim=-1, keepdim=True), sum_reference.unsqueeze(-1))

        nt = NT(
            [
                torch.randn(4, 3, device=device, dtype=float_dtype),
                torch.randn(7, 3, device=device, dtype=float_dtype),
            ]
        )
        reference = torch.stack([torch.sum(t, dim=0) for t in nt])
        assert_close(torch.sum(nt, dim=1), reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_sampled_sum_gradients(self, device, backend, float_dtype):
        lengths = (3, 5)
        template = NT([torch.empty(length, device=device, dtype=float_dtype) for length in lengths], ragged_dims=(0,))
        values = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)

        def reduce(structure, packed):
            source = structure.packed_like(packed).unsqueeze(-2).unsqueeze(-1).expand(-1, 2, -1, 3)
            return source.sum(dim=-2, keepdim=True)

        run = reduce if backend is None else torch.compile(reduce, backend=backend, fullgraph=True)
        output = run(template, values)
        expected = torch.stack([part.sum() for part in values.split(lengths)])[:, None, None, None].expand(-1, 2, 1, 3)
        probe = torch.randn_like(expected)
        assert output.shape == (2, 2, 1, 3)
        assert_close(output, expected)
        assert_close(torch.autograd.grad(output, values, probe), torch.autograd.grad(expected, values, probe))

    def test_reduce_strided_ragged_last_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 8, device=device, dtype=float_dtype),
                torch.randn(3, 11, device=device, dtype=float_dtype),
            ]
        )
        mask = NT(
            [
                torch.ones(1, 8, device=device, dtype=float_dtype),
                torch.ones(1, 11, device=device, dtype=float_dtype),
            ]
        )

        def reduce_frames(features, frame_mask):
            features = torch.flip(features, dims=(-1,))
            frame_mask = torch.flip(frame_mask, dims=(-1,))
            pooled = []
            for offset in range(3):
                pooled.append(features[..., offset::3].amax(dim=-1))
            for offset in range(3):
                frame = features[..., offset::3]
                valid = frame_mask[..., offset::3]
                pooled.append(frame.sum(dim=-1) / valid.sum(dim=-1).clamp_min(torch.finfo(frame.dtype).eps))
            return torch.cat(pooled, dim=-1)

        reference = torch.stack([reduce_frames(t, m) for t, m in zip(nt, mask)])
        assert_close(reduce_frames(nt, mask), reference)

    def test_reduce_static_dims_preserves_ragged(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 5, 6, device=device, dtype=float_dtype),
                torch.randn(4, 7, 6, device=device, dtype=float_dtype),
            ]
        )
        output = torch.sum(nt, dim=(1, 3))
        reference = NT([torch.sum(t, dim=(0, 2)) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.parametrize(
        ("dim", "element_dim"),
        [(1, 0), (-1, -1)],
        ids=("ragged", "static"),
    )
    def test_sum_values_and_vjp(self, device, float_dtype, dim, element_dim):
        leaves = [
            torch.randn(2, 3, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(4, 3, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        nt = NT(leaves)
        output = torch.sum(nt, dim=dim)
        reference_parts = [torch.sum(tensor, dim=element_dim) for tensor in references]
        reference = NT(reference_parts, **reference_options(nt)) if dim == -1 else torch.stack(reference_parts)
        assert_close(output, reference)

        output_values = output.values() if isinstance(output, NestedTensor) else output
        grads = torch.autograd.grad(output_values.square().sum(), leaves)
        ref_grads = torch.autograd.grad(sum(tensor.square().sum() for tensor in reference_parts), references)
        for grad, ref_grad in zip(grads, ref_grads):
            assert_close(grad, ref_grad)

    def test_any_ignores_padding(self, device, float_dtype):
        nt = NestedTensor(
            [torch.zeros(3, device=device, dtype=float_dtype), torch.zeros(1, device=device, dtype=float_dtype)],
            padding_value=1.0,
        )
        output = torch.any(nt)
        assert_close(output, torch.tensor(False, device=device))

    def test_logsumexp(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.logsumexp(nt, dim=1)
        reference = torch.stack([torch.logsumexp(t, dim=0) for t in nt])
        assert_close(output, reference)

    def test_mean_axes_integer_parity_error(self, device):
        nt = NestedTensor(
            [
                torch.arange(24, device=device, dtype=torch.long).reshape(2, 3, 4),
                torch.arange(24, 48, device=device, dtype=torch.long).reshape(2, 3, 4),
            ]
        )
        with pytest.raises(RuntimeError, match="could not infer output dtype"):
            torch.mean(nt, dim=(1, 2))

    def test_nanmean_and_nansum(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, float("nan"), 3.0], device=device, dtype=float_dtype),
                torch.tensor([float("nan")], device=device, dtype=float_dtype),
            ]
        )
        output = torch.nansum(nt)
        assert_close(output, torch.tensor(4.0, device=device, dtype=float_dtype))

        output = torch.nanmean(nt)
        assert_close(output, torch.tensor(2.0, device=device, dtype=float_dtype), equal_nan=True)
        output = torch.nanmean(nt, keepdim=True)
        assert output.shape == (1, 1)
        assert_close(output, torch.tensor(2.0, device=device, dtype=float_dtype).reshape(1, 1), equal_nan=True)

        output = torch.nansum(nt, dim=0)
        reference = torch.stack([torch.nansum(t) for t in nt])
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("name", ["nanmean", "nansum"])
    def test_nan_joint_gradients(self, device, name):
        parts = [
            torch.tensor(
                [
                    [[float("nan"), 1, float("nan")], [1, 2, float("nan")]],
                    [[float("nan"), float("inf"), float("nan")], [3, float("nan"), float("nan")]],
                ],
                device=device,
                dtype=torch.float64,
                requires_grad=True,
            ),
            torch.tensor(
                [
                    [[float("nan"), 2, float("nan")]],
                    [[float("nan"), 4, float("nan")]],
                    [[float("nan"), 6, float("nan")]],
                ],
                device=device,
                dtype=torch.float64,
                requires_grad=True,
            ),
        ]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(0, 1))

        def consume(template, values):
            return getattr(template.packed_like(values), name)(dim=1).values()

        compiled = torch.compile(consume, backend="aot_eager", fullgraph=True, dynamic=True)
        actual = compiled(source, source.values())
        gradients = torch.autograd.grad(actual.sum(), parts)
        expected = torch.cat([getattr(part, name)(dim=0) for part in references])
        torch.testing.assert_close(actual, expected, equal_nan=True)
        wanted = torch.autograd.grad(expected.sum(), references)
        for gradient, reference in zip(gradients, wanted):
            torch.testing.assert_close(gradient, reference, equal_nan=True)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_prod_ignores_padding(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([2.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([2.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.prod(nt)
        assert_close(output, torch.tensor(8.0, device=device, dtype=float_dtype))
        values = torch.tensor([0, 2, 3, 0, 0], device=device, dtype=float_dtype, requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        template = NT([values[:3].detach(), values[3:].detach()], ragged_dims=(0,), padding_value=100)
        compiled = torch.compile(
            lambda structure, packed: structure.packed_like(packed).prod(dim=1),
            backend="aot_eager",
            fullgraph=True,
        )
        actual = compiled(template, values)
        expected = torch.stack([reference_values[:3].prod(), reference_values[3:].prod()])
        assert_close(actual, expected)
        assert_close(
            torch.autograd.grad(actual.sum(), values)[0], torch.autograd.grad(expected.sum(), reference_values)[0]
        )

    @pytest.mark.parametrize("operation", [torch.var, torch.std, torch.var_mean, torch.std_mean])
    def test_unbiased_overloads(self, device, operation):
        parts = [torch.arange(n, dtype=torch.float32, device=device) for n in (2, 3)]
        source = NT(parts)
        torch.testing.assert_close(operation(source, False), operation(torch.cat(parts), correction=0))
        expected = operation(source, dim=-1, correction=0, keepdim=True)
        torch.testing.assert_close(operation(source, -1, False, True), expected)
        torch.testing.assert_close(operation(source, dim=-1, unbiased=False, keepdim=True), expected)

    def test_var_std_var_mean(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.var(nt, correction=1)
        assert_close(output, torch.tensor(2.5, device=device, dtype=float_dtype))
        output = torch.var(nt, correction=1, keepdim=True)
        assert output.shape == (1, 1)
        assert_close(output, torch.tensor(2.5, device=device, dtype=float_dtype).reshape(1, 1))

        output = torch.var(nt, dim=0, correction=1)
        reference = torch.stack([torch.var(t, correction=1) for t in nt])
        assert_close(output, reference)

        output = torch.std(nt, dim=0, correction=1)
        reference = torch.stack([torch.std(t, correction=1) for t in nt])
        assert_close(output, reference)

        output = torch.var_mean(nt, dim=0, correction=1)
        var_reference = torch.stack([torch.var(t, correction=1) for t in nt])
        mean_reference = torch.stack([torch.mean(t) for t in nt])
        assert_close(output[0], var_reference)
        assert_close(output[1], mean_reference)

        output = torch.var_mean(nt, correction=1)
        assert_close(output[0], torch.tensor(2.5, device=device, dtype=float_dtype))
        assert_close(output[1], torch.tensor(3.0, device=device, dtype=float_dtype))

    def test_static_axes_multi_ragged(self, device, float_dtype):
        parts = [
            torch.randn(2, 2, 4, device=device, dtype=float_dtype),
            torch.randn(3, 3, 4, device=device, dtype=float_dtype),
        ]
        nt = NT(parts)

        argmax = torch.argmax(nt, dim=-1)
        count = torch.count_nonzero(nt, dim=-1)
        assert_close(argmax, NT([torch.argmax(t, dim=-1) for t in parts], **reference_options(nt)))
        assert_close(count, NT([torch.count_nonzero(t, dim=-1) for t in parts], **reference_options(nt)))

        norm = torch.linalg.vector_norm(nt, dim=-1, keepdim=True)
        linalg_norm = torch.linalg.norm(nt, dim=-1, keepdim=True)
        norm_reference = NT([torch.linalg.vector_norm(t, dim=-1, keepdim=True) for t in parts], **reference_options(nt))
        assert_close(norm, norm_reference)
        assert_close(linalg_norm, norm_reference)

        variance, mean = torch.var_mean(nt, dim=-1, correction=0, keepdim=True)
        variance_reference = NT(
            [torch.var(t, dim=-1, correction=0, keepdim=True) for t in parts],
            **reference_options(nt),
        )
        mean_reference = NT([torch.mean(t, dim=-1, keepdim=True) for t in parts], **reference_options(nt))
        assert_close(variance, variance_reference)
        assert_close(mean, mean_reference)

    @pytest.mark.parametrize("operation", [torch.sum, torch.mean, torch.amax, torch.amin])
    @pytest.mark.parametrize(("dim", "element_dim"), [(1, 0), (2, 1)])
    def test_multi_ragged_keepdim_broadcasts_back(self, device, float_dtype, operation, dim, element_dim):
        elements = [
            torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            torch.randn(4, 2, 4, device=device, dtype=float_dtype),
        ]
        nested = NT(elements, ragged_dims=(0, 1))

        reduced = operation(nested, dim=dim, keepdim=True)
        output = nested + reduced
        reduced_references = [operation(element, dim=element_dim, keepdim=True) for element in elements]
        references = [element + reduced for element, reduced in zip(elements, reduced_references)]

        assert [element.shape for element in reduced] == [element.shape for element in reduced_references]
        assert output.ragged_dims == (0, 1)
        for actual, expected in zip(output, references):
            assert_close(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize(("dim", "element_dim"), [(1, 0), (2, 1)])
    @pytest.mark.parametrize("operation", [torch.sum, torch.amax, torch.amin, torch.mean])
    def test_keepdim_broadcast_compiled(self, dim, element_dim, operation):
        if dim == 1:

            def consume(structure, values):
                source = structure.packed_like(values)
                return (source + operation(source, dim=1, keepdim=True)).values()

        else:

            def consume(structure, values):
                source = structure.packed_like(values)
                return (source + operation(source, dim=2, keepdim=True)).values()

        compiled = torch.compile(consume, backend="aot_eager", fullgraph=True, dynamic=True)
        for shapes in (((2, 3, 4), (4, 2, 4)), ((3, 2, 4), (1, 5, 4))):
            elements = [torch.randn(shape) for shape in shapes]
            nested = NT(elements, ragged_dims=(0, 1))
            expected = NT(
                [element + operation(element, dim=element_dim, keepdim=True) for element in elements],
                ragged_dims=(0, 1),
            )

            assert_close(compiled(nested, nested.values()), expected.values())

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("dim", [(1, 2), (1, 3)])
    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.mean, torch.var, torch.std])
    def test_joint_axes_fullgraph_gradients(self, device, dim, keepdim, operation):
        scale = -1 if operation is torch.amin else 1
        elements = [
            torch.tensor([[[5, 2], [5, 1]], [[5, 2], [0, 0]]], device=device, dtype=torch.float64)
            .mul_(scale)
            .requires_grad_(),
            torch.tensor([[[5, 3]], [[5, 1]], [[0, 3]]], device=device, dtype=torch.float64)
            .mul_(scale)
            .requires_grad_(),
        ]
        references = [element.detach().clone().requires_grad_() for element in elements]
        nested = NT(elements, ragged_dims=(0, 1), padding_value=100)

        def consume(template, values):
            return operation(template.packed_like(values), dim=dim, keepdim=keepdim)

        compiled = torch.compile(consume, backend="aot_eager", fullgraph=True, dynamic=True)
        output = compiled(nested, nested.values())
        values = output.values() if isinstance(output, NestedTensor) else output
        gradients = torch.autograd.grad(values.sum(), elements)
        element_dims = tuple(axis - 1 for axis in dim)
        expected_parts = [operation(element, dim=element_dims, keepdim=keepdim) for element in references]
        if dim == (1, 2):
            expected = torch.stack(expected_parts)
        else:
            expected = NT(expected_parts, ragged_dims=(1,) if keepdim else (0,), padding_value=100)
        assert_close(output, expected)
        wanted = torch.autograd.grad(sum(part.sum() for part in expected_parts), references)
        for gradient, reference in zip(gradients, wanted):
            assert_close(gradient, reference)

    def test_joint_statistics_gradients(self, device, float_dtype):
        leaves = [
            torch.randn(2, 3, 4, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(4, 2, 4, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        nt = NT(leaves)

        variance, mean = torch.var_mean(nt, dim=-1, correction=0)
        norm = torch.linalg.vector_norm(nt, dim=-1)
        ref_pairs = [torch.var_mean(t, dim=-1, correction=0) for t in references]
        ref_norms = [torch.linalg.vector_norm(t, dim=-1) for t in references]
        assert_close(variance, NT([pair[0] for pair in ref_pairs], **reference_options(nt)))
        assert_close(mean, NT([pair[1] for pair in ref_pairs], **reference_options(nt)))
        assert_close(norm, NT(ref_norms, **reference_options(nt)))

        weights = [torch.randn_like(t) for t in variance]
        loss = sum((value * weight).sum() for value, weight in zip(variance, weights))
        loss = loss + mean.values().square().sum() + norm.values().square().sum()
        ref_loss = sum((pair[0] * weight).sum() for pair, weight in zip(ref_pairs, weights))
        ref_loss = ref_loss + sum(pair[1].square().sum() for pair in ref_pairs)
        ref_loss = ref_loss + sum(value.square().sum() for value in ref_norms)
        grads = torch.autograd.grad(loss, leaves)
        ref_grads = torch.autograd.grad(ref_loss, references)
        for grad, ref_grad in zip(grads, ref_grads):
            assert_close(grad, ref_grad)

    def test_negative_norm_default_axis(self, device, float_dtype):
        leaves = [
            (torch.rand(2, 3, device=device, dtype=float_dtype) + 0.5).requires_grad_(),
            (torch.rand(4, 2, device=device, dtype=float_dtype) + 0.5).requires_grad_(),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        nt = NT(leaves)

        output = torch.linalg.vector_norm(nt, ord=-1)
        reference = [torch.linalg.vector_norm(tensor, ord=-1) for tensor in references]
        assert_close(output, NT(reference, **reference_options(nt)))

        grads = torch.autograd.grad(output.values().square().sum(), leaves)
        ref_grads = torch.autograd.grad(sum(tensor.square() for tensor in reference), references)
        for grad, ref_grad in zip(grads, ref_grads):
            assert_close(grad, ref_grad)

    def test_multi_ragged_static_axes_reductions(self, device, float_dtype):
        parts = [
            torch.randn(2, 2, 3, 4, device=device, dtype=float_dtype),
            torch.randn(3, 3, 3, 4, device=device, dtype=float_dtype),
        ]
        nt = NT(parts)
        count = torch.count_nonzero(nt, dim=(-2, -1))
        variance, mean = torch.var_mean(nt, dim=(-2, -1), correction=0)
        assert_close(count, NT([torch.count_nonzero(t, dim=(-2, -1)) for t in parts], **reference_options(nt)))
        assert_close(
            variance,
            NT([torch.var(t, dim=(-2, -1), correction=0) for t in parts], **reference_options(nt)),
        )
        assert_close(mean, NT([torch.mean(t, dim=(-2, -1)) for t in parts], **reference_options(nt)))

    def test_count_nonzero_mixed_axes(self, device, float_dtype):
        parts = [
            torch.randn(2, 3, 4, device=device, dtype=float_dtype),
            torch.randn(5, 3, 4, device=device, dtype=float_dtype),
        ]
        nt = NT(parts)
        for dims in ((1, 2), (1, 3)):
            output = torch.count_nonzero(nt, dim=dims)
            element_dims = tuple(dim - 1 for dim in dims)
            reference = torch.stack([torch.count_nonzero(t, dim=element_dims) for t in parts])
            assert_close(output, reference)

        nt = NT(parts, batch_first=False)
        count = torch.count_nonzero(nt, dim=(0, 3))
        count_reference = torch.stack([torch.count_nonzero(t, dim=(0, 2)) for t in parts])
        assert_close(count, count_reference)

        summed = torch.sum(nt, dim=(0, 3))
        sum_reference = torch.stack([torch.sum(t, dim=(0, 2)) for t in parts])
        assert_close(summed, sum_reference)

    def test_matrix_norm_after_ragged(self, device, float_dtype):
        parts = [
            torch.randn(2, 2, 3, 4, device=device, dtype=float_dtype),
            torch.randn(3, 3, 3, 4, device=device, dtype=float_dtype),
        ]
        nt = NT(parts)
        for keepdim in (False, True):
            output = torch.linalg.norm(nt, dim=(-2, -1), keepdim=keepdim)
            reference = NT(
                [torch.linalg.norm(t, dim=(-2, -1), keepdim=keepdim) for t in parts],
                **reference_options(nt),
            )
            assert_close(output, reference)

    @pytest.mark.parametrize(
        ("shapes", "logical_dim", "element_dim"),
        [
            (((4, 3), (2, 3)), 0, 0),
            (((3, 4), (3, 2)), 2, 1),
        ],
        ids=("leading-ragged", "non-leading-ragged"),
    )
    def test_segment_reductions_respect_batch_second(
        self,
        device,
        float_dtype,
        shapes,
        logical_dim,
        element_dim,
    ):
        parts = [torch.randn(shape, device=device, dtype=float_dtype) for shape in shapes]
        nt = NT(parts, batch_first=False)

        for keepdim in (False, True):
            for op in (torch.argmax, torch.argmin):
                output = op(nt, dim=logical_dim, keepdim=keepdim)
                reference = torch.stack([op(t, dim=element_dim, keepdim=keepdim) for t in parts])
                if keepdim or element_dim != 0:
                    reference = reference.movedim(0, 1)
                assert_close(output, reference)

            norm = torch.linalg.vector_norm(nt, dim=logical_dim, keepdim=keepdim)
            norm_reference = NT(
                [torch.linalg.vector_norm(t, dim=element_dim, keepdim=keepdim) for t in parts],
                **reference_options(nt),
            )
            assert norm.shape == norm_reference.shape
            assert_close(norm, norm_reference)

        count = torch.count_nonzero(nt, dim=logical_dim)
        count_reference = torch.stack([torch.count_nonzero(t, dim=element_dim) for t in parts])
        if element_dim != 0:
            count_reference = count_reference.movedim(0, 1)
        assert_close(count, count_reference)


class TestRot90:

    def test_rot90_translates_dims_rejects_batch(self, device, float_dtype):
        nt = NT(
            [
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=float_dtype),
                torch.tensor([[5.0, 6.0]], device=device, dtype=float_dtype),
            ],
            padding_value=123.0,
        )

        output = torch.rot90(nt, k=1, dims=(1, 2))
        reference = NT([torch.rot90(t, k=1, dims=(0, 1)) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        with pytest.raises(ValueError):
            torch.rot90(nt)

    @pytest.mark.parametrize(
        ("k", "expected_shapes"),
        [
            pytest.param(1, ((2, 5, 3), (4, 5, 3)), id="k1_swaps_plane"),
            pytest.param(2, ((2, 3, 5), (4, 3, 5)), id="k2_preserves_plane"),
        ],
    )
    def test_static_rotation_shape(self, device, float_dtype, k, expected_shapes):
        nt = NT(
            [
                torch.randn(2, 3, 5, device=device, dtype=float_dtype),
                torch.randn(4, 3, 5, device=device, dtype=float_dtype),
            ]
        )

        output = torch.rot90(nt, k=k, dims=(2, 3))
        reference = NT([torch.rot90(t, k=k, dims=(1, 2)) for t in nt], **reference_options(nt))
        assert_close(output, reference)
        assert tuple(tuple(element.shape) for element in output) == expected_shapes

    def test_rot90_values_and_vjp(self, device, float_dtype):
        leaves = [
            torch.randn(2, 1, 3, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(3, 1, 3, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        output = torch.rot90(NT(leaves), 1, (2, 3))
        expected = [torch.rot90(reference, 1, (1, 2)) for reference in references]
        weights = [torch.randn_like(element) for element in expected]
        actual_loss = sum((element * weight).sum() for element, weight in zip(output, weights))
        expected_loss = sum((element * weight).sum() for element, weight in zip(expected, weights))

        actual_gradients = torch.autograd.grad(actual_loss, leaves)
        expected_gradients = torch.autograd.grad(expected_loss, references)
        for actual, reference in zip(output, expected):
            assert_close(actual, reference)
        for actual, reference in zip(actual_gradients, expected_gradients):
            assert_close(actual, reference)


class TestPackedCoordinateTransforms:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        ("operation", "shapes", "ragged_dims"),
        [
            ("roll", ((2, 4, 3), (3, 2, 3)), (1, 0)),
            ("roll_flat", ((2, 3), (2, 5)), (1,)),
            ("rot90", ((2, 3), (2, 5)), (1,)),
            ("diag_vector", ((0,), (4,)), (0,)),
            ("diag_matrix", ((2, 3), (4, 3)), (0,)),
            ("diagflat", ((2, 3), (2, 5)), (1,)),
        ],
    )
    def test_fullgraph_values_and_vjp(self, device, operation, shapes, ragged_dims):
        leaves = [torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        source = NT(leaves, ragged_dims=ragged_dims, batch_first=False)
        if operation == "roll":
            call = partial(torch.roll, shifts=(2, -1), dims=(0, 2))
            native = partial(torch.roll, shifts=(2, -1), dims=(0, 1))
        elif operation == "roll_flat":
            call = native = partial(torch.roll, shifts=3)
        elif operation == "rot90":
            call = partial(torch.rot90, k=1, dims=(0, 2))
            native = partial(torch.rot90, k=1, dims=(0, 1))
        elif operation == "diagflat":
            call = native = partial(torch.diagflat, offset=-1)
        else:
            call = native = partial(torch.diag, diagonal=-1)

        compiled = torch.compile(call, backend="aot_eager", fullgraph=True, dynamic=True)
        output = compiled(source).unbind(1)
        expected = [native(value) for value in references]
        weights = [torch.randn_like(value) for value in expected]
        for actual, reference in zip(output, expected):
            torch.testing.assert_close(actual, reference)
        actual_loss = sum((value * weight).sum() for value, weight in zip(output, weights))
        expected_loss = sum((value * weight).sum() for value, weight in zip(expected, weights))
        gradients = torch.autograd.grad(actual_loss, leaves)
        reference_gradients = torch.autograd.grad(expected_loss, references)
        for actual, reference in zip(gradients, reference_gradients):
            torch.testing.assert_close(actual, reference)


class TestSearchsorted:

    def test_bucketize(self, device, float_dtype):
        boundaries = torch.tensor([1.0, 3.0, 5.0], device=device, dtype=float_dtype)
        a = torch.tensor([0.5, 2.0, 4.0, 6.0], device=device, dtype=float_dtype)
        b = torch.tensor([1.5, 3.5], device=device, dtype=float_dtype)
        nt = NT([a, b])
        result = torch.bucketize(nt, boundaries)
        assert_close(result[0], torch.bucketize(a, boundaries))
        assert_close(result[1], torch.bucketize(b, boundaries))

    def test_searchsorted_both_nested(self, device, float_dtype):
        sorted_a = torch.tensor([1.0, 3.0, 5.0], device=device, dtype=float_dtype)
        sorted_b = torch.tensor([2.0, 4.0, 6.0, 8.0], device=device, dtype=float_dtype)
        vals_a = torch.tensor([2.0, 4.0], device=device, dtype=float_dtype)
        vals_b = torch.tensor([3.0, 7.0], device=device, dtype=float_dtype)
        nt_sorted = NT([sorted_a, sorted_b])
        nt_vals = NT([vals_a, vals_b])
        result = torch.searchsorted(nt_sorted, nt_vals)
        assert_close(result[0], torch.searchsorted(sorted_a, vals_a))
        assert_close(result[1], torch.searchsorted(sorted_b, vals_b))

    def test_searchsorted_mismatched_batch_lengths_raises(self, device, float_dtype):
        sorted_a = torch.tensor([1.0, 3.0, 5.0], device=device, dtype=float_dtype)
        vals_a = torch.tensor([2.0, 4.0], device=device, dtype=float_dtype)
        nt_sorted = NT([sorted_a, sorted_a])
        nt_vals = NT([vals_a])
        with pytest.raises(ValueError, match="searchsorted: NestedTensor batch length mismatch"):
            torch.searchsorted(nt_sorted, nt_vals)

    def test_sorter_requires_nested_boundaries(self, device, float_dtype):
        boundaries = torch.tensor([1.0, 3.0, 5.0], device=device, dtype=float_dtype)
        vals_a = torch.tensor([2.0, 4.0], device=device, dtype=float_dtype)
        nt_vals = NT([vals_a])
        nt_sorter = NT([torch.tensor([0, 1, 2], device=device, dtype=torch.long)])
        with pytest.raises(TypeError, match="NestedTensor sorter requires sorted_sequence"):
            torch.searchsorted(boundaries, nt_vals, sorter=nt_sorter)

    def test_nested_sorter_nested_sorted_sequence(self, device, float_dtype):
        sorted_a = torch.tensor([1.0, 3.0, 5.0], device=device, dtype=float_dtype)
        sorted_b = torch.tensor([2.0, 4.0, 6.0], device=device, dtype=float_dtype)
        sorter_a = torch.tensor([0, 1, 2], device=device, dtype=torch.long)
        sorter_b = torch.tensor([0, 1, 2], device=device, dtype=torch.long)
        nt_sorted = NT([sorted_a, sorted_b])
        nt_sorter = NT([sorter_a, sorter_b])
        result = torch.searchsorted(nt_sorted, float(3.5), sorter=nt_sorter)
        reference = NT(
            [
                torch.searchsorted(sorted_a, float(3.5), sorter=sorter_a),
                torch.searchsorted(sorted_b, float(3.5), sorter=sorter_b),
            ],
            **reference_options(nt_sorted),
        )
        assert_close(result, reference)

    def test_searchsorted_shared_boundaries(self, device, float_dtype):
        boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0], device=device, dtype=float_dtype)
        vals_a = torch.tensor([2.0, 4.0, 6.0], device=device, dtype=float_dtype)
        vals_b = torch.tensor([0.5, 8.0], device=device, dtype=float_dtype)
        nt_vals = NT([vals_a, vals_b])
        result = torch.searchsorted(boundaries, nt_vals)
        assert_close(result[0], torch.searchsorted(boundaries, vals_a))
        assert_close(result[1], torch.searchsorted(boundaries, vals_b))


class TestSelection:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("name", ["min", "max"])
    @pytest.mark.parametrize("interface", ["function", "method"])
    @pytest.mark.parametrize("backend", ["eager", "aot_eager"])
    @pytest.mark.parametrize("reduction", ["global", "ragged", "static", "static_keepdim"])
    def test_extrema_dispatch_gradients(self, device, name, interface, backend, reduction):
        operation = getattr(torch if interface == "function" else torch.Tensor, name)
        dimension = 1 if reduction == "ragged" else -1

        def reduce(value):
            if reduction == "global":
                return operation(value)
            return operation(value, dim=dimension, keepdim=reduction == "static_keepdim")

        run = reduce if backend == "eager" else torch.compile(reduce, backend=backend, fullgraph=True, dynamic=True)
        for lengths in ((2, 4), (3, 5)):
            parts = [
                torch.arange(n * 3, device=device, dtype=torch.float64).reshape(n, 1, 3).remainder(2).requires_grad_()
                for n in lengths
            ]
            nested = NT(parts, ragged_dims=(0,))
            dense_operation = getattr(torch, name)
            keepdim = reduction == "static_keepdim"
            axis = 0 if reduction == "ragged" else -1
            if reduction == "global":
                expected = dense_operation(torch.cat([part.detach() for part in parts]))
            else:
                pairs = [dense_operation(part.detach(), dim=axis, keepdim=keepdim) for part in parts]
                combine = torch.stack if reduction == "ragged" else torch.cat
                expected = combine([pair.values for pair in pairs])
                expected_indices = combine([pair.indices for pair in pairs])

            result = run(nested)
            if reduction == "global":
                values = result
            else:
                values = result.values.values() if isinstance(result.values, NestedTensor) else result.values
                indices = result.indices.values() if isinstance(result.indices, NestedTensor) else result.indices
                torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
            torch.testing.assert_close(values, expected, rtol=0, atol=0)
            weights = torch.arange(1, 2 * values.numel() + 1, device=device, dtype=torch.float64)
            weights = weights.reshape(*values.shape, 2)[..., 0]
            gradients = torch.autograd.grad(values, parts, weights)

            if reduction == "global":
                count = sum((part == expected).sum() for part in parts)
                expected_gradients = [(part == expected).to(part.dtype) * weights / count for part in parts]
            else:
                element_weights = weights.unbind(0) if reduction == "ragged" else weights.split(lengths)
                expected_gradients = [
                    torch.zeros_like(part).scatter(
                        axis,
                        pair.indices if keepdim else pair.indices.unsqueeze(axis),
                        weight if keepdim else weight.unsqueeze(axis),
                    )
                    for part, pair, weight in zip(parts, pairs, element_weights)
                ]
            for actual, wanted in zip(gradients, expected_gradients):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_argmax_and_argmin_default_dim(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1, 5, 3], device=device, dtype=float_dtype),
                torch.tensor([4, 2], device=device, dtype=float_dtype),
            ]
        )
        output = torch.compile(torch.argmax, backend="aot_eager", fullgraph=True)(nt)
        reference = torch.tensor([1, 0], device=device)
        assert_close(output, reference)
        output = torch.compile(torch.argmin, backend="aot_eager", fullgraph=True)(nt)
        reference = torch.tensor([0, 1], device=device)
        assert_close(output, reference)

    def test_argmax_and_argmin_dim(self, device, float_dtype):
        a = torch.tensor([[1, 5, 3], [2, 0, 4]], device=device, dtype=float_dtype)
        b = torch.tensor([[9, 1, 2], [3, 7, 6], [4, 0, 8]], device=device, dtype=float_dtype)
        nt = NestedTensor([a, b])

        argmax_last = torch.argmax(nt, dim=2)
        argmax_last_ref = NestedTensor([torch.argmax(a, dim=1), torch.argmax(b, dim=1)], **reference_options(nt))
        assert_close(argmax_last, argmax_last_ref)

        argmin_ragged = torch.argmin(nt, dim=1)
        argmin_ragged_ref = torch.stack([torch.argmin(a, dim=0), torch.argmin(b, dim=0)])
        assert_close(argmin_ragged, argmin_ragged_ref)

    def test_max_and_min_dim(self, device, float_dtype):
        a = torch.tensor([[1, 5, 3], [2, 0, 4]], device=device, dtype=float_dtype)
        b = torch.tensor([[9, 1, 2], [3, 7, 6], [4, 0, 8]], device=device, dtype=float_dtype)
        nt = NestedTensor([a, b])

        max_last = torch.max(nt, dim=2)
        max_last_ref_vals = NestedTensor(
            [torch.max(a, dim=1).values, torch.max(b, dim=1).values], **reference_options(nt)
        )
        max_last_ref_idxs = NestedTensor(
            [torch.max(a, dim=1).indices, torch.max(b, dim=1).indices], **reference_options(nt)
        )
        assert_close(max_last.values, max_last_ref_vals)
        assert_close(max_last.indices, max_last_ref_idxs)

        min_ragged = torch.min(nt, dim=1)
        min_ragged_ref_vals = torch.stack([torch.min(a, dim=0).values, torch.min(b, dim=0).values])
        min_ragged_ref_idxs = torch.stack([torch.min(a, dim=0).indices, torch.min(b, dim=0).indices])
        assert_close(min_ragged.values, min_ragged_ref_vals)
        assert_close(min_ragged.indices, min_ragged_ref_idxs)

    @pytest.mark.parametrize(
        ("nested_op", "element_op"),
        [
            (lambda value: torch.amax(value, dim=-1), lambda value: torch.amax(value, dim=-1)),
            (lambda value: torch.max(value, dim=-1).values, lambda value: torch.max(value, dim=-1).values),
            (lambda value: torch.topk(value, 2, dim=-1).values, lambda value: torch.topk(value, 2, dim=-1).values),
        ],
        ids=("amax", "max", "topk"),
    )
    def test_extrema_values_and_vjp(self, device, float_dtype, nested_op, element_op):
        leaves = [
            torch.randn(2, 4, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(3, 4, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        output = nested_op(NT(leaves))
        expected = [element_op(reference) for reference in references]
        weights = [torch.randn_like(element) for element in expected]

        actual_loss = sum((element * weight).sum() for element, weight in zip(output, weights))
        expected_loss = sum((element * weight).sum() for element, weight in zip(expected, weights))
        actual_gradients = torch.autograd.grad(actual_loss, leaves)
        expected_gradients = torch.autograd.grad(expected_loss, references)

        for actual, reference in zip(output, expected):
            assert_close(actual, reference)
        for actual, reference in zip(actual_gradients, expected_gradients):
            assert_close(actual, reference)

    def test_nonleading_ragged_topk_max_min(self, device, float_dtype):
        leaves = [
            torch.randn(2, 3, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(2, 5, device=device, dtype=float_dtype, requires_grad=True),
        ]
        nt = NT(leaves)
        output = torch.topk(nt, 2, dim=2)
        references = [torch.topk(t, 2, dim=1) for t in leaves]
        assert_close(output.values, NT([reference.values for reference in references], **reference_options(nt)))
        assert_close(output.indices, NT([reference.indices for reference in references], **reference_options(nt)))
        torch.autograd.grad(output.values.values().sum(), leaves, retain_graph=True)

        for op in (torch.max, torch.min):
            output = op(nt, dim=1)
            references = [op(t, dim=0) for t in leaves]
            assert_close(output.values, NT([reference.values for reference in references], **reference_options(nt)))
            assert_close(output.indices, NT([reference.indices for reference in references], **reference_options(nt)))
            assert torch.isfinite(output.values.values()).all()
            torch.autograd.grad(output.values.values().sum(), leaves, retain_graph=True)

    @pytest.mark.parametrize("name", ["argmax", "argmin", "max", "min"])
    def test_empty_ragged_extrema_axis_raises(self, device, float_dtype, name):
        nt = NT(
            [
                torch.empty(0, 3, device=device, dtype=float_dtype),
                torch.randn(2, 3, device=device, dtype=float_dtype),
            ]
        )
        with pytest.raises(IndexError, match="non-zero size"):
            getattr(torch, name)(nt, dim=1)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("name", ["max", "min"])
    def test_tie_gradient_indices(self, device, float_dtype, name):
        high = 2.0 if name == "max" else -2.0
        leaves = [
            torch.tensor([high, high, 0.0], device=device, dtype=float_dtype, requires_grad=True),
            torch.tensor([high, high], device=device, dtype=float_dtype, requires_grad=True),
        ]
        nt = NT(leaves)

        def consume(template, values):
            return getattr(template.packed_like(values), name)(dim=1)

        output = torch.compile(consume, backend="aot_eager", fullgraph=True)(nt, nt.values())
        assert_close(output.indices, torch.zeros(2, device=device, dtype=torch.long))
        loss = output.values.values().sum() if isinstance(output.values, NestedTensor) else output.values.sum()
        grads = torch.autograd.grad(loss, leaves)
        assert_close(grads[0], torch.tensor([1.0, 0.0, 0.0], device=device, dtype=float_dtype))
        assert_close(grads[1], torch.tensor([1.0, 0.0], device=device, dtype=float_dtype))

    @pytest.mark.parametrize("operation", [torch.sort, torch.argsort, torch.topk])
    def test_vector_order(self, device, float_dtype, operation):
        parts = [torch.tensor(v, device=device, dtype=float_dtype) for v in ([1, 3, 2], [4, 0])]
        source = NT(parts)
        kwargs = {"k": 2, "dim": 1} if operation is torch.topk else {"dim": 1} if operation is torch.sort else {}
        actual = operation(source, **kwargs)
        native_kwargs = {**kwargs, "dim": 0} if "dim" in kwargs else kwargs
        expected = [operation(part, **native_kwargs) for part in parts]
        if operation is torch.argsort:
            assert_close(actual, NT(expected))
        else:
            assert_close(actual.values, NT([part.values for part in expected]))
            assert_close(actual.indices, NT([part.indices for part in expected]))

    def test_sort_argsort_parity(self, device, float_dtype):
        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 0, 5)]
        nested = NT(elements, ragged_dims=(0,))

        result = torch.sort(nested, dim=1)
        expected = [torch.sort(element, dim=0) for element in elements]

        assert_close(result.values, NT([item.values for item in expected], ragged_dims=(0,)))
        assert_close(result.indices, NT([item.indices for item in expected], ragged_dims=(0,)))
        assert_close(torch.argsort(nested, dim=1), result.indices)

    def test_topk_indices_errors_dense(self, device, float_dtype):
        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 5, 4)]
        nested = NT(elements, ragged_dims=(0,))

        result = torch.topk(nested, 2, dim=1, largest=False)
        expected = [torch.topk(element, 2, dim=0, largest=False) for element in elements]

        assert_close(result.values, NT([item.values for item in expected], ragged_dims=(0,)))
        assert_close(result.indices, NT([item.indices for item in expected], ragged_dims=(0,)))
        with pytest.raises(RuntimeError):
            torch.topk(nested, 4, dim=1)

    def test_sort_nonleading_declared_ragged_dim(self, device, float_dtype):
        elements = [torch.randn(2, n, 3, device=device, dtype=float_dtype) for n in (3, 5)]
        nested = NT(elements, ragged_dims=(1,))

        result = torch.sort(nested, dim=2)

        assert result.values.ragged_dims == (1,)
        assert_close(result.values, NT([torch.sort(element, dim=1).values for element in elements], ragged_dims=(1,)))
        assert_close(
            result.indices,
            NT([torch.sort(element, dim=1).indices for element in elements], ragged_dims=(1,)),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_sort_and_topk_compile_fullgraph(self, device, float_dtype):
        nested = NT(
            [torch.randn(n, device=device, dtype=float_dtype) for n in (3, 5, 2)],
            ragged_dims=(0,),
        )

        def run(value):
            sorted_values = torch.sort(value, dim=1).values
            top_values = torch.topk(value, 2, dim=1).values
            return sorted_values.values(), top_values.values()

        compiled = torch.compile(run, backend="aot_eager", fullgraph=True, dynamic=True)
        actual = compiled(nested)
        expected = run(nested)

        assert_close(actual[0], expected[0])
        assert_close(actual[1], expected[1])


class TestSoftmaxVariants:

    def test_softmax_log_softmax_translate_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = torch.softmax(nt, dim=2)
        reference = NT([torch.softmax(t, dim=1) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

        output = torch.log_softmax(nt, dim=2)
        reference = NT([torch.log_softmax(t, dim=1) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

        with pytest.raises(ValueError):
            torch.softmax(nt, dim=0)

    def test_softmax_ragged_last_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 4, device=device, dtype=float_dtype),
                torch.randn(3, 7, device=device, dtype=float_dtype),
            ]
        )
        output = torch.softmax(nt, dim=-1)
        reference = NT([torch.softmax(t, dim=-1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.parametrize("name", ["softmax", "log_softmax"])
    def test_softmax_dtype_values_and_vjp(self, device, float_dtype, name):
        leaves = [
            torch.randn(2, 3, device=device, dtype=float_dtype, requires_grad=True),
            torch.randn(4, 3, device=device, dtype=float_dtype, requires_grad=True),
        ]
        references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
        nt = NT(leaves)
        output = getattr(torch, name)(nt, dim=-1, dtype=torch.float64)

        reference = [getattr(torch, name)(tensor, dim=-1, dtype=torch.float64) for tensor in references]
        assert output.dtype == torch.float64
        assert_close(output, NT(reference, **reference_options(nt)), atol=1e-6, rtol=1e-6)

        weights = [torch.randn_like(tensor) for tensor in reference]
        loss = sum((tensor * weight).sum() for tensor, weight in zip(output, weights))
        ref_loss = sum((tensor * weight).sum() for tensor, weight in zip(reference, weights))
        grads = torch.autograd.grad(loss, leaves)
        ref_grads = torch.autograd.grad(ref_loss, references)
        for grad, ref_grad in zip(grads, ref_grads):
            assert_close(grad, ref_grad, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("name", ["softmax", "log_softmax"])
    def test_joint_axes_gradients(self, device, float_dtype, name):
        for dim in (1, 2):
            leaves = [
                torch.randn(2, 3, 4, device=device, dtype=float_dtype, requires_grad=True),
                torch.randn(4, 2, 4, device=device, dtype=float_dtype, requires_grad=True),
            ]
            references = [leaf.detach().clone().requires_grad_() for leaf in leaves]
            nt = NT(leaves)
            output = getattr(torch, name)(nt, dim=dim)
            reference = [getattr(torch, name)(tensor, dim=dim - 1) for tensor in references]
            value_atol, value_rtol = low_precision_cuda_tolerances(
                device,
                float_dtype,
                default=(1e-5, 1e-5),
                fp16=(1e-3, 1e-3),
                bf16=(1e-2, 1e-2),
            )
            assert_close(output, NT(reference, **reference_options(nt)), atol=value_atol, rtol=value_rtol)

            weights = [torch.randn_like(tensor) for tensor in reference]
            loss = sum((tensor * weight).sum() for tensor, weight in zip(output, weights))
            ref_loss = sum((tensor * weight).sum() for tensor, weight in zip(reference, weights))
            grads = torch.autograd.grad(loss, leaves)
            ref_grads = torch.autograd.grad(ref_loss, references)
            atol, rtol = low_precision_cuda_tolerances(
                device,
                float_dtype,
                default=(1e-4, 1e-4),
                fp16=(1e-3, 1e-3),
                bf16=(1e-2, 1e-2),
            )
            for grad, ref_grad in zip(grads, ref_grads):
                assert_close(grad, ref_grad, atol=atol, rtol=rtol)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_multi_ragged_softmax_compile_fullgraph(self):
        nt = NT([torch.randn(2, 3, 4), torch.randn(4, 2, 4)])
        compiled = torch.compile(lambda tensor: torch.softmax(tensor, dim=1), backend="inductor", fullgraph=True)
        assert_close(compiled(nt), torch.softmax(nt, dim=1))


class TestCreationFromExisting:
    r"""``new_*`` take a fully specified shape, so they cannot produce a ragged result."""

    def test_new_family_returns_plain_tensors(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(4, 3, device=device, dtype=float_dtype),
            ]
        )

        scalar = nt.new_zeros(())
        assert type(scalar) is torch.Tensor
        assert scalar.shape == torch.Size([])

        for output in (nt.new_zeros(2, 3), nt.new_ones([2, 3]), nt.new_empty((2, 3))):
            assert type(output) is torch.Tensor
            assert output.shape == torch.Size([2, 3])
            assert output.dtype == nt.dtype and output.device == nt.device

        full = nt.new_full((2, 3), 7.0)
        assert type(full) is torch.Tensor
        assert_close(full, torch.full((2, 3), 7.0, device=device, dtype=float_dtype))

        strided = nt.new_empty_strided((2, 3), (3, 1))
        assert type(strided) is torch.Tensor
        assert strided.shape == torch.Size([2, 3])
        assert strided.stride() == (3, 1)


class TestCdist:

    @staticmethod
    def _skip_unsupported_runtime_dtype(device, float_dtype):
        if device.type == "cuda" and float_dtype in (torch.float16, torch.bfloat16):
            pytest.skip("dense torch.cdist does not implement CUDA float16/bfloat16")

    @pytest.mark.parametrize(
        ("p", "compute_mode"),
        [
            (1.0, "donot_use_mm_for_euclid_dist"),
            (2.0, "use_mm_for_euclid_dist"),
            (float("inf"), "use_mm_for_euclid_dist_if_necessary"),
        ],
    )
    def test_gradients_dense(self, device, p, compute_mode):
        left_values = torch.randn(7, 4, device=device, requires_grad=True)
        right_values = torch.randn(6, 4, device=device, requires_grad=True)
        left_parts = left_values.split((2, 5))
        right_parts = right_values.split((4, 2))
        left = NT(left_parts, ragged_dims=(0,))
        right = NT(right_parts, ragged_dims=(0,))

        output = left.cdist(right, p=p, compute_mode=compute_mode)
        reference = torch.cat(
            [
                torch.cdist(lhs, rhs, p=p, compute_mode=compute_mode).reshape(-1)
                for lhs, rhs in zip(left_parts, right_parts)
            ]
        )
        cotangent = torch.randn_like(reference)
        actual_gradients = torch.autograd.grad(
            output.values(),
            (left_values, right_values),
            cotangent,
            retain_graph=True,
        )
        expected_gradients = torch.autograd.grad(reference, (left_values, right_values), cotangent)

        assert output.ragged_dims == (0, 1)
        assert output.element_sizes().tolist() == [[2, 4], [5, 2]]
        torch.testing.assert_close(output.values(), reference)
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected)

    def test_function_and_method_forms_match(self, device, float_dtype):
        self._skip_unsupported_runtime_dtype(device, float_dtype)
        left = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(4, 3, device=device, dtype=float_dtype),
            ]
        )
        right = NT(
            [
                torch.randn(3, 3, device=device, dtype=float_dtype),
                torch.randn(1, 3, device=device, dtype=float_dtype),
            ]
        )
        assert_close(torch.cdist(left, right), left.cdist(right))

    def test_mixed_dense_operand_logical_topology(self, device):
        nested = NT(
            [
                torch.randn(2, 4, device=device),
                torch.randn(3, 4, device=device),
            ],
            ragged_dims=(0,),
        )
        dense = torch.randn(5, 4, device=device)

        output = torch.cdist(nested, dense)

        assert output.ragged_dims == (0,)
        assert [element.shape for element in output] == [torch.Size((2, 5)), torch.Size((3, 5))]
        assert_close(output, NT([torch.cdist(element, dense) for element in nested], ragged_dims=(0,)))

    def test_empty_points_keep_shape_autograd(self, device):
        left_values = torch.randn(2, 3, device=device, requires_grad=True)
        right_values = torch.randn(4, 3, device=device, requires_grad=True)
        left_parts = (left_values[:0], left_values)
        right_parts = (right_values[:3], right_values[3:])
        left = NT(left_parts, ragged_dims=(0,))
        right = NT(right_parts, ragged_dims=(0,))

        output = left.cdist(right)
        reference = torch.cat([torch.cdist(lhs, rhs).reshape(-1) for lhs, rhs in zip(left_parts, right_parts)])
        gradients = torch.autograd.grad(output.values().sum(), (left_values, right_values))

        assert output.element_sizes().tolist() == [[0, 3], [2, 1]]
        torch.testing.assert_close(output.values(), reference)
        assert_close(gradients[0], torch.autograd.grad(reference.sum(), left_values, retain_graph=True)[0])
        assert_close(gradients[1], torch.autograd.grad(reference.sum(), right_values)[0])

    def test_batch_length_feature_mismatch_raise(self, device):
        left = NT([torch.randn(2, 3, device=device)], ragged_dims=(0,))
        with pytest.raises(ValueError, match="batch length mismatch"):
            torch.cdist(left, NT([torch.randn(2, 3, device=device), torch.randn(1, 3, device=device)]))
        with pytest.raises(RuntimeError, match="same number of columns"):
            torch.cdist(left, NT([torch.randn(4, 5, device=device)], ragged_dims=(0,)))

    def test_autocast_matches_dense(self, device):
        dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
        left_values = torch.randn(4, 3, device=device, dtype=dtype, requires_grad=True)
        right_values = torch.randn(5, 3, device=device, dtype=dtype, requires_grad=True)
        left = NT([left_values], ragged_dims=(0,))
        right = NT([right_values], ragged_dims=(0,))

        with torch.autocast(device.type, dtype=dtype):
            output = left.cdist(right).values()
            reference = torch.cdist(left_values, right_values).reshape(-1)

        assert output.dtype == reference.dtype
        torch.testing.assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize("public_function", [False, True], ids=["method", "torch"])
    def test_compiled_gradients(self, device, public_function):
        left_values = torch.randn(7, 3, device=device, requires_grad=True)
        right_values = torch.randn(5, 3, device=device, requires_grad=True)
        left_parts = left_values.split((2, 5))
        right_parts = right_values.split((4, 1))
        left = NT(left_parts, ragged_dims=(0,), batch_first=False)
        right = NT(right_parts, ragged_dims=(0,), batch_first=False)
        compiled = torch.compile(
            lambda lhs, rhs: (torch.cdist(lhs, rhs) if public_function else lhs.cdist(rhs)).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(left, right)
        reference = torch.cat([torch.cdist(lhs, rhs).reshape(-1) for lhs, rhs in zip(left_parts, right_parts)])
        cotangent = torch.randn_like(reference)
        actual_gradients = torch.autograd.grad(
            output,
            (left_values, right_values),
            cotangent,
            retain_graph=True,
        )
        expected_gradients = torch.autograd.grad(reference, (left_values, right_values), cotangent)

        torch.testing.assert_close(output, reference)
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected)


class TestInversePermutation:

    def test_inverse_and_round_trip(self, device, float_dtype):
        from danling.tensors import inverse_permutation

        permutations = [torch.randperm(n, device=device) for n in (3, 0, 5, 2)]
        values = [torch.randn(n, device=device, dtype=float_dtype) for n in (3, 0, 5, 2)]
        nested = NT(permutations, ragged_dims=(0,))

        inverse = inverse_permutation(nested)
        expected = NT([torch.argsort(permutation) for permutation in permutations], ragged_dims=(0,))

        assert_close(inverse, expected)
        for element, permutation, undo in zip(values, permutations, inverse):
            assert_close(element[permutation][undo], element)

    def test_static_tail_nonleading_ragged_dim(self, device):
        from danling.tensors import inverse_permutation

        elements = [torch.stack([torch.randperm(n, device=device) for _ in range(2)]) for n in (3, 5)]
        nested = NT(elements, ragged_dims=(1,))

        output = inverse_permutation(nested, dim=2)

        assert output.ragged_dims == (1,)
        assert_close(output, NT([torch.argsort(element, dim=1) for element in elements], ragged_dims=(1,)))

    @pytest.mark.parametrize(
        "elements",
        [
            (torch.tensor([0, 0, 1]), torch.tensor([1, 0])),
            (torch.tensor([2.0, 0.0, 1.0]), torch.tensor([1.0, 0.0])),
        ],
        ids=["not-bijection", "floating-point"],
    )
    def test_invalid_permutation_raises(self, device, elements):
        from danling.tensors import inverse_permutation

        nested = NT([element.to(device) for element in elements], ragged_dims=(0,))
        with pytest.raises((RuntimeError, TypeError)):
            inverse_permutation(nested)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_inverse_permutation_compiles(self, device):
        from danling.tensors import inverse_permutation

        nested = NT([torch.randperm(n, device=device) for n in (3, 5, 2)], ragged_dims=(0,))
        compiled = torch.compile(
            lambda value: inverse_permutation(value).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        assert_close(compiled(nested), inverse_permutation(nested).values())


class TestRank:

    @pytest.mark.parametrize("descending", [False, True])
    def test_rank_matches_double_argsort(self, device, float_dtype, descending):
        from danling.tensors import rank

        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 0, 5)]
        nested = NT(elements, ragged_dims=(0,))

        output = rank(nested, dim=1, descending=descending)
        expected = NT(
            [
                torch.argsort(
                    torch.argsort(element, dim=0, stable=True, descending=descending),
                    dim=0,
                )
                for element in elements
            ],
            ragged_dims=(0,),
        )

        assert_close(output, expected)

    def test_rank_rejects_multi_ragged_layout(self, device, float_dtype):
        from danling.tensors import rank

        nested = NT(
            [
                torch.randn(2, 3, device=device, dtype=float_dtype),
                torch.randn(3, 2, device=device, dtype=float_dtype),
            ],
            ragged_dims=(0, 1),
        )
        with pytest.raises(ValueError, match="ragged dimension"):
            rank(nested)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    @pytest.mark.parametrize("requires_grad", [False, True])
    @pytest.mark.parametrize("composed", [False, True])
    def test_rank_compiles(self, device, float_dtype, requires_grad, composed):
        from danling.tensors import rank

        compiled = torch.compile(
            lambda value: rank(value * 2 if composed else value).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((3, 5, 2), (4, 2, 3)):
            parts = [torch.randn(n, device=device, dtype=float_dtype, requires_grad=requires_grad) for n in lengths]
            nested = NT(parts, ragged_dims=(0,))
            expected = torch.cat([torch.argsort(torch.argsort(part, stable=True), stable=True) for part in parts])
            assert_close(compiled(nested), expected)


class TestCumcount:

    def test_sample_static_counts(self, device, float_dtype):
        from danling.tensors import cumcount

        elements = [torch.randn(n, 3, device=device, dtype=float_dtype) for n in (3, 0, 5)]
        nested = NT(elements, ragged_dims=(0,))
        expected = [
            torch.arange(element.shape[0], device=device).view(-1, 1).expand_as(element) for element in elements
        ]

        assert_close(cumcount(nested), NT(expected, ragged_dims=(0,)))

    def test_nonleading_declared_ragged_dim(self, device, float_dtype):
        from danling.tensors import cumcount

        elements = [torch.randn(2, n, 3, device=device, dtype=float_dtype) for n in (3, 5)]
        nested = NT(elements, ragged_dims=(1,))
        expected = [
            torch.arange(element.shape[1], device=device).view(1, -1, 1).expand_as(element) for element in elements
        ]

        output = cumcount(nested, dim=2)

        assert output.ragged_dims == (1,)
        assert_close(output, NT(expected, ragged_dims=(1,)))


class TestSegmentedComposition:

    @pytest.mark.parametrize("tail", [(), (3,)])
    def test_rank_composition(self, device, float_dtype, tail):
        from danling.tensors import inverse_permutation, rank

        nested = NT(
            [torch.randn(n, *tail, device=device, dtype=float_dtype) for n in (3, 5, 2)],
            ragged_dims=(0,),
        )

        assert_close(inverse_permutation(torch.argsort(nested, dim=1), dim=1), rank(nested, dim=1))


class TestUnaryBinaryMath:

    @pytest.mark.parametrize(
        "operation",
        [
            torch.add,
            torch.mul,
            lambda left, right: torch.ops.aten.mul.Tensor(self=left, other=right),
            lambda left, right: torch.ops.aten.mul(self=left, other=right),
        ],
        ids=["add", "mul", "overload", "packet"],
    )
    def test_retained_leaf_gradients(self, device, operation):
        payload = torch.randn(6, 3, dtype=torch.double, device=device)
        source = NT.from_packed(
            payload,
            torch.tensor([0, 2, 6]),
            torch.tensor([[2, 3], [4, 3]]),
            ragged_dims=(0,),
            outer_size=(2, 7, 3),
        ).requires_grad_()
        other = source.packed_like(torch.randn_like(payload)).detach().requires_grad_()
        references = tuple(value.tensor.detach().requires_grad_() for value in (source, other))
        output = operation(source, other)
        expected = operation(*references)
        assert output.shape == (2, 4, 3)
        actual_grad = torch.autograd.grad(output.values().square().sum(), (source, other), create_graph=True)
        expected_grad = torch.autograd.grad(expected.square().sum(), references, create_graph=True)
        for actual, reference in zip(actual_grad, expected_grad):
            assert actual.shape == source.shape
            assert_close(actual.tensor, reference)
        actual_second = torch.autograd.grad(
            sum(value.values().square().sum() for value in actual_grad), (source, other)
        )
        expected_second = torch.autograd.grad(sum(value.square().sum() for value in expected_grad), references)
        for actual, reference in zip(actual_second, expected_second):
            assert actual.shape == source.shape
            assert_close(actual.tensor, reference)

    def test_unary_tensor_method_gradients(self):
        template = NestedTensor(
            [torch.empty(2, 2, 4), torch.empty(3, 3, 4)],
            ragged_dims=(0, 1),
        ).transpose(1, 2)
        packed_values = (torch.rand_like(template.values()) + 0.5).requires_grad_()
        expected_values = packed_values.detach().clone().requires_grad_()
        input_ = template.packed_like(packed_values)

        output = input_.sigmoid()
        expected = expected_values.sigmoid()
        grad_output = torch.randn_like(expected)
        actual_gradient = torch.autograd.grad(output.values(), packed_values, grad_output)[0]
        expected_gradient = torch.autograd.grad(expected, expected_values, grad_output)[0]

        assert_close(output.values(), expected)
        assert_close(actual_gradient, expected_gradient)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_head_split_merge_gradients(self):
        def run(template, values, weight):
            source = template.packed_like(values)
            projected = F.linear(source, weight).sigmoid().unflatten(-1, (2, 4))
            return projected.flatten(-2).values().square().sum()

        compiled = torch.compile(run, backend="aot_eager", fullgraph=True)
        template = NestedTensor(
            [torch.empty(2, 2, 8), torch.empty(3, 3, 8)],
            ragged_dims=(0, 1),
        ).transpose(1, 2)
        packed_values = torch.randn_like(template.values(), requires_grad=True)
        expected_values = packed_values.detach().clone().requires_grad_()
        weight = torch.randn(8, 8, requires_grad=True)
        expected_weight = weight.detach().clone().requires_grad_()

        loss = compiled(template, packed_values, weight)
        expected_loss = (
            F.linear(expected_values, expected_weight).sigmoid().unflatten(-1, (2, 4)).flatten(-2).square().sum()
        )
        gradients = torch.autograd.grad(loss, (packed_values, weight))
        expected_gradients = torch.autograd.grad(expected_loss, (expected_values, expected_weight))

        assert_close(loss, expected_loss)
        for actual, expected in zip(gradients, expected_gradients, strict=True):
            assert_close(actual, expected)

    def test_addcdiv(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.addcdiv(nt, nt, nt + 1, value=2)
        reference = NT([torch.addcdiv(t, t, t + 1, value=2) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_addcdiv_tensor_input(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        reference = NT([torch.addcdiv(t, t, t + 1, value=2) for t in nt], **reference_options(nt))
        output = torch.addcdiv(nt.tensor, nt, nt + 1, value=2)
        assert_close(output, reference)

    def test_addcmul(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.addcmul(nt, nt, nt, value=2)
        reference = NT([torch.addcmul(t, t, t, value=2) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_addcmul_and_addcdiv_matches_dense(self, device):
        seed = 0
        dtype = torch.float32
        shapes = ragged_shapes(seed, batch_size=3, min_len=2, max_len=5, trailing_shape=(4,))
        nt = nested_rand(shapes, device, dtype)
        torch.manual_seed(seed)
        bias = torch.randn(4, device=device, dtype=dtype)
        scale = torch.randn(4, device=device, dtype=dtype)
        denom = torch.randn(4, device=device, dtype=dtype).abs() + 0.5

        addcmul_output = torch.addcmul(nt, bias, scale, value=0.25)
        addcmul_reference = NT([torch.addcmul(t, bias, scale, value=0.25) for t in nt], **reference_options(nt))
        assert_close(addcmul_output, addcmul_reference)

        addcdiv_output = torch.addcdiv(nt, scale, denom, value=-0.5)
        addcdiv_reference = NT([torch.addcdiv(t, scale, denom, value=-0.5) for t in nt], **reference_options(nt))
        assert_close(addcdiv_output, addcdiv_reference)

    def test_addcmul_tensor_input(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, 2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        reference = NT([torch.addcmul(t, t, t, value=2) for t in nt], **reference_options(nt))
        output = torch.addcmul(nt.tensor, nt, nt, value=2)
        assert_close(output, reference)

    def test_addcmul_sample_broadcast(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.ones(2, 3, device=device, dtype=float_dtype),
                torch.ones(4, 3, device=device, dtype=float_dtype),
            ]
        )
        bad = torch.arange(18, device=device, dtype=float_dtype).reshape(6, 3)

        with pytest.raises(RuntimeError, match="size of tensor"):
            torch.addcmul(nt, bad, bad, value=2)

    def test_clamp(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([[-1.0, 0.5], [2.0, 5.0]], device=device, dtype=float_dtype),
                torch.tensor([[10.0, -5.0], [1.0, 3.0]], device=device, dtype=float_dtype),
            ]
        )
        output = torch.clamp(nt, min=0.0, max=3.0)
        reference = torch.clamp(nt.tensor, min=0.0, max=3.0)
        assert_close(output, reference)

    def test_clamp_min_and_clamp_max(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, -2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([-4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.clamp_min(nt, 0.0)
        reference = NT([torch.clamp_min(t, 0.0) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.clamp_max(nt, 0.0)
        reference = NT([torch.clamp_max(t, 0.0) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("rows", [(1, 1), (2, 4)])
    @pytest.mark.parametrize(
        "operation,limits",
        [
            (torch.clamp, (-0.5, 0.5)),
            (torch.clamp, (-0.5, None)),
            (torch.clamp, (None, 0.5)),
            (torch.clamp_min, (-0.5,)),
            (torch.clamp_max, (0.5,)),
        ],
    )
    def test_clamp_nested_gradients(self, device, operation, limits, rows, backend):

        def wrap(data, lengths, capacity):
            return NT.from_packed(
                data,
                torch.tensor([0, lengths[0], sum(lengths)]),
                torch.tensor([[length, 6] for length in lengths]),
                ragged_dims=(0,),
                outer_size=(2, capacity, 6),
            )

        def apply(source, bound):
            return operation(source, *(None if limit is None else bound + limit for limit in limits))

        values = torch.linspace(-1, 2, 36, device=device, dtype=torch.double).reshape(6, 6).requires_grad_()
        bounds = torch.full((sum(rows), 6), 0.25, device=device, dtype=torch.double, requires_grad=True)
        reference = values.detach().clone().requires_grad_()
        reference_bound = bounds.detach().clone().requires_grad_()
        source, bound = wrap(values, (2, 4), 7), wrap(bounds, rows, max(rows))
        run = apply if backend is None else torch.compile(apply, backend=backend, fullgraph=True, dynamic=True)
        output = run(source, bound)
        expected = torch.cat([apply(x, b) for x, b in zip(reference.split((2, 4)), reference_bound.split(rows))])
        assert_close(output.values(), expected)
        gradients = torch.autograd.grad(output.values().square().sum(), (source, bound), create_graph=backend is None)
        expected_gradients = torch.autograd.grad(
            expected.square().sum(), (reference, reference_bound), create_graph=backend is None
        )
        assert tuple(gradient.shape for gradient in gradients) == (source.shape, bound.shape)
        assert_close(tuple(gradient.values() for gradient in gradients), expected_gradients)
        if backend is None:
            assert_close(
                torch.autograd.grad(sum(gradient.values().square().sum() for gradient in gradients), (values, bounds)),
                torch.autograd.grad(
                    sum(gradient.square().sum() for gradient in expected_gradients), (reference, reference_bound)
                ),
            )

    def test_isfinite_isnan_nan_to_num(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([float("nan"), float("inf"), -float("inf")], device=device, dtype=float_dtype),
                torch.tensor([0.0, float("nan")], device=device, dtype=float_dtype),
            ]
        )
        output = torch.isnan(nt)
        reference = NT([torch.isnan(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.isfinite(nt)
        reference = NT([torch.isfinite(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.nan_to_num(nt, nan=0.0, posinf=1.0, neginf=-1.0)
        reference = NT([torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_maximum_and_minimum(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, -2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([-4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        scalar = torch.tensor(0.0, device=device, dtype=float_dtype)
        output = torch.maximum(nt, scalar)
        reference = NT([torch.maximum(t, scalar) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.minimum(nt, scalar)
        reference = NT([torch.minimum(t, scalar) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        output = torch.maximum(nt, nt.tensor)
        assert_close(output, nt)

    def test_neg(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1.0, -2.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([-4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = torch.neg(nt)
        reference = NT([torch.neg(t) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_hypot(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, device=device, dtype=float_dtype)
        nt_a = NT([a, a])
        nt_b = NT([b, b])
        result = torch.hypot(nt_a, nt_b)
        assert_close(result[0], torch.hypot(a, b))

    def test_logaddexp(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, device=device, dtype=float_dtype)
        nt_a = NT([a, a])
        nt_b = NT([b, b])
        result = torch.logaddexp(nt_a, nt_b)
        assert_close(result[0], torch.logaddexp(a, b))

    def test_logaddexp2(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, device=device, dtype=float_dtype)
        nt_a = NT([a, a])
        nt_b = NT([b, b])
        result = torch.logaddexp2(nt_a, nt_b)
        assert_close(result[0], torch.logaddexp2(a, b))

    def test_nextafter(self, device, float_dtype):
        a = torch.randn(3, 4, device=device, dtype=float_dtype)
        b = torch.randn(3, 4, device=device, dtype=float_dtype)
        nt_a = NT([a, a])
        nt_b = NT([b, b])
        result = torch.nextafter(nt_a, nt_b)
        assert_close(result[0], torch.nextafter(a, b))


class TestWhere:

    def test_where_broadcasts_scalar_condition(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1, 2, 3], device=device, dtype=float_dtype),
                torch.tensor([4, 5], device=device, dtype=float_dtype),
            ]
        )
        output = torch.where(nt > 2, nt, 0.0)
        reference = NT(
            [
                torch.tensor([0.0, 0.0, 3.0], device=device, dtype=float_dtype),
                torch.tensor([4.0, 5.0], device=device, dtype=float_dtype),
            ],
            **reference_options(nt),
        )
        assert_close(output, reference)

    def test_where_dense_condition(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1, 2, 3], device=device, dtype=float_dtype),
                torch.tensor([4, 5], device=device, dtype=float_dtype),
            ]
        )
        output = torch.where(nt.tensor > 2, nt, 0.0)
        reference = NT([torch.where(t > 2, t, 0.0) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_where_length_mismatch_raises(self):
        cond = NestedTensor([torch.tensor([True, False])])
        input_nt = NestedTensor([torch.tensor([1, 2]), torch.tensor([3])])
        with pytest.raises(ValueError, match="batch length mismatch"):
            _ = torch.where(cond, input_nt, 0)

    def test_where_matches_dense(self, device):
        seed = 0
        dtype = torch.float32
        shapes = ragged_shapes(seed, batch_size=3, min_len=2, max_len=5, trailing_shape=(4,))
        nt = nested_rand(shapes, device, dtype)
        torch.manual_seed(seed)
        condition = torch.randn(4, device=device) > 0
        other = torch.randn(4, device=device, dtype=dtype)
        output = torch.where(condition, nt, other)
        reference = NT([torch.where(condition, t, other) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_where_scalar_operands(self, device, float_dtype):
        nt = NestedTensor(
            [
                torch.tensor([1, 2, 3], device=device, dtype=float_dtype),
                torch.tensor([4, 5], device=device, dtype=float_dtype),
            ]
        )
        scalar_self = torch.where(nt > 2, 1.0, nt)
        scalar_self_ref = NT([torch.where(t > 2, 1.0, t) for t in nt], **reference_options(nt))
        assert_close(scalar_self, scalar_self_ref)

        scalar_both = torch.where(nt > 2, 1.0, 0.0)
        scalar_both_ref = NT([torch.where(t > 2, 1.0, 0.0) for t in nt], **reference_options(nt))
        assert_close(scalar_both, scalar_both_ref)


def _public_ternary_result(op_name, reference, condition_values, packed_values, first, second):
    input_ = reference.packed_like(packed_values)
    if op_name == "where":
        condition = reference.packed_like(condition_values)
        return torch.where(condition, input_, first)
    if op_name == "addcmul":
        return torch.addcmul(input_, first, second, value=0.25)
    if op_name == "addcdiv":
        return torch.addcdiv(input_, first, second, value=-0.5)
    if op_name == "lerp":
        return torch.lerp(input_, first, second)
    if op_name == "lerp_scalar":
        return torch.lerp(input_, first, 0.25)
    raise AssertionError(f"unknown ternary op {op_name}")


def _dense_ternary_result(op_name, condition_values, packed_values, first, second):
    if op_name == "where":
        return torch.where(condition_values, packed_values, first)
    if op_name == "addcmul":
        return torch.addcmul(packed_values, first, second, value=0.25)
    if op_name == "addcdiv":
        return torch.addcdiv(packed_values, first, second, value=-0.5)
    if op_name == "lerp":
        return torch.lerp(packed_values, first, second)
    if op_name == "lerp_scalar":
        return torch.lerp(packed_values, first, 0.25)
    raise AssertionError(f"unknown ternary op {op_name}")


class TestTernaryAutograd:

    def test_ternary_retains_operands_ragged_axes(self):
        left = NT([torch.ones(2, 1, 3), torch.ones(4, 1, 3)], ragged_dims=(0,))
        right = NT([torch.full((1, 3, 3), 2.0), torch.full((1, 5, 3), 2.0)], ragged_dims=(1,))
        output = torch.where(left > 0, left, right)
        for actual, first, second in zip(output, left, right):
            assert_close(actual, torch.where(first > 0, first, second))

    @pytest.mark.parametrize("op_name", ["where", "addcmul", "addcdiv", "lerp", "lerp_scalar"])
    def test_public_ternary_preserves_autograd(self, op_name):
        reference = NT([torch.randn(2, 1), torch.randn(3, 1)])
        condition_values = torch.tensor([[True], [False], [True], [False], [True]])
        packed_values = torch.randn_like(reference.values(), requires_grad=True)
        expected_values = packed_values.detach().clone().requires_grad_()
        first = torch.randn(1, 4)
        second = torch.randn(1, 4)
        if op_name == "addcdiv":
            second = second.abs() + 0.5
        elif op_name == "lerp":
            second = second.sigmoid()

        output = _public_ternary_result(op_name, reference, condition_values, packed_values, first, second)
        loss = output.values().square().sum()
        expected = _dense_ternary_result(op_name, condition_values, expected_values, first, second)
        expected_loss = expected.square().sum()
        (expected_grad,) = torch.autograd.grad(expected_loss, expected_values)
        loss.backward()

        assert [tuple(element.shape) for element in output] == [(2, 4), (3, 4)]
        assert_close(output.values(), expected)
        assert_close(loss, expected_loss)
        assert_close(packed_values.grad, expected_grad)

    def test_ternary_tensor_method_gradients(self):
        reference = NT([torch.randn(2, 1), torch.randn(3, 1)])
        packed_values = torch.randn_like(reference.values(), requires_grad=True)
        expected_values = packed_values.detach().clone().requires_grad_()
        input_ = reference.packed_like(packed_values)
        first = torch.randn(1, 4)
        weight = torch.rand(1, 4)

        output = input_.lerp(first, weight)
        expected = expected_values.lerp(first, weight)
        cotangent = torch.randn_like(expected)
        actual_gradient = torch.autograd.grad(output.values(), packed_values, cotangent)[0]
        expected_gradient = torch.autograd.grad(expected, expected_values, cotangent)[0]

        assert_close(output.values(), expected)
        assert_close(actual_gradient, expected_gradient)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_public_ternary_compiles_with_vjp(self):
        reference = NT([torch.randn(2, 1), torch.randn(3, 1)])
        condition_values = torch.tensor([[True], [False], [True], [False], [True]])
        packed_values = torch.randn_like(reference.values(), requires_grad=True)
        expected_values = packed_values.detach().clone().requires_grad_()
        first = torch.randn(1, 4)
        second = torch.randn(1, 4)

        compiled = torch.compile(
            lambda ref, cond, values, lhs, rhs: _public_ternary_result("where", ref, cond, values, lhs, rhs)
            .values()
            .square()
            .sum(),
            backend="aot_eager",
            fullgraph=True,
        )
        loss = compiled(reference, condition_values, packed_values, first, second)
        expected = _dense_ternary_result("where", condition_values, expected_values, first, second)
        expected_loss = expected.square().sum()
        (expected_grad,) = torch.autograd.grad(expected_loss, expected_values)
        loss.backward()

        assert_close(loss, expected_loss)
        assert_close(packed_values.grad, expected_grad)

    def test_public_ternary_supports_fake_tensor(self):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")
        FakeTensorMode = fake_tensor_mod.FakeTensorMode
        is_fake = fake_tensor_mod.is_fake

        with FakeTensorMode():
            reference = NT([torch.empty(2, 1), torch.empty(3, 1)])
            condition_values = torch.empty(5, 1, dtype=torch.bool)
            packed_values = torch.empty_like(reference.values())
            first = torch.empty(1, 4)
            second = torch.ones(1, 4)
            output = _public_ternary_result("where", reference, condition_values, packed_values, first, second)

            assert is_fake(output.values())
            assert output.values().shape == torch.Size((5, 4))
            assert [tuple(element.shape) for element in output] == [(2, 4), (3, 4)]


class TestPackedStaticTailEinsum:

    @pytest.mark.parametrize(
        "samples,ragged,batch_first,parameter_prefix",
        [
            (2, (1,), True, "batch"),
            (3, (1,), True, "batch"),
            (2, (0, 1), True, "batch"),
            (3, (1,), False, "batch"),
            (3, (1,), True, "shared"),
            (3, (1,), False, "shared"),
            (3, (1,), True, "global"),
        ],
    )
    @pytest.mark.parametrize("equation", ["...ij,...nj->...ni", "...np,...qp->...nq", "...j,...nj->...n"])
    def test_named_ragged(self, device, samples, ragged, batch_first, parameter_prefix, equation):
        parts = [
            torch.randn(samples, length, 3, device=device, dtype=torch.float64, requires_grad=True) for length in (4, 6)
        ]
        source = NT(parts, ragged_dims=ragged, batch_first=batch_first)
        tail = (3,) if equation == "...j,...nj->...n" else ((5, 3) if equation == "...np,...qp->...nq" else (3, 3))
        prefix = (2, samples) if parameter_prefix == "batch" else ((samples,) if parameter_prefix == "shared" else ())
        weight = torch.randn(*prefix, *tail, device=device, dtype=torch.float64, requires_grad=True)
        if not batch_first and parameter_prefix == "batch":
            weight = weight.movedim(0, 1)
        reverse = equation == "...np,...qp->...nq"
        operands = (source, weight) if reverse else (weight, source)
        expected = []
        for index, part in enumerate(parts):
            local = weight.select(0 if batch_first else 1, index) if parameter_prefix == "batch" else weight
            expected.append(torch.einsum(equation, *((part, local) if reverse else (local, part))))
        output = torch.einsum(equation, *operands)
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
        assert output.ragged_dims == ragged
        probes = [torch.randn_like(value) for value in expected]
        gradients = torch.autograd.grad(
            sum((value * probe).sum() for value, probe in zip(output.unbind(0 if batch_first else 1), probes)),
            (*parts, weight),
        )
        references = torch.autograd.grad(
            sum((value * probe).sum() for value, probe in zip(expected, probes)), (*parts, weight)
        )
        torch.testing.assert_close(gradients, references)

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_dense_shared_prefix_expansion_vjps(self, device, batch_first):
        parts = [torch.randn(n, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (1, 4)]
        source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        weight = torch.randn(4, 3, 2, device=device, dtype=torch.float64, requires_grad=True)
        references = [torch.einsum("...c,...cd->...d", part, weight) for part in parts]
        expected = torch.cat(references)
        cotangent = torch.linspace(-0.8, 1.2, expected.numel(), device=device, dtype=torch.float64).reshape_as(expected)
        actual = torch.einsum("...c,...cd->...d", source, weight)
        gradients = torch.autograd.grad(actual.values(), (*parts, weight), cotangent, retain_graph=True)
        torch.testing.assert_close(actual.element_sizes().cpu(), torch.tensor([[4, 2], [4, 2]]))
        torch.testing.assert_close(actual.values(), expected)
        wanted = torch.autograd.grad(expected, (*parts, weight), cotangent)
        for gradient, reference in zip(gradients, wanted):
            torch.testing.assert_close(gradient, reference)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("layout", ["sequence", "samples", "pair", "static"])
    @pytest.mark.parametrize(
        "equation",
        [
            "...c,...cd->...d",
            "...ab,...bc->...ac",
            "...ab->...ba",
            "...aa->...",
            "...c,...cd,de->...e",
            "...c,cd->...d",
        ],
    )
    def test_static_tail_operand_gradients(self, device, dtype, batch_first, layout, equation):
        shapes, ragged = {
            "sequence": ([(0,), (2,), (5,)], (0,)),
            "samples": ([(0, 2), (2, 2), (5, 2)], (0,)),
            "pair": ([(0, 3), (2, 4), (5, 2)], (0, 1)),
            "static": ([(2,), (2,), (2,)], ()),
        }[layout]
        terms, output_term = equation.split("->")
        terms = terms.split(",")
        dimensions = {"a": 2, "b": 3, "c": 3, "d": 4, "e": 2}
        operands, element_operands, leaves = [], [], []
        for term in terms:
            labels = term[3:] if term.startswith("...") else term
            tail = tuple(dimensions[label] for label in labels)
            if term.startswith("..."):
                parts = [torch.randn(*shape, *tail, device=device, dtype=dtype, requires_grad=True) for shape in shapes]
                operands.append(
                    NestedTensor(parts, ragged_dims=ragged, batch_first=batch_first, padding_value=-7, mask_value=False)
                )
                element_operands.append(parts)
                leaves.extend(parts)
            else:
                values = torch.randn(*tail, device=device, dtype=dtype, requires_grad=True)
                operands.append(values)
                element_operands.append([values] * len(shapes))
                leaves.append(values)
        references = [
            torch.einsum(equation, *(parts[index] for parts in element_operands)) for index in range(len(shapes))
        ]
        cotangents = [torch.randn_like(value) for value in references]
        cotangent = NestedTensor(cotangents, ragged_dims=ragged, batch_first=batch_first)
        actual = torch.einsum(equation, *operands)
        gradients = torch.autograd.grad((actual * cotangent).sum(), leaves)
        expected = NestedTensor(references, ragged_dims=ragged, batch_first=batch_first)
        assert actual.batch_first is batch_first
        assert actual.ragged_dims == ragged
        assert actual.packed_dim_order == tuple(range(int(actual.element_sizes().size(1))))
        assert actual.padding_value == -7 and actual.mask_value is False
        torch.testing.assert_close(actual.element_sizes(), expected.element_sizes())
        torch.testing.assert_close(actual.values(), expected.values())
        reference_gradients = torch.autograd.grad(
            sum((value * cot).sum() for value, cot in zip(references, cotangents)), leaves
        )
        for gradient, reference in zip(gradients, reference_gradients):
            torch.testing.assert_close(
                gradient,
                reference,
                atol=1e-5 if dtype == torch.float32 else 1e-12,
                rtol=1e-5 if dtype == torch.float32 else 1e-10,
            )

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_shared_dense_ellipsis_static_prefix(self, device, batch_first):
        shapes = [(0, 2, 3), (4, 2, 3)]
        parts = [torch.randn(*shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        weight = torch.randn(1, 1, 2, 3, 5, device=device, dtype=torch.float64, requires_grad=True)
        actual = torch.einsum("...c,...cd->...d", source, weight)
        gradients = torch.autograd.grad(actual.sum(), [*parts, weight])
        references = [torch.einsum("nsc,scd->nsd", part, weight[0, 0]) for part in parts]
        expected = NestedTensor(references, ragged_dims=(0,), batch_first=batch_first)
        torch.testing.assert_close(actual.element_sizes(), expected.element_sizes())
        torch.testing.assert_close(actual.values(), expected.values())
        for gradient, reference in zip(
            gradients, torch.autograd.grad(sum(part.sum() for part in references), [*parts, weight])
        ):
            torch.testing.assert_close(gradient, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("layout", ["sequence", "pair"])
    def test_einsum_dynamic_compiled_gradients(self, device, layout):
        equation = "...c,...cd->...d"
        ragged = (0,) if layout == "sequence" else (0, 1)
        compiled = torch.compile(
            lambda a, av, b, bv: torch.einsum(equation, a.packed_like(av), b.packed_like(bv)).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 4), (0, 5)):
            prefix = [(n,) if layout == "sequence" else (n, 2) for n in lengths]
            a = NestedTensor([torch.empty(*shape, 3, device=device) for shape in prefix], ragged_dims=ragged)
            b = NestedTensor([torch.empty(*shape, 3, 4, device=device) for shape in prefix], ragged_dims=ragged)
            av, bv = torch.randn_like(a.values(), requires_grad=True), torch.randn_like(b.values(), requires_grad=True)
            output = compiled(a, av, b, bv)
            gradients = torch.autograd.grad(output.sum(), (av, bv))
            reference = torch.einsum("tc,tcd->td", av, bv)
            torch.testing.assert_close(output, reference)
            for actual, expected in zip(gradients, torch.autograd.grad(reference.sum(), (av, bv))):
                torch.testing.assert_close(actual, expected)

    def test_ragged_reduction(self, device):
        parts = [torch.randn(length, 3, device=device, requires_grad=True) for length in (2, 4)]
        actual = torch.einsum("...nc->...c", NestedTensor(parts, ragged_dims=(0,)))
        expected = [part.sum(0) for part in parts]
        torch.testing.assert_close(actual.unbind(), expected)
        probes = [torch.randn_like(part) for part in expected]
        gradients = torch.autograd.grad(sum((part * probe).sum() for part, probe in zip(actual, probes)), parts)
        torch.testing.assert_close(gradients, [probe.expand_as(part) for part, probe in zip(parts, probes)])

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("layout", ["sequence", "samples", "pair", "static"])
    @pytest.mark.parametrize("dense_coordinates", ["batch", "ragged", "batch_ragged"])
    def test_ellipsis_prefix_gradients(self, device, batch_first, layout, dense_coordinates):
        shapes, ragged = {
            "sequence": ([(0,), (2,), (5,)], (0,)),
            "samples": ([(0, 2), (2, 2), (5, 2)], (0,)),
            "pair": ([(0, 3), (2, 4), (5, 2)], (0, 1)),
            "static": ([(2,), (2,), (2,)], ()),
        }[layout]
        parts = [torch.randn(*shape, 3, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        source = NestedTensor(parts, ragged_dims=ragged, batch_first=batch_first)
        prefix_rank = len(shapes[0]) + 1
        batch_axis = 0 if batch_first else 1
        prefix = list(source.shape[:prefix_rank])
        for index in range(prefix_rank):
            if index == batch_axis:
                if dense_coordinates == "ragged":
                    prefix[index] = 1
            else:
                element_axis = index if index < batch_axis else index - 1
                if element_axis in ragged and dense_coordinates == "batch":
                    prefix[index] = 1
        weight = torch.randn(*prefix, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
        references = []
        for index, (part, shape) in enumerate(zip(parts, shapes)):
            local_weight = weight.select(batch_axis, index if prefix[batch_axis] != 1 else 0)
            selectors = tuple(
                slice(0, shape[axis]) if axis in ragged and local_weight.shape[axis] != 1 else slice(None)
                for axis in range(len(shape))
            )
            references.append(torch.einsum("...c,...cd->...d", part, local_weight[selectors]))
        cotangents = [torch.randn_like(value) for value in references]
        cotangent = NestedTensor(cotangents, ragged_dims=ragged, batch_first=batch_first)
        actual = torch.einsum("...c,...cd->...d", source, weight)
        gradients = torch.autograd.grad((actual * cotangent).sum(), [*parts, weight])
        expected = NestedTensor(references, ragged_dims=ragged, batch_first=batch_first)
        torch.testing.assert_close(actual.element_sizes(), expected.element_sizes())
        torch.testing.assert_close(actual.values(), expected.values())
        reference_loss = sum((value * cot).sum() for value, cot in zip(references, cotangents))
        for actual_gradient, expected_gradient in zip(gradients, torch.autograd.grad(reference_loss, [*parts, weight])):
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-12, rtol=1e-10)

    def test_ellipsis_batch_error(self, device):
        source = NestedTensor([torch.randn(2, 3, device=device), torch.randn(4, 3, device=device)], ragged_dims=(0,))
        weights = torch.randn(3, 1, 3, 5, device=device)
        with pytest.raises(RuntimeError, match="broadcast|Shape mismatch"):
            torch.einsum("...c,...cd->...d", source, weights)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_batched_ellipsis_compiled_gradients(self, device, batch_first):
        compiled = torch.compile(
            lambda a, av, weight: torch.einsum("...c,...cd->...d", a.packed_like(av), weight).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 4), (0, 5)):
            source = NestedTensor(
                [torch.empty(n, 3, device=device) for n in lengths], ragged_dims=(0,), batch_first=batch_first
            )
            values = torch.randn_like(source.values(), requires_grad=True)
            weight_shape = (2, 1, 3, 4) if batch_first else (1, 2, 3, 4)
            weights = torch.randn(*weight_shape, device=device, requires_grad=True)
            actual = compiled(source, values, weights)
            actual_gradients = torch.autograd.grad(actual.sum(), (values, weights))
            parts = values.split(lengths)
            references = [
                torch.einsum("xc,cd->xd", part, weights[index, 0] if batch_first else weights[0, index])
                for index, part in enumerate(parts)
            ]
            reference = torch.cat(references)
            torch.testing.assert_close(actual, reference)
            for gradient, expected in zip(actual_gradients, torch.autograd.grad(reference.sum(), (values, weights))):
                torch.testing.assert_close(gradient, expected)

    def test_zero_static_contraction_empty_batch(self, device):
        parts = [torch.empty(n, 0, device=device, requires_grad=True) for n in (0, 4)]
        source = NestedTensor(parts, ragged_dims=(0,))
        weight = torch.empty(0, 3, device=device, requires_grad=True)
        output = torch.einsum("...c,cd->...d", source, weight)
        gradients = torch.autograd.grad(output.sum(), [*parts, weight])
        torch.testing.assert_close(output.values(), torch.zeros(4, 3, device=device))
        for gradient in gradients:
            assert gradient.numel() == 0
        empty = NestedTensor.from_packed(
            torch.empty(0, 3, device=device),
            torch.tensor([0]),
            torch.empty(0, 2, dtype=torch.long),
            permutation=(0, 1),
            ragged_dims=(0,),
            outer_size=torch.Size((0, 0, 3)),
            packed_sizes=(),
            element_shapes=(),
            validate=False,
        )
        output = torch.einsum("...c,cd->...d", empty, torch.empty(3, 4, device=device))
        assert output.shape == (0, 0, 4) and output.values().shape == (0, 4)

    def test_fake_metadata_without_data_reads(
        self,
    ):
        from torch._subclasses.fake_tensor import FakeTensorMode

        source = NestedTensor([torch.empty(2, 3), torch.empty(4, 3)], ragged_dims=(0,))
        with FakeTensorMode() as mode:
            fake = mode.from_tensor(source)
            weights = torch.empty(3, 5, device="cpu")
            output = torch.einsum("...c,cd->...d", fake, weights)
        assert output.shape == (2, 4, 5) and output.values().shape == (6, 5)
        assert output.ragged_dims == (0,)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("layout", ["sample_first", "permuted_static", "permuted_ragged"])
    @pytest.mark.parametrize("dense_weight", [False, True])
    def test_mapped_row_parameter_gradients(self, device, batch_first, layout, dense_weight):
        shapes, ragged = {
            "sample_first": ([(2, 0), (2, 4)], (1,)),
            "permuted_static": ([(0, 2), (4, 2)], (0,)),
            "permuted_ragged": ([(2, 0), (2, 4)], (1, 0)),
        }[layout]
        parts = [torch.randn(*shape, 3, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        if layout == "permuted_static":
            source = NestedTensor(
                [part.transpose(-1, -2) for part in parts], ragged_dims=ragged, batch_first=batch_first
            )
            batch_axis = 0 if batch_first else 1
            physical_order = (0, 2, 1)
            logical = [dim if dim < batch_axis else dim + 1 for dim in physical_order]
            logical.insert(batch_axis, batch_axis)
            source = source.permute(*logical)
            assert source.packed_dim_order != (0, 1, 2)
        else:
            source = NestedTensor(parts, ragged_dims=ragged, batch_first=batch_first)
        if dense_weight:
            batch_axis = 0 if batch_first else 1
            prefix = [1] * 3
            prefix[batch_axis] = len(parts)
            weights = torch.randn(*prefix, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
            weight_parts = [weights.select(batch_axis, index).reshape(3, 4) for index in range(len(parts))]
            leaves = [*parts, weights]
        else:
            weight_parts = [
                torch.randn(*shape, 3, 4, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes
            ]
            weights = NestedTensor(weight_parts, ragged_dims=ragged, batch_first=batch_first)
            leaves = [*parts, *weight_parts]
        references = [torch.einsum("...c,...cd->...d", part, weight) for part, weight in zip(parts, weight_parts)]
        cotangents = [torch.randn_like(value) for value in references]
        cotangent = NestedTensor(cotangents, ragged_dims=ragged, batch_first=batch_first)
        output = torch.einsum("...c,...cd->...d", source, weights)
        gradients = torch.autograd.grad((output * cotangent).sum(), leaves)
        expected = NestedTensor(references, ragged_dims=ragged, batch_first=batch_first)
        assert output.ragged_dims == ragged and output.batch_first is batch_first
        torch.testing.assert_close(output.element_sizes(), expected.element_sizes())
        torch.testing.assert_close(output.values(), expected.values())
        reference = sum((value * cot).sum() for value, cot in zip(references, cotangents))
        for gradient, expected_gradient in zip(gradients, torch.autograd.grad(reference, leaves)):
            torch.testing.assert_close(gradient, expected_gradient, atol=1e-12, rtol=1e-10)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_nonleading_ragged_fullgraph_parameter_gradients(self, device, batch_first):
        compiled = torch.compile(
            lambda a, av, b, bv: torch.einsum("...c,...cd->...d", a.packed_like(av), b.packed_like(bv)).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 4), (0, 5)):
            a = NestedTensor(
                [torch.empty(2, n, 3, device=device) for n in lengths], ragged_dims=(1,), batch_first=batch_first
            )
            b = NestedTensor(
                [torch.empty(2, n, 3, 4, device=device) for n in lengths], ragged_dims=(1,), batch_first=batch_first
            )
            av, bv = torch.randn_like(a.values(), requires_grad=True), torch.randn_like(b.values(), requires_grad=True)
            output = compiled(a, av, b, bv)
            gradients = torch.autograd.grad(output.sum(), (av, bv))
            reference = torch.einsum("tsc,tscd->tsd", av, bv)
            torch.testing.assert_close(output, reference)
            for actual, expected in zip(gradients, torch.autograd.grad(reference.sum(), (av, bv))):
                torch.testing.assert_close(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_permuted_fullgraph_dense_parameter_vjps(self, device, batch_first):
        compiled = torch.compile(
            lambda a, av, w: torch.einsum("...c,...cd->...d", a.packed_like(av), w).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 4), (0, 5)):
            source = NestedTensor(
                [torch.empty(n, 3, 2, device=device) for n in lengths], ragged_dims=(0,), batch_first=batch_first
            )
            source = source.permute(0, 1, 3, 2)
            assert source.packed_dim_order == (0, 2, 1)
            values = torch.randn_like(source.values(), requires_grad=True)
            batch_axis = 0 if batch_first else 1
            prefix = [1, 1, 1]
            prefix[batch_axis] = 2
            weights = torch.randn(*prefix, 3, 4, device=device, requires_grad=True)
            output = compiled(source, values, weights)
            gradients = torch.autograd.grad(output.sum(), (values, weights))
            parts = values.split(lengths)
            references = [
                torch.einsum("nsc,cd->nsd", part.transpose(1, 2), weights.select(batch_axis, index).reshape(3, 4))
                for index, part in enumerate(parts)
            ]
            reference = torch.cat(references)
            torch.testing.assert_close(output, reference)
            for gradient, expected in zip(gradients, torch.autograd.grad(reference.sum(), (values, weights))):
                torch.testing.assert_close(gradient, expected)


class TestPackedMixedBroadcast:

    def test_different_ragged_axes_view_gradients(self, device):
        parts = [torch.randn(length, 1, device=device, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        source = NT(parts)
        first, second = torch.broadcast_tensors(source, source.transpose(-1, -2))
        actual = first.transpose(-1, -2).unbind() + second.transpose(-1, -2).unbind()
        pairs = [torch.broadcast_tensors(part, part.transpose(-1, -2)) for part in parts]
        expected = [pair[index].transpose(-1, -2) for index in range(2) for pair in pairs]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )

    @pytest.mark.parametrize("from_packed", [False, True])
    @pytest.mark.parametrize("lengths", [(3, 5), (0, 5), (3, 3)])
    def test_sequence_tokens_batch_row_mask(self, device, from_packed, lengths):
        parts = [torch.randn(length, 7, device=device, dtype=torch.float64, requires_grad=True) for length in lengths]
        token_parts = [torch.arange(length, device=device) % 7 for length in lengths]
        input = NestedTensor(parts, ragged_dims=(0,))
        tokens = NestedTensor(token_parts, ragged_dims=(0,)).unsqueeze(-1)
        if from_packed:
            input = input.packed_with_lengths(input.values(), torch.tensor(lengths))
            tokens = tokens.packed_with_lengths(tokens.values(), torch.tensor(lengths))
        row_mask = torch.tensor([True, False], device=device).reshape(2, 1, 1)

        actual = torch.broadcast_tensors(input, tokens, row_mask)
        selected = -actual[0].gather(-1, actual[1][..., :1]).squeeze(-1)
        loss = selected.masked_fill(~actual[2][..., 0], 0).sum()
        gradients = torch.autograd.grad(loss, parts, retain_graph=True)

        references = [
            torch.broadcast_tensors(part, token[:, None], row_mask[index])
            for index, (part, token) in enumerate(zip(parts, token_parts))
        ]
        for operand_index, output in enumerate(actual):
            assert output.ragged_dims == (0,)
            assert output.element_sizes().tolist() == [[length, 7] for length in lengths]
            for index, reference in enumerate(references):
                torch.testing.assert_close(output[index], reference[operand_index])
        reference_loss = sum(
            -part.gather(-1, token[:, None]).sum() * row_mask[index, 0, 0]
            for index, (part, token) in enumerate(zip(parts, token_parts))
        )
        for gradient, reference in zip(gradients, torch.autograd.grad(reference_loss, parts)):
            torch.testing.assert_close(gradient, reference)

    @pytest.mark.parametrize("from_packed", [False, True])
    @pytest.mark.parametrize("batch_first", [False, True])
    def test_sampled_dense_gradients(self, device, from_packed, batch_first):
        lengths = (3, 5)
        parts = [
            torch.randn(3, length, 1, device=device, dtype=torch.float64, requires_grad=True) for length in lengths
        ]
        input = NestedTensor(parts, ragged_dims=(1,), batch_first=batch_first, padding_value=-7, mask_value=False)
        row_bias = torch.randn(2, 1, 1, 1, device=device, dtype=torch.float64, requires_grad=True)
        head_bias = torch.randn(1, 3, 1, 7, device=device, dtype=torch.float64, requires_grad=True)
        scalar = torch.randn((), device=device, dtype=torch.float64, requires_grad=True)
        if not batch_first:
            row_bias = row_bias.transpose(0, 1)
            head_bias = head_bias.transpose(0, 1)
        if from_packed:
            # Keep the non-leading declared ragged layout but omit cached Python element shapes.
            input = NestedTensor.from_packed(
                input.values(),
                input.packed_offsets(),
                input.element_sizes(),
                permutation=input.packed_dim_order,
                ragged_dims=input.ragged_dims,
                batch_first=input.batch_first,
                padding_value=input.padding_value,
                mask_value=input.mask_value,
                outer_size=input.shape,
                validate=False,
                materialize_python_metadata=False,
            )

        output = torch.broadcast_tensors(scalar, row_bias, input, head_bias)
        loss = sum((index + 1) * values.square().sum() for index, values in enumerate(output))
        gradients = torch.autograd.grad(loss, (*parts, scalar, row_bias, head_bias), retain_graph=True)

        references = [
            torch.broadcast_tensors(
                scalar,
                row_bias[index] if batch_first else row_bias[:, index],
                part,
                head_bias[0] if batch_first else head_bias[:, 0],
            )
            for index, part in enumerate(parts)
        ]
        for operand_index, values in enumerate(output):
            assert values.ragged_dims == (1,)
            assert values.padding_value == -7 and values.mask_value is False
            assert values.element_sizes().tolist() == [[3, length, 7] for length in lengths]
            torch.testing.assert_close(
                values.unbind(0 if batch_first else 1), [reference[operand_index] for reference in references]
            )
        reference_loss = sum(
            sum((index + 1) * value.square().sum() for index, value in enumerate(reference)) for reference in references
        )
        for gradient, reference in zip(
            gradients, torch.autograd.grad(reference_loss, (*parts, scalar, row_bias, head_bias))
        ):
            torch.testing.assert_close(gradient, reference)

    def test_nested_operands_keep_configuration(self, device):
        parts = [torch.randn(length, 4, device=device) for length in (3, 5)]
        first = NestedTensor(parts, ragged_dims=(0,), padding_value=-3, mask_value=False)
        second = NestedTensor([part[:, :1] for part in parts], ragged_dims=(0,), padding_value=5, mask_value=True)
        actual = torch.broadcast_tensors(first, second, torch.tensor(2.0, device=device))
        assert actual[0].padding_value == -3 and actual[0].mask_value is False
        assert actual[1].padding_value == 5 and actual[1].mask_value is True
        assert actual[2].padding_value == -3 and actual[2].mask_value is False
        for input, output in zip((first, second), actual[:2]):
            for index in range(2):
                torch.testing.assert_close(output[index], input[index].expand_as(first[index]))

    def test_ambiguous_dense_operand_retains_error(self, device):
        input = NestedTensor([torch.randn(2, length, 5, device=device) for length in (3, 5)], ragged_dims=(1,))
        ambiguous = torch.randn(2, 1, 5, device=device)
        with pytest.raises(NotImplementedError, match="ambiguous"):
            torch.broadcast_tensors(input, ambiguous)

    def test_nested_outer_grid(self, device):
        parts = [torch.randn(length, 2, device=device, dtype=torch.float64, requires_grad=True) for length in (3, 5)]
        input = NestedTensor(parts, ragged_dims=(0,))
        left, right = torch.broadcast_tensors(input.unsqueeze(1), input.unsqueeze(2))
        gradients = torch.autograd.grad((left * right).sum(), parts, retain_graph=True)
        assert left.ragged_dims == (0, 1) and right.ragged_dims == (0, 1)
        assert left.element_sizes().tolist() == [[3, 3, 2], [5, 5, 2]]
        references = [torch.broadcast_tensors(part[None], part[:, None]) for part in parts]
        reference_loss = sum((lhs * rhs).sum() for lhs, rhs in references)
        for actual, reference in zip(gradients, torch.autograd.grad(reference_loss, parts)):
            torch.testing.assert_close(actual, reference)
        for index, (lhs, rhs) in enumerate(references):
            torch.testing.assert_close(left[index], lhs)
            torch.testing.assert_close(right[index], rhs)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_tensor_backed_mixed_broadcast_fullgraph(self, device):
        parts = [torch.randn(length, 7, device=device) for length in (3, 5)]
        input = NestedTensor(parts, ragged_dims=(0,))
        input = input.packed_with_lengths(input.values(), torch.tensor([3, 5]))
        tokens = NestedTensor([torch.arange(length, device=device) % 7 for length in (3, 5)], ragged_dims=(0,))
        tokens = tokens.unsqueeze(-1).packed_with_lengths(tokens.values()[:, None], torch.tensor([3, 5]))
        mask = torch.tensor([True, False], device=device).reshape(2, 1, 1)

        def forward(input, tokens, mask):
            return tuple(value.values() for value in torch.broadcast_tensors(input, tokens, mask))

        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        actual = compiled(input, tokens, mask)
        expected = forward(input, tokens, mask)
        for output, reference in zip(actual, expected):
            torch.testing.assert_close(output, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("from_packed", [False, True])
    def test_operand_order_broadcast(self, device, from_packed):
        lengths = (3, 4)
        first_parts = [
            torch.randn(1, length, 5, device=device, dtype=torch.float64, requires_grad=True) for length in lengths
        ]
        second_parts = [
            torch.randn(3, length, 5, device=device, dtype=torch.float64, requires_grad=True) for length in lengths
        ]
        first = NestedTensor(first_parts, ragged_dims=(1,))
        second = NestedTensor(second_parts, ragged_dims=(1,))
        dense = torch.randn(2, 1, 5, device=device, dtype=torch.float64, requires_grad=True)
        if from_packed:

            def tensor_layout(input):
                return NestedTensor.from_packed(
                    input.values(),
                    input.packed_offsets(),
                    input.element_sizes(),
                    permutation=input.packed_dim_order,
                    ragged_dims=input.ragged_dims,
                    batch_first=input.batch_first,
                    outer_size=input.shape,
                    validate=False,
                    materialize_python_metadata=False,
                )

            first, second = tensor_layout(first), tensor_layout(second)

        inputs = (first, second, dense)
        leaves = (*first_parts, *second_parts, dense)
        references = [
            torch.broadcast_tensors(lhs, rhs, dense[index])
            for index, (lhs, rhs) in enumerate(zip(first_parts, second_parts))
        ]
        reference_loss = sum(
            sum((index + 1) * value.square().sum() for index, value in enumerate(values)) for values in references
        )
        reference_gradients = torch.autograd.grad(reference_loss, leaves, retain_graph=True)
        for order in itertools.permutations(range(3)):
            outputs = torch.broadcast_tensors(*(inputs[index] for index in order))
            canonical = tuple(outputs[order.index(index)] for index in range(3))
            loss = sum((index + 1) * values.square().sum() for index, values in enumerate(canonical))
            gradients = torch.autograd.grad(loss, leaves, retain_graph=True)
            for operand_index, output in enumerate(canonical):
                assert output.ragged_dims == (1,)
                assert output.element_sizes().tolist() == [[3, length, 5] for length in lengths]
                for element_index, values in enumerate(references):
                    torch.testing.assert_close(output[element_index], values[operand_index])
            for actual, expected in zip(gradients, reference_gradients):
                torch.testing.assert_close(actual, expected)

        if from_packed:

            def forward(first, second, dense):
                return tuple(output.values() for output in torch.broadcast_tensors(first, second, dense))

            compiled = torch.compile(forward, backend="eager", fullgraph=True)
            for lhs, rhs in ((first, second), (second, first)):
                outputs = compiled(lhs, rhs, dense)
                for actual, expected in zip(outputs, forward(lhs, rhs, dense)):
                    torch.testing.assert_close(actual, expected)


_NARROW_LAYOUTS = [
    pytest.param(((2, 2, 4), (3, 3, 4)), (0, 1), 0, id="square-outer"),
    pytest.param(((2, 2, 4), (3, 3, 4)), (0, 1), 1, id="square-inner"),
    pytest.param(((2, 4, 3), (3, 2, 3)), (0, 1), 0, id="rectangular-outer"),
    pytest.param(((2, 4, 3), (3, 2, 3)), (0, 1), 1, id="rectangular-inner"),
    pytest.param(((2, 2, 3, 4), (2, 3, 2, 4)), (1, 2), 1, id="nonleading-outer"),
    pytest.param(((2, 2, 3, 4), (2, 3, 2, 4)), (1, 2), 2, id="nonleading-inner"),
    pytest.param(((2, 3, 4), (3, 2, 4)), (1, 0), 0, id="reversed-inner"),
    pytest.param(((2, 3, 4), (3, 2, 4)), (1, 0), 1, id="reversed-outer"),
    pytest.param(((2, 3, 2, 4), (3, 2, 3, 4)), (0, 1, 2), 0, id="three-level-outer"),
    pytest.param(((2, 3, 2, 4), (3, 2, 3, 4)), (0, 1, 2), 1, id="three-level-middle"),
    pytest.param(((2, 3, 2, 4), (3, 2, 3, 4)), (0, 1, 2), 2, id="three-level-inner"),
]


def _narrow_elements(shapes, device):
    return tuple(
        (
            torch.arange(math.prod(shape), device=device, dtype=torch.float64).reshape(shape) + 1000 * index
        ).requires_grad_()
        for index, shape in enumerate(shapes)
    )


def _assert_narrow_structure(output, expected, ragged):
    shapes = [tuple(value.shape) for value in expected]
    assert output.element_sizes().tolist() == [list(shape) for shape in shapes]
    assert output.ragged_dims == ragged
    counts = [math.prod(shape[dim] for dim in ragged) for shape in shapes]
    assert output.packed_offsets().tolist() == [0, *accumulate(counts)]
    parents = [1] * len(shapes)
    for level, dim in enumerate(ragged):
        widths = [shape[dim] for shape, count in zip(shapes, parents) for _ in range(count)]
        assert output.ragged_level_offsets(level).tolist() == [0, *accumulate(widths)]
        parents = [count * shape[dim] for count, shape in zip(parents, shapes)]


def _check_narrow(shapes, ragged, element_dim, device, start, length, *, batch_first=True, method=False):
    inputs = _narrow_elements(shapes, device)
    references = tuple(value.detach().clone().requires_grad_() for value in inputs)
    source = NT(inputs, ragged_dims=ragged, batch_first=batch_first)
    dim = element_dim + 1 if batch_first or element_dim > 0 else element_dim
    output = source.narrow(dim, start, length) if method else torch.narrow(source, dim, start, length)
    expected = tuple(value.narrow(element_dim, start, length) for value in references)
    actual = output.unbind(0 if batch_first else 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _assert_narrow_structure(output, expected, ragged)
    assert output.packed_dim_order == source.packed_dim_order
    assert output.batch_first is batch_first
    weights = tuple(
        torch.arange(1, value.numel() + 1, device=device, dtype=value.dtype).reshape_as(value) for value in expected
    )
    loss = sum((value * weight).sum() for value, weight in zip(actual, weights))
    reference_loss = sum((value * weight).sum() for value, weight in zip(expected, weights))
    observed = torch.autograd.grad(loss, inputs)
    wanted = torch.autograd.grad(reference_loss, references)
    torch.testing.assert_close(observed, wanted, rtol=0, atol=0)


class _RepeatTensor(NestedTensor):
    pass


def _repeat_leaf(shapes, *, ragged_dims, batch_first=True):
    template = NestedTensor(
        [torch.empty(shape) for shape in shapes],
        ragged_dims=ragged_dims,
        batch_first=batch_first,
    )
    values = torch.randn_like(template.values(), requires_grad=True)
    return template.packed_like(values), values


def _repeat_elements(source: NestedTensor, repeats: int) -> list[torch.Tensor]:
    return [part for part in source.unbind(0 if source.batch_first else 1) for _ in range(repeats)]


class TestBatchRepeat:

    def test_entries(self):
        source, values = _repeat_leaf(((2, 3), (0, 3), (5, 3)), ragged_dims=(0,))
        expected = NestedTensor(_repeat_elements(source, 3), ragged_dims=(0,))

        function_output = torch.repeat_interleave(source, 3, dim=0)
        method_output = source.repeat_interleave(3, dim=0)
        batch_output = source.repeat_batch(3)

        assert_close(function_output, expected)
        assert_close(method_output, expected)
        assert_close(batch_output, expected)
        assert function_output.ragged_dims == source.ragged_dims
        grad = torch.autograd.grad(function_output.values().square().sum(), values)[0]
        assert_close(grad, 6 * values)

    def test_batch_dimension(self):
        source, values = _repeat_leaf(((2, 3), (4, 3)), ragged_dims=(0,), batch_first=False)
        expected = NestedTensor(_repeat_elements(source, 2), ragged_dims=(0,), batch_first=False)

        output = torch.repeat_interleave(source, 2, dim=1)
        negative_dim_output = torch.repeat_interleave(source, 2, dim=-2)

        assert_close(output, expected)
        assert_close(negative_dim_output, expected)
        assert output.shape == torch.Size((4, 4, 3))
        grad = torch.autograd.grad(output.values().sum(), values)[0]
        assert_close(grad, torch.full_like(values, 2))

    def test_ragged(self):
        source, values = _repeat_leaf(((2, 3, 4), (1, 4, 4)), ragged_dims=(1, 0))
        expected = NestedTensor(_repeat_elements(source, 2), ragged_dims=(1, 0))

        output = torch.repeat_interleave(source, 2, dim=0)

        assert_close(output, expected)
        assert output.shape == expected.shape
        assert output.ragged_dims == (1, 0)
        grad = torch.autograd.grad(output.values().square().sum(), values)[0]
        assert_close(grad, 4 * values)

    def test_counts(self):
        source = NestedTensor([torch.randn(2, 3), torch.randn(4, 3)], ragged_dims=(0,))

        empty = torch.repeat_interleave(source, 0, dim=0)
        counted = torch.repeat_interleave(source, torch.tensor([0, 2]), dim=0)

        assert len(empty) == 0
        assert empty.values().shape == (0, 3)
        assert_close(counted, NestedTensor([source[1], source[1]], ragged_dims=(0,)))

    def test_static(self):
        source = NestedTensor([torch.randn(2, 3), torch.randn(2, 3)])

        output = torch.repeat_interleave(source, 2, dim=0)

        assert_close(output, NestedTensor(_repeat_elements(source, 2)))

    def test_errors(self):
        source = NestedTensor([torch.randn(2, 3), torch.randn(4, 3)], ragged_dims=(0,))

        with pytest.raises(RuntimeError, match="Repeats must be non-negative"):
            torch.repeat_interleave(source, -1, dim=0)
        with pytest.raises(NotImplementedError, match="dtype"):
            torch.repeat_interleave(source, torch.tensor([2.5, 1.5]), dim=0)
        with pytest.raises(RuntimeError, match="same size as input along dim 0"):
            torch.repeat_interleave(source, torch.tensor([1, 2, 3]), dim=0)
        with pytest.raises(RuntimeError, match="Invalid output_size"):
            torch.repeat_interleave(source, torch.tensor([2, 1]), dim=0, output_size=9)

    def test_fake(self):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")
        source = NestedTensor(
            [torch.empty(2, 3, 4), torch.empty(1, 4, 4)],
            ragged_dims=(1, 0),
        )

        with fake_tensor_mod.FakeTensorMode() as mode:
            output = torch.repeat_interleave(mode.from_tensor(source), 2, dim=0)

        assert fake_tensor_mod.is_fake(output.values())
        assert output.shape == (4, 2, 4, 4)
        assert output.ragged_dims == (1, 0)

    def test_subclass(self):
        source = _RepeatTensor(
            [torch.randn(2, 3), torch.randn(4, 3)],
            ragged_dims=(0,),
        )
        eager_output = source.repeat_batch(2)

        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")
        with fake_tensor_mod.FakeTensorMode() as mode:
            fake_output = mode.from_tensor(source).repeat_batch(2)

        assert type(eager_output) is _RepeatTensor
        assert type(fake_output) is _RepeatTensor
        assert_close(eager_output, NestedTensor(_repeat_elements(source, 2), ragged_dims=(0,)))
        assert fake_tensor_mod.is_fake(fake_output.values())
        assert fake_output.shape == eager_output.shape

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("entry", ["repeat-batch", "torch"])
    def test_compiled_subclass(self, entry):
        template = _RepeatTensor(
            [torch.empty(2, 3), torch.empty(4, 3)],
            ragged_dims=(0,),
        )
        values = torch.randn_like(template.values())
        source = template.packed_like(values)
        expected = NestedTensor(_repeat_elements(source, 2), ragged_dims=(0,))

        def repeat(input_):
            if entry == "repeat-batch":
                return input_.repeat_batch(2)
            return torch.repeat_interleave(input_, 2, dim=0)

        output = torch.compile(repeat, backend="aot_eager", fullgraph=True, dynamic=True)(source)

        assert type(output) is _RepeatTensor
        assert_close(output, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("outside_loss", [False, True])
    def test_compiled_gradient(self, outside_loss):
        source, values = _repeat_leaf(((2, 3, 4), (1, 4, 4)), ragged_dims=(1, 0))

        def repeat(input_):
            output = input_.repeat_batch(2)
            return output if outside_loss else output.values().square().sum()

        compiled = torch.compile(
            repeat,
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        output = compiled(source)
        loss = output.square().sum() if outside_loss else output
        loss.backward()

        assert_close(values.grad, 4 * values)


def _logical_dim(element_dim: int, batch_first: bool) -> int:
    if batch_first or element_dim > 0:
        return element_dim + 1
    return element_dim


def _gather_build_indices(shapes, element_dim, *, seed=0, index_shapes=None):
    generator = torch.Generator().manual_seed(seed)
    indices = []
    for shape, index_shape in zip(shapes, index_shapes or shapes):
        extent = shape[element_dim]
        if extent == 0:
            indices.append(torch.zeros(index_shape, dtype=torch.long))
        else:
            indices.append(torch.randint(0, extent, tuple(index_shape), generator=generator))
    return indices


def _gather_select_index(shapes, element_dim):
    extent = min(shape[element_dim] for shape in shapes)
    return torch.tensor(list(reversed(range(min(extent, 2)))), dtype=torch.long)


def _assert_elements(output, expected):
    if isinstance(output, NT):
        output = output.unbind(0 if output.batch_first or output.ndim == 1 else 1)
    assert len(output) == len(expected)
    for actual, reference in zip(output, expected):
        assert actual.shape == reference.shape
        torch.testing.assert_close(actual, reference)


def _gather_projected_case():
    sampled = NT(
        [torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.randn(2, 2, 4)],
        ragged_dims=(1,),
    )
    rows = sampled.values().shape[0]
    tail = torch.arange(float(rows * 2 * 6)).reshape(rows, 2, 6)
    return sampled.packed_with_static_tail(tail)


def _gather_cross_topology_row_case(truth_lengths, selected_rows, *, prefix=2, requires_grad=True):
    elements = [torch.randn(prefix, length, 3, requires_grad=requires_grad) for length in truth_lengths]
    return elements, NT(elements, ragged_dims=(1,)), NT(selected_rows, ragged_dims=(0,))


_GATHER_CASES = [
    ("leading-ragged", [(3, 4), (5, 4), (2, 4)], 0, {}),
    ("trailing-ragged", [(4, 3), (4, 5), (4, 2)], 1, {"ragged_dims": (1,)}),
    ("multi-ragged-inner", [(3, 4, 2), (5, 2, 2), (2, 3, 2)], 1, {"ragged_dims": (0, 1)}),
    ("multi-ragged-outer", [(3, 4, 2), (5, 2, 2), (2, 3, 2)], 0, {"ragged_dims": (0, 1)}),
    ("static-tail", [(2, 3, 4), (2, 5, 4), (2, 2, 4)], 2, {"ragged_dims": (1,)}),
    ("batch-second", [(3, 4), (5, 4), (2, 4)], 0, {"batch_first": False}),
    ("empty-segment", [(1,), (0,), (4,)], 0, {"ragged_dims": (0,)}),
]


def _gather_cases_named(*names):
    return [case for case in _GATHER_CASES if case[0] in names]


def _gather_case_params(cases=None):
    cases = _GATHER_CASES if cases is None else cases
    return pytest.mark.parametrize(
        ("case_id", "shapes", "element_dim", "metadata"),
        cases,
        ids=[case[0] for case in cases],
    )


class TestGather:

    @_gather_case_params(
        _gather_cases_named(
            "leading-ragged",
            "trailing-ragged",
            "multi-ragged-inner",
            "multi-ragged-outer",
            "static-tail",
            "batch-second",
            "empty-segment",
        )
    )
    def test_gather(self, case_id, shapes, element_dim, metadata):
        elements = _element_values(shapes)
        indices = _gather_build_indices(shapes, element_dim)
        dim = _logical_dim(element_dim, metadata.get("batch_first", True))

        output = torch.gather(NT(elements, **metadata), dim, NT(indices, **metadata))

        _assert_elements(
            output,
            [torch.gather(element, element_dim, index) for element, index in zip(elements, indices)],
        )

    @_gather_case_params(_gather_cases_named("leading-ragged", "trailing-ragged", "batch-second"))
    def test_take_along_dim(self, case_id, shapes, element_dim, metadata):
        elements = _element_values(shapes)
        indices = _gather_build_indices(shapes, element_dim)
        dim = _logical_dim(element_dim, metadata.get("batch_first", True))

        output = torch.take_along_dim(NT(elements, **metadata), NT(indices, **metadata), dim=dim)

        _assert_elements(
            output,
            [torch.take_along_dim(element, index, dim=element_dim) for element, index in zip(elements, indices)],
        )

    @_gather_case_params(_gather_cases_named("leading-ragged", "multi-ragged-outer", "static-tail", "batch-second"))
    def test_index_select(self, case_id, shapes, element_dim, metadata):
        elements = _element_values(shapes)
        index = _gather_select_index(shapes, element_dim)
        dim = _logical_dim(element_dim, metadata.get("batch_first", True))

        output = torch.index_select(NT(elements, **metadata), dim, index)

        _assert_elements(
            output,
            [torch.index_select(element, element_dim, index) for element in elements],
        )

    def test_method_forms(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        elements = _element_values(shapes)
        indices = _gather_build_indices(shapes, 0)
        nested, index = NT(elements), NT(indices)

        _assert_elements(
            nested.gather(1, index),
            [torch.gather(element, 0, idx) for element, idx in zip(elements, indices)],
        )
        _assert_elements(
            torch.gather(nested, 1, index, sparse_grad=True),
            [torch.gather(element, 0, idx, sparse_grad=True) for element, idx in zip(elements, indices)],
        )
        _assert_elements(
            nested.take_along_dim(index, dim=1),
            [torch.take_along_dim(element, idx, dim=0) for element, idx in zip(elements, indices)],
        )
        selected = torch.tensor([1, 0])
        _assert_elements(
            nested.index_select(1, selected),
            [torch.index_select(element, 0, selected) for element in elements],
        )

    def test_projected_layout(self):
        projected = _gather_projected_case()
        elements = list(projected)
        shapes = [tuple(element.shape) for element in elements]
        indices = _gather_build_indices(shapes, 1)
        index = NT(indices, ragged_dims=(1,))
        selected = _gather_select_index(shapes, 1)

        _assert_elements(
            torch.gather(projected, 2, index),
            [torch.gather(element, 1, idx) for element, idx in zip(elements, indices)],
        )
        _assert_elements(
            torch.take_along_dim(projected, index, dim=2),
            [torch.take_along_dim(element, idx, dim=1) for element, idx in zip(elements, indices)],
        )
        _assert_elements(
            torch.index_select(projected, 2, selected),
            [torch.index_select(element, 1, selected) for element in elements],
        )

    def test_index_output_shape(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        index_shapes = [(2, 2), (6, 2), (1, 2)]
        elements = _element_values(shapes)
        indices = _gather_build_indices(shapes, 0, index_shapes=index_shapes)

        output = torch.gather(NT(elements), 1, NT(indices))

        _assert_elements(
            output,
            [torch.gather(element, 0, index) for element, index in zip(elements, indices)],
        )

    def test_segment_local_bounds(self):
        elements = [torch.arange(12.0).reshape(3, 4), torch.arange(8.0).reshape(2, 4) + 100]
        indices = [torch.full((3, 4), 2, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long)]

        output = torch.gather(NT(elements), 1, NT(indices))

        _assert_elements(
            output,
            [torch.gather(element, 0, index) for element, index in zip(elements, indices)],
        )

    @pytest.mark.parametrize("bad_index", [-1, 2])
    def test_ragged_bounds(self, bad_index):
        elements = [torch.zeros(3, 4), torch.zeros(2, 4)]
        indices = [torch.zeros(3, 4, dtype=torch.long), torch.full((2, 4), bad_index, dtype=torch.long)]

        with pytest.raises(IndexError, match="out of bounds"):
            torch.gather(NT(elements), 1, NT(indices))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend,bad_index", [(None, -1), (None, 2), ("aot_eager", 2), ("inductor", 2)])
    @pytest.mark.parametrize(
        "operation", [torch.index_select, torch.Tensor.index_select, torch.ops.aten.index_select.default]
    )
    def test_index_select_bounds(self, backend, operation, bad_index):
        elements = [torch.zeros(2, 4), torch.ones(3, 4)]

        def call(input_, index):
            return operation(input_, 1, index)

        if backend is not None:
            call = torch.compile(call, backend=backend, fullgraph=True)

        with pytest.raises(IndexError if backend is None else RuntimeError, match="out of bounds"):
            call(NT(elements, ragged_dims=(0,)), torch.tensor([bad_index]))

    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_batch_index_error(self, operation):
        elements = [torch.zeros(3, 4), torch.zeros(2, 4)]
        indices = [torch.zeros(3, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long)]

        with pytest.raises(ValueError, match="batch dimension"):
            if operation == "gather":
                torch.gather(NT(elements), 0, NT(indices))
            else:
                torch.take_along_dim(NT(elements), NT(indices), dim=0)

    def test_nested_index_batch_lengths_must(self):
        elements = [torch.zeros(3, 4), torch.zeros(2, 4)]
        indices = [torch.zeros(3, 4, dtype=torch.long)]

        with pytest.raises(ValueError, match="batch length mismatch"):
            torch.gather(NT(elements), 1, NT(indices))

    def test_out_of_range_index_raises(self):
        bases = [torch.zeros(2, 4), torch.full((3, 4), 100.0)]
        indices = [torch.full((1, 4), 2, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long)]
        message = r"gather: index 2 is out of bounds for dimension 1 with size 2"
        with pytest.raises(IndexError, match=message):
            torch.gather(NT(bases), 1, NT(indices))

    def test_gather_gradient_matches_dense_reference(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        elements = [element.requires_grad_() for element in _element_values(shapes)]
        indices = _gather_build_indices(shapes, 0)

        torch.gather(NT(elements), 1, NT(indices)).values().sum().backward()

        for element, index in zip(elements, indices):
            reference = element.detach().clone().requires_grad_()
            torch.gather(reference, 0, index).sum().backward()
            torch.testing.assert_close(element.grad, reference.grad)

    def test_take_along_dim_gradient_parity(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        elements = [element.requires_grad_() for element in _element_values(shapes)]
        indices = _gather_build_indices(shapes, 0)

        torch.take_along_dim(NT(elements), NT(indices), dim=1).values().sum().backward()

        for element, index in zip(elements, indices):
            reference = element.detach().clone().requires_grad_()
            torch.take_along_dim(reference, index, dim=0).sum().backward()
            torch.testing.assert_close(element.grad, reference.grad)

    def test_index_select_gradient_parity(self):
        elements = [element.requires_grad_() for element in _element_values([(3, 4), (5, 4), (2, 4)])]
        index = torch.tensor([1, 0])

        torch.index_select(NT(elements), 1, index).values().sum().backward()

        for element in elements:
            reference = element.detach().clone().requires_grad_()
            torch.index_select(reference, 0, index).sum().backward()
            torch.testing.assert_close(element.grad, reference.grad)

    @pytest.mark.parametrize("transpose", [False, True])
    def test_repeated_batch_gradients(self, transpose):
        elements = [element.requires_grad_() for element in _element_values([(3, 4), (5, 4), (2, 4)])]

        output = torch.index_select(NT(elements), 0, torch.tensor([2, 0, 2]))
        if transpose:
            output = output.transpose(-1, -2)
        output.values().sum().backward()

        torch.testing.assert_close(elements[2].grad, torch.full((2, 4), 2.0))
        torch.testing.assert_close(elements[0].grad, torch.ones(3, 4))
        torch.testing.assert_close(elements[1].grad, torch.zeros(5, 4))

    @pytest.mark.usefixtures("isolated_compiler")
    def test_gather_fullgraph(self):
        shapes = [(2, 3, 4), (2, 5, 4)]
        elements = _element_values(shapes)
        indices = _gather_build_indices(shapes, 1)
        compiled = torch.compile(
            lambda input_, index: torch.gather(input_, 2, index),
            backend="aot_eager",
            fullgraph=True,
        )

        output = compiled(
            NT(elements, ragged_dims=(1,)),
            NT(indices, ragged_dims=(1,)),
        )

        _assert_elements(
            output,
            [torch.gather(element, 1, index) for element, index in zip(elements, indices)],
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize(
        "operation", [torch.index_select, torch.Tensor.index_select, torch.ops.aten.index_select.default]
    )
    @pytest.mark.parametrize("dim", [1, 2])
    def test_index_select_fullgraph(self, device, backend, operation, dim):
        shapes = [(3, 4), (5, 4), (2, 4)]
        elements = [element.to(device).requires_grad_() for element in _element_values(shapes)]
        index = torch.tensor([1, 0], device=device)
        compiled = torch.compile(
            lambda input_, index_: operation(input_, dim, index_),
            backend=backend,
            fullgraph=True,
        )

        output = compiled(NT(elements, ragged_dims=(0,)), index)

        expected = [torch.index_select(element, dim - 1, index) for element in elements]
        _assert_elements(output, expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.square().sum(), elements),
            torch.autograd.grad(sum(element.square().sum() for element in expected), elements),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    def test_projected_gather_fullgraph(self):
        projected = _gather_projected_case()
        elements = list(projected)
        indices = _gather_build_indices([tuple(element.shape) for element in elements], 1)
        compiled = torch.compile(
            lambda input_, index: torch.gather(input_, 2, index),
            backend="aot_eager",
            fullgraph=True,
        )

        output = compiled(projected, NT(indices, ragged_dims=(1,)))

        _assert_elements(
            output,
            [torch.gather(element, 1, index) for element, index in zip(elements, indices)],
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_multi_ragged_compiled_rows(self, operation):
        def select(source, index):
            if operation == "gather":
                return torch.gather(source, 1, index)
            return torch.take_along_dim(source, index, dim=1)

        cases = [
            ([(4, 3, 2), (3, 2, 2)], [torch.tensor([3, 1]), torch.tensor([2])]),
            ([(5, 2, 2), (2, 4, 2)], [torch.tensor([4, 2, 0]), torch.tensor([1])]),
        ]
        compiled = torch.compile(select, backend="aot_eager", fullgraph=True, dynamic=True)

        for source_shapes, rows in cases:
            indices = [row[:, None, None].expand(-1, shape[1], shape[2]) for row, shape in zip(rows, source_shapes)]
            elements = _element_values(source_shapes)
            source = NT(elements, ragged_dims=(0, 1))
            index = NT(indices, ragged_dims=(0, 1))

            actual = compiled(source, index)
            if operation == "gather":
                expected = [torch.gather(element, 0, sample_index) for element, sample_index in zip(elements, indices)]
            else:
                expected = [
                    torch.take_along_dim(element, sample_index, dim=0)
                    for element, sample_index in zip(elements, indices)
                ]
            assert actual.ragged_dims == index.ragged_dims
            torch.testing.assert_close(actual.element_sizes(), index.element_sizes())
            _assert_elements(actual, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compiled_shape_gradients_bounds(self):
        source_lengths = (3, 5, 2)
        index_lengths = (2, 6, 1)
        source_template = NT([torch.empty(length, 4) for length in source_lengths], ragged_dims=(0,))
        index_template = NT(
            [torch.empty(length, 2, dtype=torch.long) for length in index_lengths],
            ragged_dims=(0,),
        )
        indices = _gather_build_indices(
            [(length, 4) for length in source_lengths],
            0,
            index_shapes=[(length, 2) for length in index_lengths],
        )
        packed_indices = torch.cat(indices)

        def gather_values(source_structure, source_values, index_structure, index_values):
            source = source_structure.packed_like(source_values)
            index = index_structure.packed_like(index_values)
            return torch.gather(source, 1, index).values()

        compiled = torch.compile(gather_values, backend="aot_eager", fullgraph=True)
        source_values = torch.randn_like(source_template.values(), requires_grad=True)
        actual = compiled(source_template, source_values, index_template, packed_indices)
        source_elements = source_values.split(source_lengths)
        expected = torch.cat(
            [torch.gather(element, 0, sample_index) for element, sample_index in zip(source_elements, indices)]
        )
        cotangent = torch.randn_like(actual)
        actual_grad = torch.autograd.grad(actual, source_values, cotangent, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, source_values, cotangent)[0]

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)

        out_of_bounds = packed_indices.clone()
        out_of_bounds[0, 0] = source_lengths[0]
        with pytest.raises(RuntimeError, match="gather: index is out of bounds"):
            compiled(source_template, source_values, index_template, out_of_bounds)

    def test_different_source_and_index_shapes(self):
        source_shapes = [(3, 4), (5, 4), (2, 4)]
        index_shapes = [(2, 2), (6, 2), (1, 2)]
        elements = _element_values(source_shapes)
        indices = _gather_build_indices(source_shapes, 0, index_shapes=index_shapes)
        index = NT(indices, ragged_dims=(0,))

        output = torch.gather(NT(elements, ragged_dims=(0,)), 1, index)
        expected = [torch.gather(element, 0, sample_index) for element, sample_index in zip(elements, indices)]

        assert output.shape == index.shape
        assert output.ragged_dims == index.ragged_dims
        torch.testing.assert_close(output.element_sizes(), index.element_sizes())
        for actual, reference in zip(output, expected, strict=True):
            torch.testing.assert_close(actual, reference)

    def test_different_shapes_with_fake_tensors(self):
        fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
        source = NT([torch.empty(3, 4), torch.empty(5, 4), torch.empty(2, 4)], ragged_dims=(0,))
        index = NT(
            [
                torch.empty(2, 2, dtype=torch.long),
                torch.empty(6, 2, dtype=torch.long),
                torch.empty(1, 2, dtype=torch.long),
            ],
            ragged_dims=(0,),
        )

        with fake_tensor.FakeTensorMode() as mode:
            fake_source = source.packed_like(mode.from_tensor(source.values()))
            fake_index = index.packed_like(mode.from_tensor(index.values()))
            output = torch.gather(fake_source, 1, fake_index)

        assert fake_tensor.is_fake(output.values())
        assert output.shape == fake_index.shape
        assert output.ragged_dims == fake_index.ragged_dims
        assert output.values().shape == fake_index.values().shape

    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_multi_ragged_row_selection(self, operation):
        source_shapes = [(4, 3, 2), (3, 2, 2)]
        elements = _element_values(source_shapes)
        rows = [torch.tensor([3, 1]), torch.tensor([2])]
        indices = [row[:, None, None].expand(-1, shape[1], shape[2]) for row, shape in zip(rows, source_shapes)]
        source = NT(elements, ragged_dims=(0, 1))
        index = NT(indices, ragged_dims=(0, 1))

        if operation == "gather":
            output = torch.gather(source, 1, index)
            expected = [torch.gather(element, 0, sample_index) for element, sample_index in zip(elements, indices)]
        else:
            output = torch.take_along_dim(source, index, dim=1)
            expected = [
                torch.take_along_dim(element, sample_index, dim=0) for element, sample_index in zip(elements, indices)
            ]

        assert output.shape == index.shape
        assert output.ragged_dims == index.ragged_dims
        torch.testing.assert_close(output.element_sizes(), index.element_sizes())
        for actual, reference in zip(output, expected, strict=True):
            torch.testing.assert_close(actual, reference)

    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_multi_ragged_fake_rows(self, operation):
        fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
        symbolic_shapes = pytest.importorskip("torch.fx.experimental.symbolic_shapes")
        source = NT([torch.empty(4, 3, 2), torch.empty(3, 2, 2)], ragged_dims=(0, 1))
        index = NT(
            [
                torch.empty(2, 3, 2, dtype=torch.long),
                torch.empty(1, 2, 2, dtype=torch.long),
            ],
            ragged_dims=(0, 1),
        )

        shape_env = symbolic_shapes.ShapeEnv(allow_dynamic_output_shape_ops=True)
        with fake_tensor.FakeTensorMode(shape_env=shape_env) as mode:
            fake_source = mode.from_tensor(source)
            fake_index = mode.from_tensor(index)
            if operation == "gather":
                output = torch.gather(fake_source, 1, fake_index)
            else:
                output = torch.take_along_dim(fake_source, fake_index, dim=1)

        assert fake_tensor.is_fake(output.values())
        assert output.shape == fake_index.shape
        assert output.ragged_dims == fake_index.ragged_dims
        assert output.values().shape == fake_index.values().shape


class TestCrossTopologyRowSelection:

    @staticmethod
    def select(operation, source, index):
        index = index.unsqueeze(1).unsqueeze(-1).expand(-1, source.shape[1], -1, source.shape[-1])
        if operation == "gather":
            return torch.gather(source, 2, index)
        return torch.take_along_dim(source, index, dim=2)

    @staticmethod
    def dense_reference(operation, elements, index):
        index = [
            sample_index[None, :, None].expand(element.shape[0], -1, element.shape[-1])
            for element, sample_index in zip(elements, index)
        ]
        if operation == "gather":
            return [torch.gather(element, 1, sample_index) for element, sample_index in zip(elements, index)]
        return [torch.take_along_dim(element, sample_index, dim=1) for element, sample_index in zip(elements, index)]

    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_static_prefix(self, operation):
        elements, source, index = _gather_cross_topology_row_case(
            (4, 3),
            (torch.tensor([3, 1]), torch.tensor([2])),
        )

        output = self.select(operation, source, index)

        expected = self.dense_reference(operation, elements, list(index))
        assert output.ragged_dims == (1,)
        _assert_elements(output, expected)

    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_fake(self, operation):
        fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
        symbolic_shapes = pytest.importorskip("torch.fx.experimental.symbolic_shapes")
        _, source, index = _gather_cross_topology_row_case(
            (4, 3),
            (torch.tensor([3, 1]), torch.tensor([2])),
        )

        shape_env = symbolic_shapes.ShapeEnv(allow_dynamic_output_shape_ops=True)
        with fake_tensor.FakeTensorMode(shape_env=shape_env) as mode:
            fake_source = mode.from_tensor(source)
            fake_index = mode.from_tensor(index)
            expanded_index = (
                fake_index.unsqueeze(1).unsqueeze(-1).expand(-1, fake_source.shape[1], -1, fake_source.shape[-1])
            )
            output = self.select(operation, fake_source, fake_index)

        assert fake_tensor.is_fake(output.values())
        assert output.ragged_dims == (1,)
        assert output.shape == expanded_index.shape
        assert output.element_sizes().shape == expanded_index.element_sizes().shape

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("operation", ["gather", "take_along_dim"])
    def test_compiled_gradients(self, operation):
        compiled = torch.compile(
            lambda source, index: self.select(operation, source, index),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        cases = [
            ((4, 3), (torch.tensor([3, 1]), torch.tensor([2]))),
            ((5, 2), (torch.tensor([4, 2, 0]), torch.tensor([1]))),
        ]

        for truth_lengths, selected_rows in cases:
            inference_elements, inference_source, inference_index = _gather_cross_topology_row_case(
                truth_lengths, selected_rows, requires_grad=False
            )
            inference_output = compiled(inference_source, inference_index)
            _assert_elements(
                inference_output,
                self.dense_reference(operation, inference_elements, list(inference_index)),
            )

            elements, source, index = _gather_cross_topology_row_case(truth_lengths, selected_rows)
            output = compiled(source, index)
            reference_elements = [element.detach().clone().requires_grad_() for element in elements]
            expected = self.dense_reference(operation, reference_elements, list(index))

            assert output.ragged_dims == (1,)
            _assert_elements(output, expected)

            cotangent = torch.randn_like(output.values())
            actual_gradients = torch.autograd.grad(output.values(), elements, cotangent)
            expected_concat = NT(expected, ragged_dims=(1,)).values()
            expected_gradients = torch.autograd.grad(expected_concat, reference_elements, cotangent)
            for actual, reference in zip(actual_gradients, expected_gradients, strict=True):
                torch.testing.assert_close(actual, reference)


class TestDenseLookupNestedIndex:

    def test_values_shape_and_source_gradient(self):
        lookup = torch.randn(120, requires_grad=True)
        indices = NT(
            [torch.tensor([[0, 3], [7, -1]]), torch.tensor([[4, 9], [2, 6], [1, 8]])],
            ragged_dims=(0,),
        )
        expected = lookup[indices.values()]

        output = lookup[indices]

        cotangent = torch.randn_like(expected)
        actual_gradient = torch.autograd.grad(output.values(), lookup, cotangent, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(expected, lookup, cotangent)[0]
        assert output.shape == indices.shape
        assert output.ragged_dims == indices.ragged_dims
        torch.testing.assert_close(output.values(), expected)
        torch.testing.assert_close(actual_gradient, expected_gradient)

    @pytest.mark.parametrize("values", [[0, 12], [0.0, 1.0]], ids=["bounds", "dtype"])
    def test_error_matches_dense_indexing(self, values):
        lookup = torch.arange(12.0)
        index = NT([torch.tensor(values)])

        with pytest.raises(IndexError):
            _ = lookup[index]

    def test_external_fake_index(self):
        fake_tensor_mod = pytest.importorskip("torch._subclasses.fake_tensor")
        template = NT(
            [torch.empty(2, 2, dtype=torch.long), torch.empty(3, 2, dtype=torch.long)],
            ragged_dims=(0,),
        )

        with fake_tensor_mod.FakeTensorMode():
            lookup = torch.empty(120)
            indices = template.packed_like(torch.empty(template.values().shape, dtype=torch.long))
            output = lookup[indices]

        assert fake_tensor_mod.is_fake(output.values())
        assert output.shape == (2, 3, 2)
        assert output.ragged_dims == (0,)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_dynamic_fullgraph_with_source_gradient(self):
        compiled = torch.compile(
            lambda lookup, template, values: lookup[template.packed_like(values)].values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((2, 3), (3, 5)):
            lookup = torch.randn(120, requires_grad=True)
            template = NT(
                [torch.empty(length, 2, dtype=torch.long) for length in lengths],
                ragged_dims=(0,),
            )
            values = torch.arange(template.values().numel(), dtype=torch.long).reshape(template.values().shape) % 120
            expected = lookup[values]

            output = compiled(lookup, template, values)

            cotangent = torch.randn_like(expected)
            actual_gradient = torch.autograd.grad(output, lookup, cotangent, retain_graph=True)[0]
            expected_gradient = torch.autograd.grad(expected, lookup, cotangent)[0]
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(actual_gradient, expected_gradient)


class TestDenseIndex:

    def test_batch_shaped_rejects_padded_rows(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        nested = NT(_element_values(shapes))
        dense = torch.zeros(nested.shape, dtype=torch.long)

        # A complete logical dense index specifies every output row, including
        # rows beyond the true lengths of the shorter samples.
        with pytest.raises(RuntimeError, match="outside the selected dimension"):
            torch.gather(nested, 2, dense)

    @pytest.mark.parametrize(
        ("dim", "dense"),
        [
            (1, torch.zeros(2, 4, dtype=torch.long)),
            (2, torch.tensor([[3, 2, 1, 0]])),
        ],
        ids=["ragged-dim", "static-dim"],
    )
    def test_shared_dense_index(self, dim, dense):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])

        output = torch.gather(NT(elements), dim, dense)

        _assert_elements(
            output,
            [torch.gather(element, dim - 1, dense) for element in elements],
        )

    def test_tall_index(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        dense = torch.ones(6, 4, dtype=torch.long)

        output = torch.gather(NT(elements), 1, dense)

        _assert_elements(output, [torch.gather(element, 0, dense) for element in elements])


class TestAdditionalSpellings:

    @pytest.mark.parametrize("dense_source,index_rows", [(True, 2), (False, 2), (False, 9)])
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_mixed_take(self, device, dense_source, index_rows, batch_first):
        elements = [
            torch.randn(length, 3, device=device, requires_grad=True) for length in ((9, 9) if dense_source else (4, 9))
        ]
        source = torch.stack(elements) if dense_source else NT(elements, ragged_dims=(0,), batch_first=batch_first)
        indices = [torch.tensor([[0], [3]], device=device), torch.tensor([[1], [8]], device=device)]
        if index_rows == 9:
            indices = [idx.repeat(5, 1)[:index_rows].expand(-1, 3) for idx in indices]
        index = NT(indices, ragged_dims=(0,), batch_first=batch_first) if dense_source else torch.stack(indices)
        if not batch_first:
            if dense_source:
                source = source.movedim(0, 1)
            else:
                index = index.movedim(0, 1)
        dim = 1 if batch_first else 0
        expected = [torch.take_along_dim(part, idx, dim=0) for part, idx in zip(elements, indices)]
        for operation in (torch.take_along_dim, torch.Tensor.take_along_dim):
            output = operation(source, index, dim=dim)
            torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected)
            actual_grad = torch.autograd.grad(output.square().sum(), elements, retain_graph=True)
            expected_grad = torch.autograd.grad(
                sum(part.square().sum() for part in expected), elements, retain_graph=True
            )
            torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("lengths,index_batch", [((4, 4), 2), ((2, 4), 2), ((2, 4), 1)])
    @pytest.mark.parametrize("selected", [1, 3])
    def test_batched_take(self, device, batch_first, lengths, index_batch, selected):
        elements = [torch.randn(length, 2, 3, device=device, requires_grad=True) for length in lengths]
        source = NT(elements, ragged_dims=(0,), batch_first=batch_first)
        index = (
            torch.arange(4 * selected, device=device).reshape(1, 4, selected, 1)
            + torch.arange(index_batch, device=device).reshape(-1, 1, 1, 1)
        ) % 2
        reference_index = index.expand(2, -1, -1, -1)
        if not batch_first:
            index = index.movedim(0, 1)
        expected = [
            torch.take_along_dim(element, sample[:length], dim=-2)
            for element, sample, length in zip(elements, reference_index, lengths)
        ]

        for output in (torch.take_along_dim(source, index, dim=-2), source.take_along_dim(index, dim=-2)):
            _assert_elements(output, expected)
            actual_grad = torch.autograd.grad(output.values().square().sum(), elements, retain_graph=True)
            reference_grad = torch.autograd.grad(
                sum(value.square().sum() for value in expected), elements, retain_graph=True
            )
            for actual, reference in zip(actual_grad, reference_grad, strict=True):
                torch.testing.assert_close(actual, reference)

    def test_flattened_take(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        indices = [torch.tensor([0, 3, 5]), torch.tensor([1, 2]), torch.tensor([7])]

        output = torch.take_along_dim(NT(elements), NT(indices), dim=None)

        _assert_elements(
            output,
            [torch.take_along_dim(element, index, dim=None) for element, index in zip(elements, indices)],
        )

    def test_dense_index_broadcast(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        dense = torch.zeros((1, 4), dtype=torch.long)

        for output in (
            torch.take_along_dim(NT(elements), dense, dim=1),
            NT(elements).take_along_dim(dense, dim=1),
        ):
            _assert_elements(
                output,
                [torch.take_along_dim(element, dense, dim=0) for element in elements],
            )

    def test_index_select_on_batch_dimension(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        index = torch.tensor([2, 0, 2])

        output = torch.index_select(NT(elements), 0, index)

        _assert_elements(output, [elements[position] for position in index.tolist()])


class TestLogicalDenseGather:

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize(
        "ragged_dims,axis,retained", [((0, 1), 1, 2), ((0, 1), 1, 1), ((1, 0), 0, 1), ((0, 1), 2, 1)]
    )
    def test_multi_take(self, device, batch_first, ragged_dims, axis, retained):
        shapes = ((2, 3, 4), (2 if retained == 2 else 3, 5, 4))
        parts = [torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        shape = [1, retained, 1, 1]
        shape[axis + 1] = 2
        index = torch.arange(math.prod(shape), device=device).reshape(shape) % min(part.shape[axis] for part in parts)
        if not batch_first:
            index = index.movedim(0, 1)
        source = NT(parts, ragged_dims=ragged_dims, batch_first=batch_first)
        dim = axis + (batch_first or axis > 0)
        sample_index = index.select(0 if batch_first else 1, 0)
        expected = [torch.take_along_dim(part, sample_index, dim=axis) for part in parts]
        actual = torch.take_along_dim(source, index, dim=dim).unbind(0 if batch_first else 1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(p.square().sum() for p in actual), parts, retain_graph=True),
            torch.autograd.grad(sum(p.square().sum() for p in expected), parts),
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("fullgraph", [False, True])
    @pytest.mark.parametrize("broadcast", [False, True])
    def test_multi_take_compile(self, device, fullgraph, broadcast):
        parts = [
            torch.randn(m, n, 4, device=device, requires_grad=True) for m, n in ((2, 3), (3 if broadcast else 2, 5))
        ]
        source = NT(parts, ragged_dims=(0, 1))
        index = torch.zeros((1, 1, 2, 1) if broadcast else (2, 2, 1, 4), device=device, dtype=torch.long)
        compiled = torch.compile(
            lambda source, index: torch.take_along_dim(source, index, dim=2),
            backend="aot_eager",
            fullgraph=fullgraph,
            dynamic=True,
        )
        actual = compiled(source, index)
        expected = [torch.take_along_dim(part, index[min(i, index.size(0) - 1)], dim=1) for i, part in enumerate(parts)]
        if not broadcast:
            assert not isinstance(actual, NT)
        actual_parts = actual.unbind(0)
        torch.testing.assert_close(actual_parts, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual_parts), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_lengths(self, device, batch_first):
        parts = [torch.arange(n * 3, device=device, dtype=torch.float64).reshape(n, 3).requires_grad_() for n in (2, 4)]
        source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        index = torch.tensor([[[1, 0], [0, 1]], [[3, 2], [1, 0]]], device=device)
        if not batch_first:
            index = index.movedim(0, 1)
        actual = torch.gather(source, 1 if batch_first else 0, index)
        expected_parts = [
            torch.gather(part, 0, index.select(0 if batch_first else 1, i)) for i, part in enumerate(parts)
        ]
        expected = torch.stack(expected_parts, dim=0 if batch_first else 1)
        actual_values = actual.tensor if isinstance(actual, NestedTensor) else actual
        torch.testing.assert_close(actual_values, expected)
        cotangent = torch.arange(expected.numel(), device=device, dtype=expected.dtype).reshape_as(expected) / 7
        gradients = torch.autograd.grad(actual_values, parts, cotangent, retain_graph=True)
        wanted = torch.autograd.grad(expected, parts, cotangent)
        for gradient, reference in zip(gradients, wanted, strict=True):
            torch.testing.assert_close(gradient, reference)

    def test_maximal_shape(self, device):
        source = NestedTensor(
            [torch.tensor([1.0, 2.0], device=device), torch.tensor([3.0, 4.0, 5.0, 6.0], device=device)],
            ragged_dims=(0,),
        )
        index = torch.zeros((2, 4), dtype=torch.long, device=device)
        output = torch.gather(source, 1, index)
        values = output.values().reshape(2, 4) if isinstance(output, NestedTensor) else output
        torch.testing.assert_close(values, torch.tensor([[1.0] * 4, [3.0] * 4], device=device))

    def test_bounds(self, device):
        source = NestedTensor([torch.arange(2, device=device), torch.arange(4, device=device)], ragged_dims=(0,))
        with pytest.raises((IndexError, RuntimeError), match="bounds"):
            torch.gather(source, 1, torch.tensor([[2], [0]], device=device))
        with pytest.raises(RuntimeError, match="int64|Long"):
            torch.gather(source, 1, torch.zeros((2, 1), device=device))

    @pytest.mark.parametrize("dim", [10, -10, 0.5])
    def test_dimensions(self, device, dim):
        source = NestedTensor([torch.zeros(n, 4, device=device) for n in (2, 4)], ragged_dims=(0,))
        index = torch.zeros((2, 1, 1), device=device, dtype=torch.long)
        with pytest.raises((IndexError, TypeError), match="range|int"):
            torch.gather(source, dim, index)

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_static_empty(self, device, batch_first):
        parts = [
            torch.arange(n * 3 * 4, device=device, dtype=torch.float64).reshape(n, 3, 4).requires_grad_()
            for n in (2, 4)
        ]
        source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first).permute(0, 1, 3, 2)
        index = torch.tensor([[[[3], [0]]], [[[1], [2]]]], device=device).expand(-1, -1, -1, 3)
        empty_index = torch.empty((2, 5, 0, 3), device=device, dtype=torch.long)
        if not batch_first:
            index = index.movedim(0, 1)
            empty_index = empty_index.movedim(0, 1)
        actual = torch.gather(source, 2, index)
        empty = torch.gather(source, 2, empty_index)
        expected = torch.stack(
            [
                torch.gather(part.permute(0, 2, 1), 1, index.select(0 if batch_first else 1, i))
                for i, part in enumerate(parts)
            ],
            dim=0 if batch_first else 1,
        )
        torch.testing.assert_close(actual, expected)
        assert empty.shape == empty_index.shape
        actual_gradients = torch.autograd.grad(actual.sum(), parts, retain_graph=True)
        expected_gradients = torch.autograd.grad(expected.sum(), parts)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual_gradient, expected_gradient)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_cat(self, device):
        source = NestedTensor(
            [torch.arange(2, device=device, dtype=torch.float64), torch.arange(4, device=device, dtype=torch.float64)],
            ragged_dims=(0,),
        )
        dense = torch.tensor([[8.0], [9.0]], device=device, dtype=torch.float64)
        index = torch.tensor([[2], [4]], device=device)

        def operation(value, addition, indices):
            return torch.gather(torch.cat((value, addition), dim=-1), -1, indices)

        compiled = torch.compile(operation, backend="eager", fullgraph=True)
        actual = compiled(source, dense, index)
        torch.testing.assert_close(actual, dense)

    def test_sparse(self, device):
        source = NestedTensor(
            [torch.arange(2, device=device, dtype=torch.float64), torch.arange(4, device=device, dtype=torch.float64)],
            ragged_dims=(0,),
        )
        leaf = source.values().detach().requires_grad_()
        source = source.packed_like(leaf)
        output = torch.gather(source, 1, torch.tensor([[1], [3]], device=device), sparse_grad=True)
        gradient = torch.autograd.grad(output.sum(), leaf)[0]
        assert gradient.is_sparse
        torch.testing.assert_close(
            gradient.to_dense(), torch.tensor([0, 1, 0, 0, 0, 1], device=device, dtype=torch.float64)
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("lengths, row_count", [((2, 2), 2), ((2, 4), 1)])
    @pytest.mark.parametrize("selected_axis, retained_extent", [(1, 3), (1, 1), (2, 4), (2, 2)])
    def test_static_sparse(self, device, batch_first, lengths, row_count, selected_axis, retained_extent):
        template = NestedTensor(
            [torch.zeros(n, 4, 3, device=device, dtype=torch.float64) for n in lengths],
            ragged_dims=(0,),
            batch_first=batch_first,
        )
        leaf = torch.arange(template.values().numel(), device=device, dtype=torch.float64)
        leaf = leaf.reshape_as(template.values()).requires_grad_()
        source = template.packed_like(leaf)
        shape = (2, row_count, 2, retained_extent) if selected_axis == 1 else (2, row_count, retained_extent, 2)
        source_extent = 4 if selected_axis == 1 else 3
        index = torch.arange(torch.Size(shape).numel(), device=device).reshape(shape) % source_extent
        logical_index = index if batch_first else index.movedim(0, 1)
        actual = torch.gather(source, selected_axis + 1, logical_index, sparse_grad=True)

        reference_leaf = leaf.detach().clone().requires_grad_()
        start = 0
        references = []
        for batch, length in enumerate(lengths):
            references.append(torch.gather(reference_leaf[start : start + length], selected_axis, index[batch]))
            start += length
        reference = torch.stack(references)
        if not batch_first:
            reference = reference.movedim(0, 1)
        torch.testing.assert_close(actual, reference)
        cotangent = torch.linspace(-0.8, 1.2, actual.numel(), device=device, dtype=torch.float64).reshape_as(actual)
        gradient = torch.autograd.grad(actual, leaf, cotangent)[0]
        reference_gradient = torch.autograd.grad(reference, reference_leaf, cotangent)[0]
        assert gradient.is_sparse
        torch.testing.assert_close(gradient.to_dense(), reference_gradient)


def _scatter_build_case(shapes, element_dim, *, seed=0, duplicates=False, **metadata):
    generator = torch.Generator().manual_seed(seed)
    bases, indices, sources = [], [], []
    for position, shape in enumerate(shapes):
        count = int(torch.tensor(shape).prod()) if shape else 1
        bases.append(torch.arange(float(count)).reshape(shape) + 1000.0 * position)
        sources.append(-torch.arange(1.0, count + 1.0).reshape(shape) - 1000.0 * position)
        extent = shape[element_dim]
        if extent == 0:
            indices.append(torch.zeros(shape, dtype=torch.long))
        elif duplicates:
            indices.append(torch.randint(0, extent, shape, generator=generator))
        else:
            indices.append(torch.rand(shape, generator=generator).argsort(dim=element_dim))
    return (
        NT(bases, **metadata),
        NT(indices, **metadata),
        NT(sources, **metadata),
        bases,
        indices,
        sources,
    )


_SCATTER_CASES = [
    ("leading-ragged", [(3, 4), (2, 4)], 0, {}),
    ("trailing-ragged", [(4, 3), (4, 2)], 1, {"ragged_dims": (1,)}),
    ("multi-ragged-inner", [(3, 4, 2), (2, 3, 2)], 1, {"ragged_dims": (0, 1)}),
    ("multi-ragged-outer", [(3, 4, 2), (2, 3, 2)], 0, {"ragged_dims": (0, 1)}),
    ("static-tail", [(2, 3, 4), (2, 2, 4)], 2, {"ragged_dims": (1,)}),
    ("batch-second", [(3, 4), (2, 4)], 0, {"batch_first": False}),
]


def _scatter_cases_named(*names):
    return [case for case in _SCATTER_CASES if case[0] in names]


def _scatter_case_params(cases=None):
    cases = _SCATTER_CASES if cases is None else cases
    return pytest.mark.parametrize(
        ("case_id", "shapes", "element_dim", "metadata"),
        cases,
        ids=[case[0] for case in cases],
    )


class TestScatter:

    @_scatter_case_params(
        _scatter_cases_named(
            "leading-ragged",
            "trailing-ragged",
            "multi-ragged-inner",
            "multi-ragged-outer",
            "static-tail",
            "batch-second",
        )
    )
    def test_scatter_tensor_source(self, case_id, shapes, element_dim, metadata):
        nested, index, source, bases, indices, sources = _scatter_build_case(shapes, element_dim, **metadata)
        dim = _logical_dim(element_dim, metadata.get("batch_first", True))

        output = torch.scatter(nested, dim, index, source)

        expected = [torch.scatter(base, element_dim, idx, src) for base, idx, src in zip(bases, indices, sources)]
        _assert_elements(output, expected)

    def test_scatter_scalar_source(self):
        shapes = [(3, 4), (2, 4)]
        nested, index, _, bases, indices, _ = _scatter_build_case(shapes, 0)

        output = torch.scatter(nested, 1, index, -7.5)

        _assert_elements(output, [torch.scatter(base, 0, idx, -7.5) for base, idx in zip(bases, indices)])

    @_scatter_case_params(_scatter_cases_named("leading-ragged", "trailing-ragged", "batch-second"))
    def test_scatter_add(self, case_id, shapes, element_dim, metadata):
        nested, index, source, bases, indices, sources = _scatter_build_case(
            shapes,
            element_dim,
            duplicates=True,
            **metadata,
        )
        dim = _logical_dim(element_dim, metadata.get("batch_first", True))

        output = torch.scatter_add(nested, dim, index, source)

        expected = [torch.scatter_add(base, element_dim, idx, src) for base, idx, src in zip(bases, indices, sources)]
        _assert_elements(output, expected)

    @pytest.mark.parametrize("reduce", ["sum", "prod", "amax", "amin"])
    @pytest.mark.parametrize("include_self", [False, True])
    def test_scatter_reduce(self, reduce, include_self):
        shapes = [(3, 4), (2, 4)]
        nested, index, source, bases, indices, sources = _scatter_build_case(shapes, 0, duplicates=True)

        output = torch.scatter_reduce(
            nested,
            1,
            index,
            source,
            reduce=reduce,
            include_self=include_self,
        )

        expected = [
            torch.scatter_reduce(base, 0, idx, src, reduce=reduce, include_self=include_self)
            for base, idx, src in zip(bases, indices, sources)
        ]
        _assert_elements(output, expected)

    def test_segment_local_bounds(self):
        bases = [torch.arange(24.0).reshape(2, 3, 4), torch.arange(16.0).reshape(2, 2, 4)]
        indices = [torch.full((2, 3, 4), 2, dtype=torch.long), torch.zeros(2, 2, 4, dtype=torch.long)]
        sources = [torch.full((2, 3, 4), 7.0), torch.full((2, 2, 4), 8.0)]

        output = torch.scatter(NT(bases), 2, NT(indices), NT(sources))

        _assert_elements(
            output,
            [torch.scatter(base, 1, idx, src) for base, idx, src in zip(bases, indices, sources)],
        )

    @pytest.mark.parametrize("bad_index", [-1, 2])
    def test_ragged_bounds(self, bad_index):
        bases = [torch.zeros(3, 4), torch.zeros(2, 4)]
        indices = [torch.zeros(3, 4, dtype=torch.long), torch.full((2, 4), bad_index, dtype=torch.long)]
        sources = [torch.ones(3, 4), torch.ones(2, 4)]

        with pytest.raises(IndexError, match="out of bounds"):
            torch.scatter(NT(bases), 1, NT(indices), NT(sources))

    def test_batch_dimension_is_refused(self):
        nested = NT([torch.zeros(3, 4), torch.zeros(2, 4)])
        index = NT([torch.zeros(3, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long)])
        source = NT([torch.ones(3, 4), torch.ones(2, 4)])

        with pytest.raises(ValueError, match="batch dimension"):
            torch.scatter(nested, 0, index, source)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("operation", ["scatter", "scatter_add", "scatter_reduce"])
    def test_scatter_fullgraph(self, operation):
        shapes = [(2, 3, 4), (2, 2, 4)]
        nested, index, source, bases, indices, sources = _scatter_build_case(
            shapes,
            1,
            ragged_dims=(1,),
        )
        kwargs = {"reduce": "sum"} if operation == "scatter_reduce" else {}
        compiled = torch.compile(
            lambda input_, indices_, source_: getattr(torch, operation)(input_, 2, indices_, source_, **kwargs),
            backend="aot_eager",
            fullgraph=True,
        )

        output = compiled(nested, index, source)

        _assert_elements(
            output,
            [getattr(torch, operation)(base, 1, idx, src, **kwargs) for base, idx, src in zip(bases, indices, sources)],
        )


MASKED_CASES = [
    ("leading-ragged", [(3, 4), (2, 4)], {}),
    ("trailing-ragged", [(2, 3), (2, 2)], {"ragged_dims": (1,)}),
    ("empty-segment", [(1, 4), (0, 4)], {}),
    ("batch-second", [(3, 4), (2, 4)], {"batch_first": False}),
]


def _scatter_build_masked_case(shapes, *, exact_source):
    generator = torch.Generator().manual_seed(7)
    bases, masks, sources = [], [], []
    for position, shape in enumerate(shapes):
        count = int(torch.tensor(shape).prod()) if shape else 1
        bases.append(torch.zeros(shape))
        mask = torch.rand(shape, generator=generator) < 0.5
        masks.append(mask)
        supply = int(mask.sum()) if exact_source else count
        sources.append(torch.arange(1.0, supply + 1.0) + 100.0 * position)
    return bases, masks, sources


class TestMaskedScatter:

    @pytest.mark.parametrize(
        ("case_id", "shapes", "metadata"),
        MASKED_CASES,
        ids=[case[0] for case in MASKED_CASES],
    )
    def test_matches_dense_reference(self, case_id, shapes, metadata):
        bases, masks, sources = _scatter_build_masked_case(shapes, exact_source=True)
        source_metadata = {key: value for key, value in metadata.items() if key != "ragged_dims"}

        output = torch.masked_scatter(
            NT(bases, **metadata),
            NT(masks, **metadata),
            NT(sources, **source_metadata),
        )

        _assert_elements(
            output,
            [torch.masked_scatter(base, mask, source) for base, mask, source in zip(bases, masks, sources)],
        )

    def test_oversized_source_matches_dense_reference(self):
        shapes = [(3, 4), (2, 4)]
        bases, masks, sources = _scatter_build_masked_case(shapes, exact_source=False)

        output = torch.masked_scatter(NT(bases), NT(masks), NT(sources))

        _assert_elements(
            output,
            [torch.masked_scatter(base, mask, source) for base, mask, source in zip(bases, masks, sources)],
        )

    @pytest.mark.usefixtures("isolated_compiler")
    def test_fullgraph(self):
        bases = [torch.zeros(3, 4), torch.zeros(2, 4)]
        masks = [
            torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.bool),
            torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.bool),
        ]
        sources = [torch.arange(1.0, 7.0), torch.arange(11.0, 15.0)]
        compiled = torch.compile(
            lambda input_, mask_, source_: torch.masked_scatter(input_, mask_, source_),
            backend="aot_eager",
            fullgraph=True,
        )

        output = compiled(
            NT(bases, ragged_dims=(0,)),
            NT(masks, ragged_dims=(0,)),
            NT(sources, ragged_dims=(0,)),
        )

        _assert_elements(
            output,
            [torch.masked_scatter(base, mask, source) for base, mask, source in zip(bases, masks, sources)],
        )

    def test_short_source_raises(self):
        bases = [torch.zeros(3), torch.zeros(2)]
        masks = [torch.tensor([True, True, True]), torch.tensor([True, False])]
        sources = [torch.tensor([1.0]), torch.tensor([2.0])]

        with pytest.raises(RuntimeError, match="source < number of ones in mask"):
            torch.masked_scatter(NT(bases), NT(masks), NT(sources))

    @pytest.mark.parametrize("exact_supply", [False, True], ids=["surplus", "exact"])
    def test_gradients(self, exact_supply):
        leaves = [torch.randn(n, 4, requires_grad=True) for n in (3, 5)]
        references = [part.detach().clone().requires_grad_() for part in leaves]
        masks = [part.detach() > 0 for part in leaves]
        counts = [int(mask.sum()) if exact_supply else mask.numel() for mask in masks]
        supply = torch.randn(sum(counts), requires_grad=True)
        reference_supply = supply.detach().clone().requires_grad_()
        output = torch.masked_scatter(
            NT([part * 1.0 for part in leaves], ragged_dims=(0,)),
            NT(masks, ragged_dims=(0,)),
            NT(supply.split(counts), ragged_dims=(0,)),
        )
        expected = sum(
            torch.masked_scatter(part, mask, source).sum()
            for part, mask, source in zip(references, masks, reference_supply.split(counts))
        )
        assert_close(
            torch.autograd.grad(output.values().sum(), (*leaves, supply)),
            torch.autograd.grad(expected, (*references, reference_supply)),
        )

    @pytest.mark.parametrize("dense_source", [False, True])
    def test_source_forms(self, device, float_dtype, dense_source):
        parts = [torch.zeros(n, device=device, dtype=float_dtype) for n in (3, 2)]
        masks = [torch.tensor([True, False, True], device=device), torch.tensor([False, True], device=device)]
        if dense_source:
            source = torch.tensor([[1, 2, 9], [3, 8, 7]], device=device, dtype=float_dtype)
            native_sources = [source[0, :3], source[1, :2]]
        else:
            native_sources = [torch.tensor(v, device=device, dtype=float_dtype) for v in ([1, 2], [3])]
            source = NT(native_sources)
        actual = torch.masked_scatter(NT(parts), NT(masks), source)
        expected = [torch.masked_scatter(part, mask, src) for part, mask, src in zip(parts, masks, native_sources)]
        assert_close(actual, NT(expected))


def _split_batch_dim_of(batch_first: bool) -> int:
    return 0 if batch_first else 1


def _element_values(shapes, offset: float = 0.0):
    return [
        torch.arange(float(math.prod(shape))).reshape(shape) + 1000.0 * position + offset
        for position, shape in enumerate(shapes)
    ]


def _split_assert_parts_match(parts, expected_parts):
    assert len(parts) == len(expected_parts)
    for part, expected in zip(parts, expected_parts):
        _assert_elements(part, expected)


def _split_projected_case():
    return NT([torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.randn(2, 2, 4)]).permute(0, 3, 1, 2)


_SPLIT_CASES = [
    ("leading-ragged", [(3, 4), (5, 4), (2, 4)], {"ragged_dims": (0,)}),
    ("trailing-ragged", [(4, 3), (4, 5), (4, 2)], {"ragged_dims": (1,)}),
    ("multi-ragged", [(3, 4, 2), (5, 2, 2), (2, 3, 2)], {"ragged_dims": (0, 1)}),
    ("batch-second", [(3, 4), (5, 4), (2, 4)], {"batch_first": False}),
    ("empty-segment", [(0, 4), (5, 4)], {"ragged_dims": (0,)}),
]


def _split_cases_named(*names):
    return [case for case in _SPLIT_CASES if case[0] in names]


def _split_case_params(cases=None):
    cases = _SPLIT_CASES if cases is None else cases
    return pytest.mark.parametrize(
        ("case_id", "shapes", "metadata"),
        cases,
        ids=[case[0] for case in cases],
    )


class TestNarrow:

    @_split_case_params(_split_cases_named("leading-ragged", "batch-second", "empty-segment"))
    def test_batch_dimension(self, case_id, shapes, metadata):
        elements = _element_values(shapes)
        batch_dim = _split_batch_dim_of(metadata.get("batch_first", True))

        output = torch.narrow(NT(elements, **metadata), batch_dim, 1, 1)

        _assert_elements(output, elements[1:2])

    @_split_case_params(_split_cases_named("leading-ragged", "trailing-ragged", "multi-ragged", "batch-second"))
    def test_element_dimensions(self, case_id, shapes, metadata):
        elements = _element_values(shapes)
        batch_first = metadata.get("batch_first", True)
        for element_dim in range(len(shapes[0])):
            length = min(2, min(shape[element_dim] for shape in shapes))

            output = torch.narrow(
                NT(elements, **metadata),
                _logical_dim(element_dim, batch_first),
                0,
                length,
            )

            _assert_elements(
                output,
                [torch.narrow(element, element_dim, 0, length) for element in elements],
            )

    def test_method_and_negative_indices(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])

        output = NT(elements).narrow(-1, -2, 2)

        _assert_elements(output, [torch.narrow(element, 1, -2, 2) for element in elements])

    def test_projected_layout(self):
        projected = _split_projected_case()
        elements = list(projected)

        output = torch.narrow(projected, 2, 0, 2)

        _assert_elements(output, [torch.narrow(element, 1, 0, 2) for element in elements])

    def test_invalid_span_or_dimension_raises(self):
        nested = NT([torch.randn(2, 4), torch.randn(5, 4)])
        with pytest.raises(RuntimeError):
            torch.narrow(nested, 1, 0, 4)
        with pytest.raises(IndexError):
            torch.narrow(nested, 3, 0, 1)

    @pytest.mark.parametrize(("shapes", "ragged", "element_dim"), _NARROW_LAYOUTS)
    @pytest.mark.parametrize(("start", "length"), ((0, 1), (-1, 1), (-2, 2), (0, 0)))
    def test_values(self, device, shapes, ragged, element_dim, start, length):
        _check_narrow(shapes, ragged, element_dim, device, start, length)

    @pytest.mark.parametrize("element_dim", (0, 1))
    @pytest.mark.parametrize("batch_first", (True, False))
    def test_batch_placement(self, device, element_dim, batch_first):
        _check_narrow(((2, 2, 4), (3, 3, 4)), (0, 1), element_dim, device, -1, 1, batch_first=batch_first, method=True)

    @pytest.mark.parametrize(
        ("shapes", "element_dim", "length"),
        (
            (((2, 0, 4), (3, 2, 4)), 0, 1),
            (((0, 2, 4), (3, 2, 4)), 0, 0),
            (((2, 2, 0), (3, 3, 0)), 1, 1),
        ),
    )
    def test_empty_elements(self, device, shapes, element_dim, length):
        _check_narrow(shapes, (0, 1), element_dim, device, 0, length)

    @pytest.mark.parametrize("dim", (1, 2))
    @pytest.mark.parametrize(("start", "length"), ((2, 1), (-3, 1), (3, 0)))
    def test_bounds(self, device, dim, start, length):
        source = NT(_narrow_elements(((2, 2, 4), (3, 3, 4)), device), ragged_dims=(0, 1))
        with pytest.raises(RuntimeError, match="exceeds dimension size.*element 0"):
            torch.narrow(source, dim, start, length)

    @pytest.mark.parametrize("dim", (1, 2))
    def test_empty_batch(self, device, dim):
        inputs = _narrow_elements(((2, 2, 4), (3, 3, 4)), device)
        source = torch.narrow(NT(inputs, ragged_dims=(0, 1)), 0, 0, 0)
        output = torch.narrow(source, dim, 0, 1)
        shape = [0, 3, 3, 4]
        shape[dim] = 1
        assert tuple(output.shape) == tuple(shape)
        assert output.element_sizes().shape == (0, 3)
        assert output.ragged_dims == (0, 1)
        assert output.packed_offsets().tolist() == [0]
        assert all(output.ragged_level_offsets(level).tolist() == [0] for level in (0, 1))
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs), tuple(torch.zeros_like(x) for x in inputs)
        )
        with pytest.raises(RuntimeError, match="exceeds dimension size"):
            torch.narrow(source, dim, 3, 1)

    @pytest.mark.parametrize("dim", (0, 3))
    def test_alias(self, device, dim):
        source = NT(_narrow_elements(((2, 2, 4), (3, 3, 4)), device), ragged_dims=(0, 1))
        expected = [part.detach().clone() for part in source.unbind()]
        output = torch.narrow(source, dim, 0, 1)
        with torch.no_grad():
            output.add_(1)
        if dim == 0:
            expected[0].add_(1)
        else:
            for part in expected:
                part[..., :1].add_(1)
        torch.testing.assert_close(source.unbind(), expected)

    def test_noncontiguous(self, device):
        template = NT(_narrow_elements(((2, 2, 4), (3, 3, 4)), device), ragged_dims=(0, 1))
        base = torch.arange(52, device=device, dtype=torch.float64).reshape(4, 13).requires_grad_()
        reference = base.detach().clone().requires_grad_()
        source = template.packed_like(base.t())
        output = torch.narrow(source, 2, torch.tensor(-1, device=device), 1)
        parts = reference.t().split((4, 9))
        expected = tuple(part.reshape(n, n, 4).narrow(1, -1, 1) for part, n in zip(parts, (2, 3)))
        actual = output.unbind()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        observed = torch.autograd.grad(sum(value.square().sum() for value in actual), base)[0]
        wanted = torch.autograd.grad(sum(value.square().sum() for value in expected), reference)[0]
        torch.testing.assert_close(observed, wanted, rtol=0, atol=0)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compile_limit(self):
        source = NT(_narrow_elements(((2, 2, 4), (3, 3, 4)), "cpu"), ragged_dims=(0, 1))
        compiled = torch.compile(
            lambda value: torch.narrow(value, 2, 0, 1), backend="aot_eager", fullgraph=True, dynamic=True
        )
        with pytest.raises(Exception, match="multi-ragged slicing requires concrete eager extents"):
            compiled(source)

    @pytest.mark.parametrize("dim", (1, 2))
    @pytest.mark.parametrize("factory", (torch.empty_like, torch.ones_like))
    def test_mask(self, device, dim, factory):
        """A public-API composition, not a test of the unavailable external class."""
        inputs = _narrow_elements(((2, 2, 4), (3, 3, 4)), device)
        references = tuple(value.detach().clone().requires_grad_() for value in inputs)
        source = NT(inputs, ragged_dims=(0, 1))
        narrowed = torch.narrow(source, dim, 0, 1)
        mask = factory(narrowed)
        mask.bernoulli_(0.5, generator=torch.Generator(device=device).manual_seed(941)).div_(0.5)
        output = source * mask
        assert mask.requires_grad is False
        assert mask.ragged_dims == (0, 1)
        sampled_masks = tuple(value.detach() for value in mask.unbind())
        expected = tuple(value * sampled for value, sampled in zip(references, sampled_masks))
        actual = output.unbind()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_narrow_structure(output, expected, (0, 1))
        weights = tuple(
            torch.arange(1, value.numel() + 1, device=device, dtype=value.dtype).reshape_as(value) for value in expected
        )
        observed = torch.autograd.grad(sum((x * w).sum() for x, w in zip(actual, weights)), inputs)
        wanted = torch.autograd.grad(sum((x * w).sum() for x, w in zip(expected, weights)), references)
        torch.testing.assert_close(observed, wanted, rtol=0, atol=0)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("method", [False, True])
    def test_static_owner(self, device, backend, method):
        parts = [torch.randn(3, n, 2, device=device, dtype=torch.float64, requires_grad=True) for n in (2, 4)]
        refs = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(1,), batch_first=False) * 1
        expected_source = [part * 1 for part in refs]

        def subset(value):
            return value.narrow(0, -2, 1) if method else torch.narrow(input=value, dim=0, start=-2, length=1)

        run = subset if backend is None else torch.compile(subset, backend=backend, fullgraph=True, dynamic=True)
        result = run(source)
        expected = [part.narrow(0, -2, 1) for part in expected_source]
        torch.testing.assert_close(result.unbind(1), expected)
        torch.testing.assert_close(
            torch.autograd.grad(result.square().sum(), parts, retain_graph=True),
            torch.autograd.grad(sum(part.square().sum() for part in expected), refs, retain_graph=True),
        )
        saved = source.values().square().sum()
        result.mul_(2)
        for part in expected:
            part.mul_(2)
        torch.testing.assert_close(source.unbind(1), expected_source)
        torch.testing.assert_close(
            torch.autograd.grad(source.square().sum(), parts, retain_graph=True),
            torch.autograd.grad(sum(part.square().sum() for part in expected_source), refs),
        )
        with pytest.raises(RuntimeError, match="modified.*inplace|version"):
            torch.autograd.grad(saved, parts)

    @pytest.mark.parametrize("transform", ["grad", "jvp", "vmap"])
    def test_static_transforms(self, device, transform):
        values = torch.randn(6, 2, 3, device=device, dtype=torch.float64)
        direction = torch.randn_like(values)
        source = NT(values.split((2, 4)), ragged_dims=(0,))
        vector = NT(direction.split((2, 4)), ragged_dims=(0,))

        def loss(value):
            return torch.narrow(value, -1, 1, 1).sin().square().sum()

        if transform == "grad":
            actual = torch.func.grad(loss)(source).values()
            expected = torch.func.grad(loss)(values)
        elif transform == "jvp":
            actual = torch.func.jvp(loss, (source,), (vector,))
            expected = torch.func.jvp(loss, (values,), (direction,))
        else:
            actual = torch.vmap(loss, in_dims=-1)(source)
            expected = torch.vmap(loss, in_dims=-1)(values)
        torch.testing.assert_close(actual, expected)

    def test_leaf_gradient(self, packed_sequence):
        nested, values = packed_sequence((3, 5))

        torch.narrow(nested, 1, 0, 2).sum().backward()

        expected = torch.zeros(8, 4)
        expected[0:2] = 1.0
        expected[3:5] = 1.0
        torch.testing.assert_close(values.grad, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compiled_ragged(self):
        parts = _element_values([(3, 4), (5, 4), (2, 4)])
        run = torch.compile(lambda value: torch.narrow(value, 1, 0, 2), backend="aot_eager", fullgraph=True)
        output = run(NT(parts, ragged_dims=(0,)))
        _assert_elements(output, [part.narrow(0, 0, 2) for part in parts])


class TestSplitFamily:

    @pytest.mark.parametrize("operation", [torch.split, torch.chunk, torch.tensor_split, torch.narrow])
    @pytest.mark.parametrize("dim", [0, 1])
    def test_view_gradients(self, device, operation, dim):
        parts = [torch.randn(length, 4, device=device, dtype=torch.float64, requires_grad=True) for length in (5, 6)]

        def select(value, axis):
            if operation is torch.narrow:
                return operation(value, axis, 0, 1)
            argument = 3 if operation is torch.split else 2
            return operation(value, argument, dim=axis)[0]

        source = NT(parts)
        actual = select(source, dim).transpose(-1, -2).unbind()
        if dim == 0:
            selected = select(torch.arange(len(parts)), dim).tolist()
            expected = [parts[index].transpose(-1, -2) for index in selected]
        else:
            expected = [select(part, dim - 1).transpose(-1, -2) for part in parts]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), parts, materialize_grads=True),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts, materialize_grads=True),
        )

    @_split_case_params(_split_cases_named("leading-ragged", "batch-second"))
    def test_split_batch_dimension(self, case_id, shapes, metadata):
        elements = _element_values(shapes)
        nested = NT(elements, **metadata)
        batch_dim = _split_batch_dim_of(metadata.get("batch_first", True))

        parts = torch.split(nested, 2, dim=batch_dim)
        index_parts = torch.split(torch.arange(len(elements)), 2)
        expected = [[elements[int(index)] for index in indices] for indices in index_parts]

        _split_assert_parts_match(parts, expected)

    @pytest.mark.parametrize("operation", ["chunk", "tensor_split"])
    def test_chunk_tensor_split_batch_dimension(self, operation):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        function = getattr(torch, operation)

        parts = function(NT(elements), 2, dim=0)
        index_parts = function(torch.arange(len(elements)), 2)

        _split_assert_parts_match(parts, [[elements[int(index)] for index in indices] for indices in index_parts])

    @_split_case_params(_split_cases_named("leading-ragged", "trailing-ragged", "multi-ragged", "batch-second"))
    def test_split_element_dimensions(self, case_id, shapes, metadata):
        elements = _element_values(shapes)
        nested = NT(elements, **metadata)
        batch_first = metadata.get("batch_first", True)
        for element_dim in range(len(shapes[0])):
            references = [torch.split(element, 2, dim=element_dim) for element in elements]
            dim = _logical_dim(element_dim, batch_first)
            if len({len(reference) for reference in references}) > 1:
                with pytest.raises(ValueError, match="uniform per-element split counts"):
                    torch.split(nested, 2, dim=dim)
                continue

            parts = torch.split(nested, 2, dim=dim)

            _split_assert_parts_match(parts, [list(part) for part in zip(*references)])

    def test_chunk_tensor_split_element_dimensions(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        nested = NT(elements)

        chunked = torch.chunk(nested, 2, dim=2)
        chunk_references = [torch.chunk(element, 2, dim=1) for element in elements]
        _split_assert_parts_match(chunked, [list(part) for part in zip(*chunk_references)])

        split = torch.tensor_split(nested, 3, dim=1)
        split_references = [torch.tensor_split(element, 3, dim=0) for element in elements]
        _split_assert_parts_match(split, [list(part) for part in zip(*split_references)])

    def test_source_empty_shapes(self):
        elements = [torch.arange(2.0), torch.arange(10.0, 13.0)]
        nested = NT(elements, ragged_dims=(0,))

        parts = torch.tensor_split(nested, [0], dim=1)

        references = [torch.tensor_split(element, [0]) for element in elements]
        _split_assert_parts_match(parts, [list(part) for part in zip(*references)])
        empty_parts = torch.tensor_split(nested[:0], [0], dim=1)
        assert [part.shape for part in empty_parts] == [part[:0].shape for part in parts]

    def test_split_sections_and_errors(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        parts = torch.split(NT(elements), [1, 2], dim=0)
        _split_assert_parts_match(parts, [elements[:1], elements[1:]])

        with pytest.raises(ValueError):
            torch.split(NT(elements), [1], dim=0)

    def test_vsplit_hsplit_and_dsplit_axes(self):
        elements = _element_values([(4, 6), (4, 6)])
        nested = NT(elements, ragged_dims=(1,))

        _split_assert_parts_match(torch.vsplit(nested, 2), [elements[:1], elements[1:]])
        _split_assert_parts_match(
            torch.hsplit(nested, 2),
            [[element[:2] for element in elements], [element[2:] for element in elements]],
        )
        _split_assert_parts_match(
            torch.dsplit(nested, 2),
            [[element[:, :3] for element in elements], [element[:, 3:] for element in elements]],
        )

    def test_leaf_gradient(self, packed_sequence):
        nested, values = packed_sequence((3, 5))

        torch.split(nested, 2, dim=2)[0].sum().backward()

        expected = torch.zeros(8, 4)
        expected[:, :2] = 1.0
        torch.testing.assert_close(values.grad, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compiled_static(self):
        parts = _element_values([(3, 4), (5, 4), (2, 4)])
        run = torch.compile(lambda value: torch.split(value, 2, dim=2), backend="aot_eager", fullgraph=True)
        output = run(NT(parts, ragged_dims=(0,)))
        expected = [torch.split(part, 2, dim=1) for part in parts]
        _split_assert_parts_match(output, [list(group) for group in zip(*expected)])


class TestUnbind:

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize(
        "entry,ragged,batch_first,patterns",
        [
            ("torch", (1,), True, (((1, 3), (1, 5)), ((1, 0), (1, 1)))),
            ("method", (0, 1), False, (((2, 3, 2), (4, 1, 2)), ((0, 2, 2), (1, 0, 2)))),
            ("native", (1, 0), True, (((3, 2, 2), (1, 4, 2)), ((2, 0, 2), (1, 1, 2)))),
        ],
        ids=["torch-trailing", "method-multi", "native-permuted"],
    )
    def test_batch(self, device, entry, ragged, batch_first, patterns):
        dim = 0 if batch_first else 1

        def unbind(source):
            if entry == "torch":
                return torch.unbind(source, dim)
            if entry == "method":
                return source.unbind(dim)
            return torch.ops.aten.unbind.int(self=source, dim=dim)

        compiled = torch.compile(unbind, backend="aot_eager", fullgraph=True, dynamic=True)
        for shapes in patterns:
            parts = [torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=ragged, batch_first=batch_first)
            actual = compiled(source)
            assert len(actual) == len(parts)
            assert all(isinstance(part, torch.Tensor) and not isinstance(part, NT) for part in actual)
            torch.testing.assert_close(actual, tuple(references))
            gradients = torch.autograd.grad(sum(part.square().sum() for part in actual), parts)
            reference_gradients = torch.autograd.grad(sum(part.square().sum() for part in references), references)
            torch.testing.assert_close(gradients, reference_gradients)
            with torch.inference_mode():
                torch.testing.assert_close(compiled(source), tuple(references))

    def test_batch_and_static_dimensions(self):
        elements = _element_values([(3, 4), (5, 4), (2, 4)])
        nested = NT(elements, ragged_dims=(0,))

        batch_parts = torch.unbind(nested, dim=0)
        for actual, reference in zip(batch_parts, elements):
            torch.testing.assert_close(actual, reference)

        static_parts = torch.unbind(nested, dim=2)
        references = [torch.unbind(element, dim=1) for element in elements]
        _split_assert_parts_match(static_parts, [list(part) for part in zip(*references)])

    def test_ragged_dimension_is_refused(self):
        nested = NT(_element_values([(3, 4), (5, 4)]), ragged_dims=(0,))

        with pytest.raises(NotImplementedError, match="ragged"):
            torch.unbind(nested, dim=1)


class TestCat:

    def test_singleton_axis(self):
        source = NT([torch.ones(2), torch.ones(3)])
        with pytest.raises(IndexError):
            torch.cat((source,), dim=2)

    @pytest.mark.parametrize("dim", [0, 1])
    def test_empty_promotion(self, device, dim):
        integer = torch.tensor([2**24 + 1], device=device)
        single = torch.ones(1, device=device, dtype=torch.float32)
        empty = torch.empty(0, device=device, dtype=torch.float64)
        result = torch.cat((NT([integer]), NT([single]), empty), dim=dim)
        torch.testing.assert_close(result.values(), torch.cat((integer, single, empty)), rtol=0, atol=0)

    @pytest.mark.parametrize("operand", ["singleton", "dense", "nested"])
    def test_empty_operands(self, device, operand):
        values = torch.arange(5.0, device=device, requires_grad=True)
        source = NT(values.split((2, 3)))
        other = values.detach().double().requires_grad_()
        empty = NT(other.split((2, 3)))[:0] if operand == "nested" else other[:0]
        result = torch.cat((source,)) if operand == "singleton" else torch.cat((source, empty))
        expected = torch.cat((values,)) if operand == "singleton" else torch.cat((values, other[:0]))
        torch.testing.assert_close(result.values(), expected)
        if operand != "singleton":
            torch.testing.assert_close(torch.autograd.grad(result.values().sum(), other)[0], torch.zeros_like(other))
        with torch.no_grad():
            result.values().zero_()
        torch.testing.assert_close(source.values(), values)

    @pytest.mark.parametrize("square", [False, True])
    def test_empty_ragged_axis(self, device, square):
        parts = [torch.randn(n, n if square else 4, device=device, requires_grad=True) for n in (2, 3)]
        empty = NT(parts)[:0]
        result = torch.cat((empty, empty), dim=1)
        torch.testing.assert_close(result.tensor, torch.cat((empty.tensor, empty.tensor), dim=1))
        torch.testing.assert_close(
            torch.autograd.grad(result.values().sum(), parts), tuple(torch.zeros_like(part) for part in parts)
        )

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("dense", [True, False])
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_dynamic_cat(self, device, batch_first, dense, backend):
        dim = 1 if batch_first else 0
        compiled = torch.compile(lambda a, b: torch.cat((a, b), dim), backend=backend, fullgraph=True, dynamic=True)
        for lengths, right_lengths in (((2, 4), (1, 1)), ((3, 5), (1, 1)), ((0, 0), (0, 0))):
            parts = [torch.randn(length, 3, device=device, requires_grad=True) for length in lengths]
            right = [torch.randn(length, 3, device=device, requires_grad=True) for length in right_lengths]
            source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
            if dense:
                other = torch.stack(right, dim=0 if batch_first else 1).detach().requires_grad_()
                operands = (*parts, other)
                reference = [
                    torch.cat((part, other.select(0 if batch_first else 1, i))) for i, part in enumerate(parts)
                ]
            else:
                other = NT(right, ragged_dims=(0,), batch_first=batch_first)
                operands = (*parts, *right)
                reference = [torch.cat((left, value)) for left, value in zip(parts, right)]
            output = compiled(source, other)
            torch.testing.assert_close(output.unbind(0 if batch_first else 1), tuple(reference))
            gradients = torch.autograd.grad(output.values().square().sum(), operands)
            expected = torch.autograd.grad(sum(value.square().sum() for value in reference), operands)
            torch.testing.assert_close(gradients, expected)

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="spatial NestedTensor conv2d requires CUDA")
    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_spatial_cat(self, backend):

        def model(images, cls, weight):
            tokens = F.conv2d(images, weight, stride=2).flatten(2).transpose(1, 2)
            return torch.cat((cls.expand(2, -1, -1), tokens), dim=1)

        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        for shapes in [((4, 10), (8, 6)), ((8, 10), (2, 4))]:
            parts = [torch.randn(3, *shape, device="cuda", requires_grad=True) for shape in shapes]
            cls = torch.randn(1, 1, 3, device="cuda", requires_grad=True)
            weight = torch.randn(3, 3, 2, 2, device="cuda", requires_grad=True)
            output = compiled(NT(parts, ragged_dims=(1, 2)), cls, weight)
            reference = [
                torch.cat((cls[0], F.conv2d(part.unsqueeze(0), weight, stride=2).squeeze(0).flatten(1).T))
                for part in parts
            ]
            torch.testing.assert_close(output.unbind(), tuple(reference), rtol=1e-4, atol=1e-4)
            operands = (*parts, cls, weight)
            gradients = torch.autograd.grad(output.values().square().sum(), operands)
            expected = torch.autograd.grad(sum(value.square().sum() for value in reference), operands)
            torch.testing.assert_close(gradients, expected, rtol=1e-4, atol=1e-4)

    @_split_case_params(
        _split_cases_named(
            "leading-ragged",
            "trailing-ragged",
            "multi-ragged",
            "batch-second",
            "empty-segment",
        )
    )
    def test_batch_dimension(self, case_id, shapes, metadata):
        left = _element_values(shapes)
        right = _element_values(shapes, offset=7.0)
        batch_dim = _split_batch_dim_of(metadata.get("batch_first", True))

        output = torch.cat((NT(left, **metadata), NT(right, **metadata)), dim=batch_dim)

        _assert_elements(output, [*left, *right])

    @_split_case_params(_split_cases_named("leading-ragged", "trailing-ragged", "multi-ragged", "batch-second"))
    def test_element_dimensions(self, case_id, shapes, metadata):
        left = _element_values(shapes)
        right = _element_values(shapes, offset=7.0)
        batch_first = metadata.get("batch_first", True)
        for element_dim in range(len(shapes[0])):

            output = torch.cat(
                (NT(left, **metadata), NT(right, **metadata)),
                dim=_logical_dim(element_dim, batch_first),
            )

            _assert_elements(
                output,
                [torch.cat((a, b), dim=element_dim) for a, b in zip(left, right)],
            )

    def test_projected_layout(self):
        projected = _split_projected_case()
        elements = list(projected)

        output = torch.cat((projected, projected), dim=2)

        _assert_elements(output, [torch.cat((element, element), dim=1) for element in elements])

    def test_aligns_static_orders_and_gradients(self):
        lengths = (3, 5)
        left_template = NT([torch.empty(length, 10, 2) for length in lengths], ragged_dims=(0,))
        middle_template = NT([torch.empty(length, 2, 64) for length in lengths], ragged_dims=(0,))
        right_template = NT([torch.empty(length, 2, 4) for length in lengths], ragged_dims=(0,))
        left_values = torch.randn_like(left_template.values(), requires_grad=True)
        middle_values = torch.randn_like(middle_template.values(), requires_grad=True)
        right_values = torch.randn_like(right_template.values(), requires_grad=True)
        left = left_template.packed_like(left_values).movedim(2, 3)
        middle = middle_template.packed_like(middle_values)
        right = right_template.packed_like(right_values)
        expected = torch.cat(
            (left_values, middle_values.movedim(1, 2), right_values.movedim(1, 2)),
            dim=1,
        )

        output = torch.cat((left, middle, right), dim=-1)

        leaves = (left_values, middle_values, right_values)
        cotangent = torch.randn_like(expected)
        actual_gradients = torch.autograd.grad(output.values(), leaves, cotangent)
        expected_gradients = torch.autograd.grad(expected, leaves, cotangent)
        assert output.shape == torch.Size((2, 5, 2, 78))
        torch.testing.assert_close(output.values(), expected)
        for actual, reference in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, reference)

    def test_batch_dimension_validates_static_extents(self):
        left = NT([torch.randn(3, 4), torch.randn(5, 4)])
        right = NT([torch.randn(3, 6), torch.randn(5, 6)])

        with pytest.raises(ValueError, match="cannot make element dimension"):
            torch.cat((left, right), dim=0)

    @pytest.mark.parametrize(
        "groups",
        [
            [[(4, 3), (4, 5)], [(4, 2)]],
            [[(3, 4), (5, 4)], [(4, 3), (4, 5)]],
        ],
        ids=["single-sample", "different-inferred-orders"],
    )
    def test_inferred_batch_layouts(self, groups):
        elements = []
        operands = []
        for position, shapes in enumerate(groups):
            group = _element_values(shapes, offset=7.0 * position)
            elements.extend(group)
            operands.append(NT(group))

        _assert_elements(torch.cat(operands, dim=0), elements)

    def test_accepts_a_dense_batch_operand(self):
        elements = _element_values([(4, 3), (4, 5)])
        dense = _element_values([(4, 2)], offset=7.0)[0]

        _assert_elements(torch.cat((NT(elements), dense), dim=0), [*elements, dense])

    def test_ragged_schema_error(self):
        left = _element_values([(2, 3), (1, 3)])
        right = _element_values([(2, 4), (1, 4)], offset=7.0)

        with pytest.raises(ValueError, match="no operand varies"):
            torch.cat((NT(left), NT(right)), dim=0)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("static_axis", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_axis_gradients(self, device, batch_first, static_axis, reverse):
        parts = [torch.randn(n, 3, device=device, dtype=torch.float64, requires_grad=True) for n in (0, 2, 4)]
        source = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        dense = torch.randn(
            (3, 4, 2) if static_axis else (3, 1, 3), device=device, dtype=torch.float64, requires_grad=True
        )
        operand = dense if batch_first else dense.movedim(0, 1)
        dim = 2 if static_axis else (1 if batch_first else 0)
        output = torch.cat((operand, source) if reverse else (source, operand), dim=dim)
        additions = [dense[i, : part.shape[0]] if static_axis else dense[i] for i, part in enumerate(parts)]
        wanted = [
            torch.cat((addition, part) if reverse else (part, addition), dim=1 if static_axis else 0)
            for part, addition in zip(parts, additions)
        ]
        torch.testing.assert_close(output.values(), torch.cat(wanted))
        expected_shapes = torch.tensor([list(value.shape) for value in wanted])
        torch.testing.assert_close(output.element_sizes().cpu(), expected_shapes)
        cotangent = torch.linspace(-0.8, 1.2, output.values().numel(), device=device, dtype=torch.float64).reshape_as(
            output.values()
        )
        gradients = torch.autograd.grad(output.values(), (*parts, dense), cotangent, retain_graph=True)
        references = torch.autograd.grad(torch.cat(wanted), (*parts, dense), cotangent)
        for gradient, reference in zip(gradients, references, strict=True):
            torch.testing.assert_close(gradient, reference)

    @pytest.mark.parametrize("joining_axis", [0, 1, 2])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("static_prefix", [True, False])
    @pytest.mark.parametrize("reverse", [True, False])
    @pytest.mark.parametrize("both_ragged", [True, False])
    def test_shapes_gradients(self, device, joining_axis, batch_first, static_prefix, reverse, both_ragged):
        left_shapes = [[0, 2, 3], [2, 3, 4], [3, 4, 2]]
        right_shapes = [list(shape) for shape in left_shapes]
        for index, shape in enumerate(right_shapes):
            shape[joining_axis] = [2, 0, 1][index] if both_ragged else 1
        left = [torch.randn(*shape, 2, device=device, dtype=torch.float64, requires_grad=True) for shape in left_shapes]
        right = [
            torch.randn(*shape, 2, device=device, dtype=torch.float64, requires_grad=True) for shape in right_shapes
        ]
        left_values = [value.movedim(-1, 0) for value in left] if static_prefix else left
        right_values = [value.movedim(-1, 0) for value in right] if static_prefix else right
        ragged_dims = (1, 2, 3) if static_prefix else (0, 1, 2)
        element_join = joining_axis + int(static_prefix)
        right_ragged = ragged_dims if both_ragged else tuple(axis for axis in ragged_dims if axis != element_join)
        first = NestedTensor(left_values, ragged_dims=ragged_dims, batch_first=batch_first)
        second = NestedTensor(right_values, ragged_dims=right_ragged, batch_first=batch_first)
        operands = (second, first) if reverse else (first, second)
        logical_join = element_join + (1 if batch_first or element_join else 0)
        output = torch.cat(operands, dim=logical_join)
        expected_parts = [
            torch.cat((b, a) if reverse else (a, b), dim=element_join)
            for a, b in zip(left_values, right_values, strict=True)
        ]
        expected = torch.cat(
            [value.movedim(0, -1).flatten(0, 2) if static_prefix else value.flatten(0, 2) for value in expected_parts]
        )
        torch.testing.assert_close(output.values(), expected)
        expected_sizes = torch.tensor([list(value.shape) for value in expected_parts])
        torch.testing.assert_close(output.element_sizes().cpu(), expected_sizes)
        assert output.ragged_dims == ragged_dims
        expected_outer = [max(shape[axis] for shape in expected_sizes.tolist()) for axis in range(4)]
        expected_outer.insert(0 if batch_first else 1, 3)
        assert tuple(output.shape) == tuple(expected_outer)
        cotangent = torch.linspace(-0.8, 1.2, output.values().numel(), device=device, dtype=torch.float64).reshape_as(
            output.values()
        )
        gradients = torch.autograd.grad(output.values(), (*left, *right), cotangent, retain_graph=True)
        references = torch.autograd.grad(expected, (*left, *right), cotangent)
        for observed, wanted in zip(gradients, references, strict=True):
            torch.testing.assert_close(observed, wanted)

    def test_reduction_identity(self, device):
        parts = [torch.randn(2, 2, device=device), torch.randn(3, 3, device=device)]
        source = NestedTensor(parts, ragged_dims=(0, 1))
        identity = torch.zeros_like(source.mean(dim=-1, keepdim=True))
        output = torch.cat((source, identity), dim=-1)
        expected = torch.cat([torch.cat((part, torch.zeros_like(part[:, :1])), dim=-1).flatten() for part in parts])
        torch.testing.assert_close(output.values(), expected)
        torch.testing.assert_close(output.element_sizes().cpu(), torch.tensor([[2, 3], [3, 4]]))

    def test_nonjoining_mismatch(self, device):
        left = NestedTensor([torch.ones(2, 3, device=device), torch.ones(4, 5, device=device)], ragged_dims=(0, 1))
        right = NestedTensor([torch.ones(3, 1, device=device), torch.ones(4, 1, device=device)], ragged_dims=(0,))
        with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
            torch.cat((left, right), dim=-1)

    def test_concat_aliases(self):
        left = _element_values([(3, 4), (5, 4)])
        right = _element_values([(3, 4), (5, 4)], offset=7.0)

        for alias in (torch.concat, torch.concatenate):
            _assert_elements(alias((NT(left), NT(right)), dim=0), [*left, *right])

    @pytest.mark.parametrize("dim", [0, 1], ids=["batch", "ragged"])
    def test_leaf_gradient(self, dim, packed_sequence):
        left, left_values = packed_sequence((3, 5))
        right, right_values = packed_sequence((2, 4))

        torch.cat((left, right), dim=dim).sum().backward()

        torch.testing.assert_close(left_values.grad, torch.ones(8, 4))
        torch.testing.assert_close(right_values.grad, torch.ones(6, 4))

    @pytest.mark.usefixtures("isolated_compiler")
    @pytest.mark.parametrize("dim", [0, 1], ids=["batch", "ragged"])
    def test_repeated_input_gradient(self, device, dim):
        values = torch.randn(5, 3, device=device, requires_grad=True)
        source = NestedTensor(values.split((2, 3)), ragged_dims=(0,))
        compiled = torch.compile(
            lambda value: torch.cat((value, value), dim=dim),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        output = compiled(source)
        expected = list(source) * 2 if dim == 0 else [torch.cat((part, part)) for part in source]
        for actual, reference in zip(output, expected):
            torch.testing.assert_close(actual, reference)
        gradient = torch.autograd.grad(output.values().sum(), values)[0]
        torch.testing.assert_close(gradient, torch.full_like(values, 2))

    @pytest.mark.usefixtures("isolated_compiler")
    def test_dynamic_batch_cat(self):
        compiled = torch.compile(
            lambda a, b: torch.cat((a, b), dim=0),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        for lengths in ((3, 5), (2, 7)):
            left = [torch.randn(length, 4) for length in lengths]
            right = [torch.randn(length + 1, 4) for length in lengths]

            output = compiled(
                NT(left, ragged_dims=(0,)),
                NT(right, ragged_dims=(0,)),
            )

            _assert_elements(output, [*left, *right])

    @pytest.mark.usefixtures("isolated_compiler")
    def test_static_order_compiled_gradients(self):
        def run(left_template, left, middle_template, middle, right_template, right):
            left_nested = left_template.packed_like(left).movedim(2, 3)
            middle_nested = middle_template.packed_like(middle)
            right_nested = right_template.packed_like(right)
            return torch.cat((left_nested, middle_nested, right_nested), dim=-1).values()

        compiled = torch.compile(run, backend="aot_eager", fullgraph=True, dynamic=True)
        for lengths in ((2, 3), (3, 5)):
            left_template = NT([torch.empty(length, 10, 2) for length in lengths], ragged_dims=(0,))
            middle_template = NT([torch.empty(length, 2, 64) for length in lengths], ragged_dims=(0,))
            right_template = NT([torch.empty(length, 2, 4) for length in lengths], ragged_dims=(0,))
            left = torch.randn_like(left_template.values(), requires_grad=True)
            middle = torch.randn_like(middle_template.values(), requires_grad=True)
            right = torch.randn_like(right_template.values(), requires_grad=True)
            expected = torch.cat(
                (left, middle.movedim(1, 2), right.movedim(1, 2)),
                dim=1,
            )

            output = compiled(left_template, left, middle_template, middle, right_template, right)

            leaves = (left, middle, right)
            cotangent = torch.randn_like(expected)
            actual_gradients = torch.autograd.grad(output, leaves, cotangent, retain_graph=True)
            expected_gradients = torch.autograd.grad(expected, leaves, cotangent)
            torch.testing.assert_close(output, expected)
            for actual, reference in zip(actual_gradients, expected_gradients):
                torch.testing.assert_close(actual, reference)

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compiled_batch(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        left, right = _element_values(shapes), _element_values(shapes, offset=7)
        run = torch.compile(lambda a, b: torch.cat((a, b), dim=0), backend="aot_eager", fullgraph=True)
        output = run(NT(left, ragged_dims=(0,)), NT(right, ragged_dims=(0,)))
        _assert_elements(output, [*left, *right])


class TestBatchTransforms:

    @pytest.mark.parametrize("operation", ["stack", "movedim", "permute"])
    def test_values(self, device, operation):
        parts = [torch.randn(length, 3, device=device, dtype=torch.float64, requires_grad=True) for length in (2, 5)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(0,))
        if operation == "stack":
            output = torch.stack((source, source.sin()), dim=0)
            expected = [torch.stack((part, part.sin())) for part in references]
            shape = (2, 2, 5, 3)
        else:
            output = torch.movedim(source, 0, 1) if operation == "movedim" else torch.permute(source, (1, 0, 2))
            expected = references
            shape = (5, 2, 3)
        assert output.batch_first is False
        assert output.shape == shape
        torch.testing.assert_close(output.unbind(1), expected)
        restored = torch.permute(output, (1, 0, *range(2, output.dim())))
        assert restored.batch_first is True
        torch.testing.assert_close(restored.unbind(0), expected)
        probes = [torch.randn_like(part) for part in expected]
        actual_gradients = torch.autograd.grad(
            sum((part * probe).sum() for part, probe in zip(restored, probes)), parts
        )
        reference_gradients = torch.autograd.grad(
            sum((part * probe).sum() for part, probe in zip(expected, probes)), references
        )
        torch.testing.assert_close(actual_gradients, reference_gradients)

    def test_limit(self):
        source = NT([torch.zeros(2, 3), torch.zeros(5, 3)], ragged_dims=(0,))
        with pytest.raises(ValueError, match="position zero or one"):
            torch.permute(source, (1, 2, 0))
        with pytest.raises(ValueError, match="position zero or one"):
            torch.movedim(source, 0, 2)


class TestStack:

    @pytest.mark.parametrize("batch_first", [False, True])
    def test_element_dimension(self, batch_first):
        shapes = [(3, 4), (5, 4), (2, 4)]
        left = _element_values(shapes)
        right = _element_values(shapes, offset=7.0)
        dim = 2

        output = torch.stack(
            (NT(left, batch_first=batch_first), NT(right, batch_first=batch_first)),
            dim=dim,
        )

        _assert_elements(output, [torch.stack((a, b), dim=1) for a, b in zip(left, right)])

    @pytest.mark.parametrize("dim", [0, 1])
    def test_batch_limit(self, dim):
        nested = NT(_element_values([(3, 4), (5, 4)]), batch_first=False)

        with pytest.raises(NotImplementedError, match="batch dimension"):
            torch.stack((nested, nested), dim=dim)

    def test_common_stack_aliases(self):
        left = _element_values([(3, 4), (5, 4)])
        right = _element_values([(3, 4), (5, 4)], offset=7.0)
        nested_left, nested_right = NT(left), NT(right)

        _assert_elements(torch.vstack((nested_left, nested_right)), [*left, *right])
        _assert_elements(
            torch.hstack((nested_left, nested_right)),
            [torch.cat((a, b), dim=0) for a, b in zip(left, right)],
        )
        _assert_elements(
            torch.dstack((nested_left, nested_right)),
            [torch.cat((a, b), dim=1) for a, b in zip(left, right)],
        )

    @pytest.mark.usefixtures("isolated_compiler")
    def test_compiled_static(self):
        shapes = [(3, 4), (5, 4), (2, 4)]
        left, right = _element_values(shapes), _element_values(shapes, offset=7)
        run = torch.compile(lambda a, b: torch.stack((a, b), dim=2), backend="aot_eager", fullgraph=True)
        output = run(NT(left, ragged_dims=(0,)), NT(right, ragged_dims=(0,)))
        _assert_elements(output, [torch.stack((a, b), dim=1) for a, b in zip(left, right)])


class TestMethodAndAliasSpellings:

    def test_method_forms(self):
        elements = _element_values([(3, 4), (5, 4)])
        nested = NT(elements)

        _assert_elements(nested.narrow(0, 0, 1), elements[:1])
        _split_assert_parts_match(nested.split(1, dim=0), [[elements[0]], [elements[1]]])
        _split_assert_parts_match(nested.chunk(2, dim=0), [[elements[0]], [elements[1]]])
        _split_assert_parts_match(nested.tensor_split(2, dim=0), [[elements[0]], [elements[1]]])
        for actual, reference in zip(nested.unbind(0), elements):
            torch.testing.assert_close(actual, reference)

    def test_tensor_split_accepts_tensor_indices(self):
        elements = _element_values([(3, 4), (5, 4)])

        parts = torch.tensor_split(NT(elements), torch.tensor([1]), dim=0)

        _split_assert_parts_match(parts, [elements[:1], elements[1:]])


class TestDenseMask:

    @pytest.mark.parametrize("layout", ["vector", "matrix", "static"])
    def test_values(self, device, layout):
        shapes = {"vector": ((3,), (5,)), "matrix": ((2, 3), (3, 2)), "static": ((2, 3), (2, 5))}[layout]
        masks = [torch.arange(math.prod(shape), device=device).reshape(shape) % 2 == 0 for shape in shapes]
        mask = NT(masks, ragged_dims=(1,) if layout == "static" else tuple(range(len(shapes[0]))))
        logical_shape = tuple(max(shape[axis] for shape in shapes) for axis in range(len(shapes[0])))
        reference_mask = torch.zeros((2, *logical_shape), device=device, dtype=torch.bool)
        for i, part in enumerate(masks):
            reference_mask[(i, *(slice(0, size) for size in part.shape))] = part
        tail = (2,) if layout == "vector" else ()
        values = torch.randn(2, *logical_shape, *tail, device=device, dtype=torch.float64, requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        output = values[mask]
        expected = reference_values[reference_mask]
        torch.testing.assert_close(output, expected)
        probe = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(output, values, probe), torch.autograd.grad(expected, reference_values, probe)
        )

        for method in (False, True):
            values = values.detach().requires_grad_()
            reference_values = values.detach().clone().requires_grad_()
            updates = [
                torch.randn(int(part.sum()), *tail, device=device, dtype=torch.float64, requires_grad=True)
                for part in masks
            ]
            references = [part.detach().clone().requires_grad_() for part in updates]
            source = values * 2
            expected = reference_values * 2
            alias = source.detach()
            if method:
                source.index_put_((mask,), NT(updates, ragged_dims=(0,)))
                expected.index_put_((reference_mask,), torch.cat(references))
            else:
                source[mask] = NT(updates, ragged_dims=(0,))
                expected[reference_mask] = torch.cat(references)
            torch.testing.assert_close(source, expected)
            torch.testing.assert_close(alias, expected)
            probe = torch.randn_like(expected)
            torch.testing.assert_close(
                torch.autograd.grad(source, (values, *updates), probe),
                torch.autograd.grad(expected, (reference_values, *references), probe),
            )

    def test_errors(self):
        mask = NT([torch.tensor([True, False]), torch.tensor([False, True])], ragged_dims=(0,))
        with pytest.raises(IndexError, match="mask shape"):
            torch.ones(2, 3)[mask]
        source = torch.ones(2, 2, requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            source.index_put_((mask,), torch.ones(2))
