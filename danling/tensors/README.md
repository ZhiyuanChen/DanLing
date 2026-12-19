# Tensor

The `danling.tensors` module provides utilities for handling tensors with variable lengths in batched operations.
The core feature is the [`NestedTensor`][danling.tensors.NestedTensor] class which allows efficient representation of sequences of different lengths without excessive padding.

## Overview

In many deep learning tasks, especially those involving sequences (text, time series, etc.), each example in a batch may have a different length. Traditional approaches include:

1. **Padding**: Adding placeholder values to make all examples the same length (wastes computation)
2. **Bucketing**: Grouping similar-length examples (complicates training)
3. **Processing one sample at a time**: Slow and inefficient

The `NestedTensor` solves these problems by providing:

- A way to store variable-length tensors in a single object
- Automatic padding and mask generation for efficient computation
- Transparent access to the original tensors or padded representations
- Support for 615+ PyTorch operations via a multi-level dispatch system

## Key Components

- [`NestedTensor`][danling.tensors.NestedTensor]: Main class for handling variable-length tensors in a batch.
- [`PNTensor`][danling.tensors.PNTensor]: A tensor wrapper that can be converted to NestedTensor by PyTorch DataLoader.
- `tensor()`: Function to create a [`PNTensor`][danling.tensors.PNTensor] object (similar to `torch.tensor()`).
- [`NestedTensorFuncRegistry`][danling.tensors.NestedTensorFuncRegistry]: Registry for `torch.*` and `F.*` dispatch handlers.
- [`NestedTensorAtenRegistry`][danling.tensors.NestedTensorAtenRegistry]: Registry for `aten` dispatch handlers.

## Quick Start

### Creating a NestedTensor

```python
import torch
from danling.tensors import NestedTensor

# Create from a list of tensors with different lengths
tensor1 = torch.tensor([1, 2, 3])
tensor2 = torch.tensor([4, 5])
nested = NestedTensor(tensor1, tensor2)

# Access properties
print(nested.tensor)  # Padded tensor: [[1, 2, 3], [4, 5, 0]]
print(nested.mask)    # Mask: [[True, True, True], [True, True, False]]
print(nested.values())  # Concatenated: [1, 2, 3, 4, 5]

# Index operations
print(nested[0])      # First tensor: [1, 2, 3]
print(nested[:, 1:])  # Slice: NestedTensor([[2, 3], [5]])
```

### Creating from Non-Tensor Data

```python
from danling.tensors import NestedTensor

# Create directly from lists
nested = NestedTensor([1, 2, 3], [4, 5])
print(nested)  # NestedTensor([[1, 2, 3], [4, 5]])
print(nested.tolist())  # [[1, 2, 3], [4, 5]]
```

### Converting to torch.nested_tensor

```python
import torch
from danling.tensors import NestedTensor

nested = NestedTensor([1.0, 2.0, 3.0], [4.0, 5.0])

# Convert to PyTorch's native nested tensor
native = nested.to_torch_nested()
print(type(native))  # <class 'torch.Tensor'> (nested layout)
```

## Working with NestedTensor

### Operations

NestedTensor supports many PyTorch operations:

```python
# Arithmetic operations
result = nested + 10
result = nested * 2

# Type conversion
float_nested = nested.float()
half_nested = nested.half()

# Device movement
gpu_nested = nested.cuda()
cpu_nested = gpu_nested.cpu()

# Shape operations
print(nested.shape)  # torch.Size([2, 3])
print(nested.size(0))  # 2
```

### Unpacking

You can easily convert back to original tensors:

```python
# Get as a list of lists
data = nested.tolist()

# Get as a tuple of (padded_tensor, mask)
tensor, mask = nested.tensor_mask

# Access individual items
first_item = nested[0]  # Returns the first tensor
```

### Grouped statistics

For ragged reductions, `var_mean` and `std_mean` use the same arithmetic mean
for the reported value and for centering gradients. For a mixture of finite
values and a single infinity, the mean has the sign of that infinity and the
variance is NaN. Dense PyTorch's paired reductions can instead return a NaN
mean depending on the device and reduction order.

### Classification

`F.cross_entropy` and `F.nll_loss` take classes on the first axis of each
sample. Move the class axis of sequence scores before computing either loss.
For `[B, T, C]` use `scores.movedim(-1, 1)`. For `[T, B, C]` use
`scores.transpose(0, 2)`. Both forms take `[B, T]` integer labels. Dense
labels are read only at valid positions. A nested label tensor can use a
different packed order as long as its sample shapes match. Dense scores
always follow PyTorch's `[B, C, ...]` layout, including when nested index
or probability labels place the batch on the second axis.

When a compiled training function returns both a differentiable nested score
tensor and its loss, using only the loss in backward can fail on PyTorch
2.14 development builds. AOTAutograd supplies a plain zero tensor for the
unused subclass output. Return `scores.detach()` for metrics, or return the
differentiable scores and compute the loss outside the compiled function.

### Categorical sampling

Use `danling.distributions.Categorical` for NestedTensor parameters. It extends
the PyTorch interface, keeps parameter validation enabled, and samples only real
probability rows with native `torch.multinomial`. The result retains the current
ragged layout and uses zero padding for integer category indices. Dense inputs
use PyTorch's existing sampling implementation. Torch itself is unchanged.

```python
from danling import Categorical

distribution = Categorical(logits=nested_logits)
samples = distribution.sample()
log_prob = distribution.log_prob(samples)
```

NestedTensor sampling supports no sample prefix, or one sample axis before a
batch-leading input. More sample axes require a layout with its batch axis
beyond the currently supported positions zero and one.

## Architecture

NestedTensor uses a **packed representation** that stores all variable-length elements concatenated into a single contiguous tensor, tracked by offset metadata:

- `_values`: All element tensors concatenated along dim 0 (e.g., shape `[total_elements, *]`)
- `_offsets`: Cumulative element counts, shape `(B+1,)`, marking where each element starts/ends
- `_physical_shape`: Per-element shapes, shape `(B, ndim)`, recording each element's original dimensions

This avoids the waste of padding in the internal representation while allowing efficient batch operations.

### Dispatch System

Operations on NestedTensor are handled by a **three-tier dispatch system**, ordered from fastest to most flexible:

**Level 1 — Aten dispatch** (`aten_functions.py`): Operates on packed values via `__torch_dispatch__`. Elementwise operations, many reductions, softmax, and layer normalization have direct packed paths. Some segmented operations invoke native kernels separately per sample to preserve their numerical semantics.

**Level 2 — Torch function dispatch** (`torch_functions.py`): Intercepts `torch.*` calls via `__torch_function__`. Handles ops that need dimension translation (e.g., `torch.flatten`, `torch.softmax` with non-default dim), multi-operand dispatch (e.g., `torch.einsum`), per-element matrix ops (e.g., `torch.det`, `torch.linalg.svd`), and fused attention (`torch._native_multi_head_attention`, `torch._transformer_encoder_layer_fwd`).

**Level 3 — NN function dispatch** (`nn_functions.py`): Also via `__torch_function__`, handles `torch.nn.functional.*` ops including convolutions, pooling, normalization, attention, embedding, activations (F.relu, F.gelu, F.silu, ...), and loss functions. Transformer-hot ops use packed fast paths; supported inplace activations update the packed values and invalidate materialized views, subject to ordinary autograd leaf/view restrictions.

**Fallback**: Any aten op without an explicit handler falls back to `per_element_fallback`, which unpacks to individual tensors, applies the op element-by-element, and repacks. Under `torch.compile`, DanLing prefers explicit failure over silently entering those eager-only fallbacks.

`torch.diff` and `Tensor.diff` support eager and dynamic fullgraph execution along
per-element and batch axes, including single- and multi-ragged layouts, higher orders,
boolean differences, and dense or nested `prepend`/`append` operands. Each
sample uses its own valid extent; supplied dense boundary padding is ignored.
Zero-order differences return an independent copy, following native PyTorch.
Batch differences broadcast adjacent samples and validate every difference order.
`out=` writes into a NestedTensor or a padded dense Tensor. Eager execution can
resize the destination; compiled dense outputs must already have the result's
shape. Positive-order `out=` follows native PyTorch's autograd restriction,
while zero-order copies remain differentiable and require an exact dtype match.
Compiled NestedTensor outputs passed through `out=` are explicitly rejected:
Inductor's wrapper mutation path does not update packed child version counters,
which would let backward silently use modified values through existing aliases.

`F.conv1d` has a packed training path for `(channels, length_i)` elements
with a static channel axis and `ragged_dims=(1,)`. It supports ordinary,
grouped and depthwise convolution, stride and dilation, integer padding,
`"valid"`, and stride-one `"same"` padding. Ordinary spatial convolutions share
the native tile engine with Conv2d, using height-one tiles and the requested
stride. Stride-one depthwise convolutions reduce each sample's real output
taps, preserving nonfinite values and their gradients across sample boundaries.
They use explicit zero padding and add bias after the dot product. Native
implicit-padding backends can propagate nonfinite padding products differently.
Both support `torch.compile(fullgraph=True, dynamic=True)`, with independent
sample boundaries. For a width-4 depthwise causal convolution with dilation 1:

```python
output = F.silu(F.conv1d(input, weight, bias, padding=3, groups=channels)[..., :-3])
```

The relative slice removes three positions from each sample independently.
Compiling ragged slices with data-dependent output lengths requires
`torch._dynamo.config.capture_dynamic_output_shape_ops = True`.

`F.conv2d` supports dynamic fullgraph training for `(channels, height_i, width_i)`
elements with a static channel axis and `ragged_dims=(1, 2)`. It gathers
per-sample spatial tiles into a bounded buffer and uses native PyTorch convolution,
including input, weight and bias gradients. Stride, dilation, groups, integer
padding, `"valid"`, and stride-one `"same"` follow PyTorch semantics. Tensor
metadata plans the tiles and restores only valid output positions. Pointwise
convolutions retain their packed linear path. Eager execution uses exact tile
counts when CPU geometry is concrete. Supported CUDA copies reuse fused packing
and unpacking kernels for stride and dilation, preserving the coverage of
actually sampled input coordinates. Tracing and transforms use equivalent Tensor operations
with the same tile layout and native convolution. Other spatial layouts, spatial
extents derived entirely from tensor data, and `F.conv3d` remain outside this
fullgraph contract.

```text
torch.some_op(nested_tensor)
    │
    ▼
__torch_function__  ──── handler in TorchFuncRegistry? ──── yes ──→ dispatch
    │ no
    ▼
aten decomposition  (PyTorch lowers to aten ops)
    │
    ▼
__torch_dispatch__  ──── handler in NestedTensorAtenRegistry? ──── yes ──→ dispatch
    │ no
    ▼
per_element_fallback  (unpack → apply per element → repack)
```

### Key Internal Helpers

- `from_packed(values, offsets, shape_tensor, ...)`: Public constructor sharing packed storage and preserving its autograd history.
- `_from_packed_raw(...)`: Internal geometry construction for native dispatch and autograd bridges; wrapper fields and cache state are installed by one atomic factory.
- `_map_storage_serial(input, fn)`: Per-element slow path — applies `fn` to each element via `_unpack()`. Used when ops need individual element dimensionality.
- `_translate_non_batch_dim(nt, dim)`: Converts a NestedTensor dim index to the corresponding element-level dim (skipping the batch dimension).

## Integration with PyTorch DataLoader

The `PNTensor` class makes it easy to use `NestedTensor` with PyTorch's DataLoader:

```python
from torch.utils.data import Dataset, DataLoader
from danling.tensors import PNTensor

class VariableLengthDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Return a PNTensor; DataLoader collates it into NestedTensor.
        return PNTensor(self.data[idx])

# Example usage
dataset = VariableLengthDataset([
    [1, 2, 3],
    [4, 5],
    [6, 7, 8, 9]
])
dataloader = DataLoader(dataset, batch_size=3)

# The batches are NestedTensor objects
for batch in dataloader:
    print(type(batch))  # <class 'danling.tensors.nested_tensor.NestedTensor'>
    print(batch.tensor)  # Padded tensor
    print(batch.mask)    # Mask
```

## Advanced Usage

### Custom Collation

If you need more control over collation:

```python
from torch.utils.data import DataLoader
from danling.tensors import NestedTensor

def custom_collate_fn(batch):
    return NestedTensor(*batch)

dataloader = DataLoader(
    dataset,
    batch_size=32,
    collate_fn=custom_collate_fn
)
```

### Working with PyTorch Models

`NestedTensor` works natively with PyTorch's built-in transformer and vision models — no padding or masks needed:

```python
import torch.nn as nn
from danling.tensors import NestedTensor

# Variable-length sequences
nt = NestedTensor([torch.randn(3, 512), torch.randn(7, 512)])

# Passes directly through nn.TransformerEncoder, nn.Transformer, etc.
encoder = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True),
    num_layers=6,
)
output = encoder(nt)  # NestedTensor — only real tokens computed

# Also works with torchvision models for variable-size images
import torchvision.models as models
resnet = models.resnet18()
images = NestedTensor([torch.randn(3, 224, 224), torch.randn(3, 160, 160)])
features = resnet(images)
```

For models that require padded input (e.g., HuggingFace transformers), materialize with `.tensor` and `.mask`:

```python
outputs = model(
    input_ids=nested_inputs.tensor,
    attention_mask=nested_inputs.mask
)
```

### Extending with New Operations

You can register new `torch.*` functions to work with NestedTensor:

```python
import torch
from danling.tensors.ops import NestedTensorFuncRegistry

@NestedTensorFuncRegistry.implement(torch.my_custom_op)
def my_custom_op(input, *args, **kwargs):
    # Shape-preserving elementwise ops can reuse the reference structure.
    values = torch.my_custom_op(input.values(), *args, **kwargs)
    return input.packed_like(values)
```

For ops that are purely elementwise on the packed data, register at the aten level instead:

```python
from danling.tensors.ops import NestedTensorAtenRegistry
aten = torch.ops.aten

@NestedTensorAtenRegistry.implement(aten.my_op.default, compile_safe=True)
def _my_handler(func, args, kwargs):
    source = args[0]
    values = func(source.values(), *args[1:], **kwargs)
    return source.packed_like(values)
```

`packed_like` requires the packed output shape to remain unchanged. Operations
that retain the ragged lengths but replace or add a static feature tail can use
`packed_with_static_tail`:

```python
atom_values = token_values.index_select(0, packed_atom_to_token)
atoms = atom_mapping.packed_with_static_tail(atom_values)
```

For a canonical reference, the ragged dimensions are a leading logical prefix,
`packed_dim_order` is the identity, and the packed-value tail may have any
rank. The packed leading dimension is unchanged, while
`atom_values.shape[1:]` becomes the new static tail.

An explicit tensor-backed layout with one non-leading logical ragged dimension
may also replace its static dimensions, provided their packed rank does not
change. Tail sizes follow `packed_dim_order` and return to their original
logical positions. For example, sampled single representations remain
sample-major logically while token-major in packed storage:

```python
single = NestedTensor(single_elements, ragged_dims=(1,))  # each (S, N_i, C)
output = single.packed_with_static_tail(output_values)    # (sum N_i, S, C_out)
# each output element is (S, N_i, C_out), with packed_dim_order == (1, 0, 2)
```

Explicit ragged layouts retain tensor-backed row splits whenever
`packed_dim_order` begins with `ragged_dims`. This includes an explicit leading
single-ragged layout such as `ragged_dims=(0,)`; the ragged dimensions also need
not be a leading logical prefix. For example, elements shaped `(1, H, N_i, N_i)`
with `ragged_dims=(2, 3)` pack in `(2, 3, 0, 1)` order and remain tensor-backed.
These row splits are available through
`ragged_level_offsets(level)` and travel with `packed_like`, shape-preserving
static-tail operations, autograd transforms, and serialization. Because
per-sample lengths are tensor inputs rather than Python flatten metadata,
fixed-rank layouts such as `(N_i, N_i, C)` and `(S, N_i, C)` can reuse one
`torch.compile(dynamic=True)` graph across different `N_i`. This does not
expose the private child names or add a general packed constructor. Inferred
list construction without an explicit `ragged_dims` declaration keeps its
existing Python-metadata contract.

When an operator produces a new one-dimensional ragged topology, use a concrete
CPU integer lengths tensor:

```python
token_values = segmented_mean(atom_values, packed_atom_to_token)
tokens = atoms.packed_with_lengths(token_values, token_lengths)
```

`packed_with_lengths` requires one non-negative length per batch element and
`token_lengths.sum() == token_values.shape[0]`. It constructs a canonical
leading ragged dimension and uses the remaining packed-value dimensions as the
static tail.

Square pair operators can rebuild two canonical ragged dimensions from the
same lengths without materializing Python element shapes:

```python
pair = reference.packed_with_square_lengths(pair_values, token_lengths)
# element i has shape (token_lengths[i], token_lengths[i], *pair_values.shape[1:])
```

Here `pair_values.shape[0]` must equal `token_lengths.square().sum()`. The
result persistently carries both CSR row-split levels as tensor metadata, so a
fixed batch size can reuse one dynamic compiled graph across different square
layouts. Rectangular pair operators use two independent length vectors:

```python
distances = reference.packed_with_rectangular_lengths(distance_values, query_lengths, key_lengths)
# element i has shape (query_lengths[i], key_lengths[i], *distance_values.shape[1:])
```

Here the packed leading length is `(query_lengths * key_lengths).sum()` and
both ragged maxima remain tensor-backed graph inputs. All three length-based
reconstruction methods are zero-copy with respect
to their packed values and preserve dtype, device, strides, pinning, subclass,
runtime configuration, and autograd history. Reconstruction stores dynamic
lengths in tensor-backed offsets and shape metadata rather than Python tuples,
so its tracing cost does not grow with metadata rank. The current compiled
contract covers structural index consumers, runtime-validated same-layout
elementwise operations, static-tail broadcasting, and static-tail
normalization. Batch-first single-ragged-axis slices support per-sample bounds and positive
steps; compiling their data-dependent output lengths requires
`torch._dynamo.config.capture_dynamic_output_shape_ops = True`.
Fixed sample indices such as `nt[0]` and `nt[-1]`, and batch-axis `select`
and `unbind`, reconstruct dense views directly from tensor-backed metadata
under compilation. Python iteration and `tuple(nt)` also support batch-first
layouts. On PyTorch 2.13, Dynamo treats symbolic Python indices and iteration
as operations on logical dimension zero; for `batch_first=False`, use the
explicit batch-axis operations `nt.select(1, index)` and `nt.unbind(1)`.
Dynamic reconstruction with explicit `ragged_dims` also supports symbolic
element dimensions in compiled code. The constructor retains tensor-backed
shape tables and row splits, so the rebuilt tensor can cross graph boundaries
without requiring concrete Python element sizes.
Automatic ragged-axis inference also compiles when element sizes come from
dense input shapes. When choosing the ragged axes requires reading runtime
metadata, ordinary compilation places a graph boundary around construction;
use explicit `ragged_dims` for fullgraph compilation in that case.
Other tensor-backed view/index remapping, padding,
`broadcast_tensors`, global-query `einsum`, and ragged-dimension softmax remain
staged; these paths raise an explicit compile error instead of materializing
Python metadata or silently assuming a layout.

For pairwise distances between explicit canonical `(P_i, M)` and `(R_i, M)`
elements, use `left.cdist(right)` in compiled code. A single-sample batch calls
native `cdist` directly; larger compiled batches use a registered segmented
operation that runs native `cdist` independently over the packed samples.
Eager mode issues the same native calls directly to avoid custom-op dispatcher
overhead. The result is
reconstructed as `(P_i, R_i)` through the rectangular metadata above. It does not
materialize padding, a cross-sample matrix, pair index tensors, or
`sum(P_i * R_i) x M` gathered operands. Both `torch.cdist(left, right)` and
`left.cdist(right)` support AOT/Inductor fullgraph compilation for this layout.

For cumulative products along a canonical ragged dimension, both
`torch.cumprod(input, dim)` and `input.cumprod(dim)` support compiled training.
The segmented operator invokes
the current device's native `cumprod` and backward kernel independently for
each packed sample. It therefore preserves native rounding, underflow, zero,
and non-finite behavior without padding or reassociating the product.
The same segmented implementation supports reverse-mode function transforms
and forward-mode tangents, including products containing zeros.

Ragged cumulative sums also use a native scan for each packed sample. This
isolates non-finite values between samples and preserves native within-sample
accumulation behavior. The segmented scans use `O(total_values + batch_size)`
explicit storage and `O(batch_size)` host scheduling/native kernel calls; they
do not allocate a padded envelope. Cumulative products and Euclidean MM distances
retain native higher-order reverse-mode graphs. Their segmented backward operators
also have registered derivatives and support differentiation of independently
compiled VJP graphs. This differs from taking a second backward through an
already AOT-compiled forward, which the installed PyTorch AOT runtime rejects
for ordinary dense tensors as well. Direct-kernel distance derivatives retain
the native kernel's differentiation support.

The result can remain a `NestedTensor` throughout a compiled model or cross a
compiled/eager training boundary as a wrapper-only output. DanLing preserves
the outer wrapper's AOTAutograd edge and projects it back to `result.values()`
without padding or copying, so both wrapper outputs and direct packed outputs
remain differentiable.
They intentionally do not expose the general private packed constructor.

The compiler reads the packed storage and layout directly. Reading this
representation does not create a differentiation operation; the public
`values()` method preserves the wrapper's numerical gradient edge. Use this
explicit operation in compiled code. The legacy `concat` property remains an
eager convenience; Dynamo does not trace computed Tensor properties on
traceable wrappers unless they are representation fields. Native
views retain both their storage aliases and each sample's actual source and
target geometry, including when the ragged topology changes. Leaf and saved
tensor mutation checks follow native PyTorch rules.

Selecting, slicing or narrowing a ragged axis can gather disjoint rows into
new packed storage. These gathered subsets support gradients and reject
in-place writes on the NestedTensor. Use `subset.clone()` for a writable copy.

An in-place view mutation inside an Inductor-compiled call can fail in
PyTorch's tensor-subclass mutation bookkeeping. The same saved-stride error
is reproducible without DanLing using an ordinary traceable wrapper subclass.
AOT eager and mutation after a compiled call are separate execution paths.

`packed_offsets()` returns the boundaries of complete logical batch elements
in the flattened leading dimension of `values()`. It is the public operator
metadata interface for segmented kernels: for `(N_i, N_i, C)` elements it
returns cumulative `N_i * N_i` cell counts, whereas
`ragged_level_offsets(level)` returns row splits within the ragged hierarchy.
The same contract applies to single-ragged and non-leading-ragged layouts.
The canonical CPU integer tensor is returned without a copy; optional `device`
and `dtype` conversions are cached on the `NestedTensor` instance. An explicit
accelerator index is required for device caching; index-less device requests
retain PyTorch's current-device semantics and are converted on every call.

`shape` and `size()` return a standard `torch.Size` of logical padded maxima;
`size(dim)` returns the corresponding integer. Shapes, tuples, lists and single
dimensions can be saved and loaded with ordinary `torch.save` / `torch.load`
without importing DanLing. These values describe padded extents. Use
`element_sizes()` for each sample's extents and `reshape_as(reference)` when
restoring a ragged layout from flattened values.

Native `view(size=...)` and `reshape(shape=...)` signatures support fullgraph
compilation. Dtype reinterpretation preserves native storage aliases in eager
execution. Its compiled path requires equal element sizes and the same
real/complex kind; unsupported conversions raise a compilation error.
PyTorch 2.13 and 2.15 cannot reliably replay element-size-changing output views
of traceable wrappers, although the corresponding dense operations work.
The standalone check below reproduces that limitation without importing DanLing.

<details>
<summary>Standalone PyTorch wrapper reproducer</summary>

```python
import torch
from torch.utils._python_dispatch import return_and_correct_aliasing
from torch.utils._pytree import tree_map_only


class Wrapper(torch.Tensor):
    @staticmethod
    def __new__(cls, values, size=None, stride=None):
        result = torch.Tensor._make_wrapper_subclass(
            cls, values.shape if size is None else size,
            strides=values.stride() if stride is None else stride,
            dtype=values.dtype, device=values.device,
            requires_grad=values.requires_grad,
        )
        result.values = values
        return result

    def __tensor_flatten__(self):
        return ["values"], None

    @staticmethod
    def __tensor_unflatten__(inner, metadata, size, stride):
        return Wrapper(inner["values"], size, stride)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        unwrap = lambda value: value.values
        result = func(
            *tree_map_only(Wrapper, unwrap, args),
            **tree_map_only(Wrapper, unwrap, kwargs),
        )
        result = tree_map_only(torch.Tensor, Wrapper, result)
        return return_and_correct_aliasing(func, args, kwargs, result)


source = Wrapper(torch.ones(2, 4)).requires_grad_().sin()
operation = torch.compile(
    lambda value: value.view(torch.float64), backend="aot_eager", fullgraph=True
)
assert operation(source).shape == (2, 2)  # PyTorch 2.13/2.15 return (2, 1).
```

</details>

`element_sizes()` returns the exact logical shape of every batch element as a
CPU `torch.int64` tensor with shape `(batch_size, element_rank)`. Columns remain
in logical element-dimension order regardless of `batch_first` or
`packed_dim_order`, so zero-volume shapes such as `(0, 3)` and `(0, 7)` remain
distinguishable even when their packed offsets coincide. By default, the method
returns the canonical tensor-backed metadata without a copy. Optional `device`
and `dtype` arguments return converted metadata, cached under the same device
and layout rules as `packed_offsets()`.

`torch.repeat_interleave(input, repeats, dim=batch_dim)` and
`input.repeat_interleave(repeats, dim=batch_dim)` accept a non-negative integer
`repeats` and duplicate complete logical batch elements in their original
order. They repeat packed sample segments and every tensor-backed ragged
row-split level directly, without padding or per-element Python dispatch.
`input.repeat_batch(repeats)` is the equivalent explicit batch operation and
the canonical AOTAutograd-safe entry for compiled model code. Explicit single-
and multi-ragged layouts can reuse one
`torch.compile(fullgraph=True, dynamic=True)` graph across different ragged
lengths, and gradients from repeated samples accumulate into the original
packed values. Tensor-valued batch repeat counts are intentionally unsupported;
non-batch dimensions retain ordinary per-element `torch.repeat_interleave`
semantics.

`packed_dim_order` exposes the read-only mapping from logical element dimensions
to physical packed-storage order when an operator needs to validate its layout.

Critical packed paths can use `nested_execution_guard` from `danling.tensors` in
tests or diagnostics to reject iteration, per-element fallback, padded
materialization, or dense repacking instead of silently accepting a slow path.

### Index and differentiation conventions

Plain Tensor indices passed to `torch.take` address flattened packed values,
without padding or the logical batch axis. A NestedTensor index instead selects
within each corresponding sample. These coordinates generally differ from
flattening the padded `.tensor` view.

`flatten` across the batch axis merges valid entries in logical axis order,
without inserting padding. The result remains a NestedTensor while a ragged
axis remains; otherwise it is a dense tensor of the valid entries. Use
`input.tensor.flatten(...)` to explicitly include padding.

`concatenate()` returns shapes carrying the packed ragged/static axis order so
that `from_concatenated(*value.concatenate())` can preserve noncanonical layouts.
Converting those shapes to an ordinary tuple or list discards the layout metadata
and requests the ordinary canonical reconstruction contract.

Reverse-mode `torch.autograd`, native forward AD, and `torch.func.grad`, `vjp`
and `jvp` work through the packed autograd bridges. `jacrev` with scalar or
one-dimensional dense outputs, static-axis `vmap`, and per-sample mapped reductions preserve the
sample geometry. Transform support still depends on the operators used in the
function. Direct ragged `jacfwd` encounters PyTorch's basis construction, which
assumes that the logical rectangular shape contains exactly `numel()` values.
For forward-mode Jacobians over true ragged values, differentiate the dense packed values
and reconstruct the fixed geometry with `template.packed_like(values)`.
The packed adapter also keeps gradients in true-value coordinates when a native
composite backward would return a dense padded tangent for a direct wrapper input.
Function transforms preserve the packed layout through ragged slicing and selection,
including multiple ragged axes, chained views, and derivatives of packed reconstructions.
Logical batch and static axes retain their existing `vmap` meaning. For NT outputs,
VJP cotangents use the same NestedTensor structure, for example `torch.ones_like(output)`.
Complete Hessian transform compositions are not implemented yet. They expose
additional DanLing layout and vectorized-broadcast gaps, including intermediate
sample axes beyond the currently supported logical positions zero and one.

Packed fullgraph paths also cover diagonal construction/extraction, logical
rolls and rotations, local response normalization, one-hot encoding, Gumbel
softmax, `pdist`, fractional max pooling, and ragged normalization.
Compile support remains operation- and layout-specific. Other spatial operators,
attention configurations, and transform combinations still require individual
implementations and validation.

## Benchmarks

Benchmarked on a single NVIDIA B200 180GB GPU with PyTorch 2.11, bfloat16.

Run with: `python scripts/benchmark_nested_tensor.py`

### IMDB Training

Real workload benchmark from [`examples/tensors/imdb.py`](https://github.com/ZhiyuanChen/DanLing/blob/f67c0f258da2d3ff42c6e850a250c1212f2ea5a9/examples/tensors/imdb.py), using a BERT-large-shaped `torch.nn.TransformerEncoder` on IMDB with long variable-length sequences.

Config: `bert-large-uncased`, 2 epochs, batch size `32`, max length `8192`, `d_model=1024`, `nhead=16`, `num_layers=24`

| Metric                                                 | NestedTensor  | Padded        | Result         |
| :----------------------------------------------------- | :------------ | :------------ | :------------- |
| Training step compute (forward + backward, all epochs) | `154819.4 ms` | `306926.7 ms` | `1.98x faster` |
| Peak extra CUDA memory per training step               | `12.68 GiB`   | `74.67 GiB`   | `83% lower`    |

This run measured nearly 2x faster model compute and an 83% reduction in peak extra CUDA memory for the NestedTensor path.

> **Note:** This benchmark compares native PyTorch `nn.TransformerEncoder` execution on NestedTensor vs padded input. The timing is model forward+backward compute, not full end-to-end wall clock including tokenization, data loading, or validation.

### Models

Synthetic model benchmarks covering `TransformerEncoder`, `TransformerDecoder`, `Transformer`, and `ResNet-50` across varying occupancy levels on a single NVIDIA B200 180GB GPU.

| Model              | Mode  | Occ. | Padded (eager) | Padded (compiled) | DanLing (eager) | DanLing (compiled) | DL vs Padded | DL vs Compiled |
| :----------------- | :---- | :--- | :------------- | :---------------- | :-------------- | :----------------- | :----------- | :------------- |
| TransformerEncoder | Infer | 20%  | 2.70 ms        | 39.98 ms          | 5.00 ms         | 1.10 ms            | 0.54x        | 7.99x          |
| TransformerEncoder | Train | 20%  | 26.95 ms       | 19.39 ms          | 8.60 ms         | ERR ms             | 3.13x        | 2.25x          |
| TransformerEncoder | Infer | 35%  | 3.68 ms        | 38.93 ms          | 5.20 ms         | 1.79 ms            | 0.71x        | 7.48x          |
| TransformerEncoder | Train | 35%  | 27.05 ms       | 19.46 ms          | 11.55 ms        | ERR ms             | 2.34x        | 1.68x          |
| TransformerEncoder | Infer | 77%  | 6.95 ms        | 36.39 ms          | 5.52 ms         | 4.45 ms            | 1.26x        | 6.59x          |
| TransformerEncoder | Train | 77%  | 27.15 ms       | 19.71 ms          | 21.37 ms        | ERR ms             | 1.27x        | 0.92x          |
| TransformerDecoder | Infer | 20%  | 47.38 ms       | 10.86 ms          | 9.27 ms         | 1.79 ms            | 5.11x        | 1.17x          |
| TransformerDecoder | Train | 20%  | 45.86 ms       | 33.16 ms          | 15.00 ms        | ERR ms             | 3.06x        | 2.21x          |
| TransformerDecoder | Infer | 35%  | 46.33 ms       | 10.91 ms          | 9.19 ms         | 2.91 ms            | 5.04x        | 1.19x          |
| TransformerDecoder | Train | 35%  | 45.98 ms       | 33.30 ms          | 19.67 ms        | ERR ms             | 2.34x        | 1.69x          |
| TransformerDecoder | Infer | 77%  | 43.79 ms       | 11.02 ms          | 9.41 ms         | 7.47 ms            | 4.65x        | 1.17x          |
| TransformerDecoder | Train | 77%  | 46.18 ms       | 33.50 ms          | 36.00 ms        | ERR ms             | 1.28x        | 0.93x          |
| Transformer        | Infer | 21%  | 47.99 ms       | 48.51 ms          | 14.81 ms        | 2.93 ms            | 3.24x        | 3.27x          |
| Transformer        | Train | 21%  | 68.79 ms       | 47.25 ms          | 24.53 ms        | ERR ms             | 2.80x        | 1.93x          |
| Transformer        | Infer | 40%  | 47.54 ms       | 47.52 ms          | 14.26 ms        | 5.39 ms            | 3.34x        | 3.33x          |
| Transformer        | Train | 40%  | 69.03 ms       | 47.49 ms          | 32.72 ms        | ERR ms             | 2.11x        | 1.45x          |
| Transformer        | Infer | 84%  | 48.37 ms       | 45.12 ms          | 15.76 ms        | 12.51 ms           | 3.07x        | 2.86x          |
| Transformer        | Train | 84%  | 69.52 ms       | 48.81 ms          | 59.88 ms        | ERR ms             | 1.16x        | 0.82x          |
| ResNet-50          | Infer | 41%  | 42.42 ms       | ERR ms            | 219.49 ms       | ERR ms             | 0.19x        | N/A            |
| ResNet-50          | Train | 41%  | 221.80 ms      | ERR ms            | 513.08 ms       | ERR ms             | 0.43x        | N/A            |
| ResNet-50          | Infer | 52%  | 42.56 ms       | ERR ms            | 246.27 ms       | ERR ms             | 0.17x        | N/A            |
| ResNet-50          | Train | 52%  | 221.37 ms      | ERR ms            | 551.29 ms       | ERR ms             | 0.40x        | N/A            |
| ResNet-50          | Infer | 81%  | 42.60 ms       | ERR ms            | 318.03 ms       | ERR ms             | 0.13x        | N/A            |
| ResNet-50          | Train | 81%  | 229.88 ms      | ERR ms            | 709.83 ms       | ERR ms             | 0.32x        | N/A            |

> **Note:** ResNet-50 uses per-element dispatch (each image processed individually through conv/pool/BN layers). Inference is slower than padded due to per-element repacking overhead. BatchNorm statistics are computed correctly across all elements via concatenated storage.

### Operators

Synthetic operator benchmarks covering common transformer-hot ops and tensor primitives across padded tensors, DanLing `NestedTensor`, and `torch.nested`.

| Operator     | Occ. | Padded (eager) | Padded (compiled) | DanLing (eager) | DanLing (compiled) | torch.nested (eager) | torch.nested (compiled) | DL vs Padded | DL vs torch.nested |
| :----------- | :--- | :------------- | :---------------- | :-------------- | :----------------- | :------------------- | :---------------------- | :----------- | :----------------- |
| F.linear     | 35%  | 0.05 ms        | 0.05 ms           | 0.13 ms         | 0.17 ms            | 0.13 ms              | 0.39 ms                 | 0.27x        | 2.29x              |
| F.layer_norm | 35%  | 0.17 ms        | 0.05 ms           | 0.10 ms         | 0.16 ms            | 0.20 ms              | 0.38 ms                 | 0.28x        | 2.36x              |
| F.relu       | 35%  | 0.05 ms        | 0.05 ms           | 0.09 ms         | 0.16 ms            | 0.10 ms              | 0.37 ms                 | 0.29x        | 2.38x              |
| F.gelu       | 35%  | 0.08 ms        | 0.08 ms           | 0.08 ms         | 0.16 ms            | 0.10 ms              | 0.36 ms                 | 0.51x        | 2.33x              |
| F.softmax    | 35%  | 0.12 ms        | 0.06 ms           | 0.11 ms         | 0.16 ms            | 0.15 ms              | 0.37 ms                 | 0.36x        | 2.31x              |
| F.embedding  | 35%  | 0.04 ms        | 0.04 ms           | 0.15 ms         | 0.16 ms            | 0.14 ms              | 0.36 ms                 | 0.25x        | 2.27x              |
| torch.matmul | 35%  | 0.04 ms        | 0.05 ms           | 0.17 ms         | 0.17 ms            | 0.15 ms              | 0.39 ms                 | 0.28x        | 2.31x              |
| torch.add    | 35%  | 0.05 ms        | 0.05 ms           | 0.12 ms         | 0.15 ms            | 0.11 ms              | 0.36 ms                 | 0.29x        | 2.36x              |
