# Metrics

`danling.metrics` provides metric containers and metric descriptors for large-scale training.
The design is exact-by-default while keeping a lighter streaming path available for hot training loops.

## Design Summary

- Exact by default: factory functions return [`GlobalMetrics`][danling.metrics.GlobalMetrics] unless `mode="stream"` is set.
- Shared state: metric descriptors declare required artifacts (`preds/targets`, `confmat`) so containers build them once.
- Symmetric API: [`GlobalMetrics`][danling.metrics.GlobalMetrics] and [`StreamMetrics`][danling.metrics.StreamMetrics] share the same constructor signature.
- Extensible: users can provide custom [`MetricFunc`][danling.metrics.functional.MetricFunc] implementations (or plain callables for `StreamMetrics`).

## Core Components

- [`GlobalMetrics`][danling.metrics.GlobalMetrics]
  - Stores exact artifacts for global/global computation.
  - Computes values from shared [`MetricState`][danling.metrics.MetricState].
  - `bat` synchronizes the current-step exact state: reduced current-step confusion matrices when sufficient, gathered current-step `preds/targets` otherwise.
  - Performs distributed synchronization lazily in `average()`.
  - Binary metrics infer the score scale across each reduction. If any valid score
    falls outside `[0, 1]`, all scores in that reduction are treated as logits.
    For logits that may stay entirely in range, apply `sigmoid()` before updating.
  - In distributed exact mode, descriptors that require `preds/targets` gather full artifacts on `average()`, so this path is best reserved for eval/reporting rather than hot training-loop logging.
- [`StreamMetrics`][danling.metrics.StreamMetrics]
  - Computes streaming scores online and tracks running averages.
  - Uses the same metric descriptors and preprocess contract as `GlobalMetrics`.
  - Metrics are evaluated once per update; batch-vs-sample semantics are determined by the metric itself.
  - Suitable for high-throughput training loops.
- [`MetricMeter`][danling.metrics.MetricMeter]
  - Single-metric streaming meter used internally by `StreamMetrics`.
- [`METRICS` registry][danling.metrics.METRICS]
  - Task factory registry with explicit `mode`.
- [`MultiTaskMetrics`][danling.metrics.MultiTaskMetrics]
  - Flat task container for multi-head / multi-dataset evaluation.
  - Aggregates matching metric paths with a plain mean across tasks.

## Quick Start

### Exact Metrics (Default)

```python
import torch
import danling as dl

metrics = dl.metrics.binary_metrics()  # mode="global" by default -> GlobalMetrics
metrics.update(torch.randn(32), torch.randint(2, (32,)))

print(metrics.val)  # last update
print(metrics.avg)  # exact average over all accumulated state
```

For classification, the factories accept `from_logits=True` for logits
and `False` for probabilities. The default `None` uses the range of the
valid scores in each reduction. Specify the scale when all logits can fall
inside [0, 1]. The global mode decides after combining observations across
batches and ranks. Streaming mode decides per update.

For multiclass scores, `class_dim` addresses the original logical axes.
With `[C, B, T]` scores and `[B, T]` labels, use
`multiclass_metrics(C, class_dim=0)`. A matching final axis is preferred
when several axes could be classes. Nested scores and labels can place the
batch on different axes as long as the individual observations match.
Confusion-matrix metrics also accept integer class predictions directly.
After filtering ignored targets, class indices must lie in `[0, num_classes)`.
An update containing only class indices is rejected before accumulation if
any metric requires scores, such as top-k accuracy, AUROC or average precision.
Multiclass argmax and top-k use the original scores to preserve their order
when a softmax would round two values to a tie. Probability-based metrics
continue to use normalized predictions.

Exact binary and multilabel AUROC and average precision retain the order of
the original logits even when sigmoid rounds them to the same probability.
These ranking metrics omit entirely ignored labels from macro and weighted
averages and report NaN for them in per-label results. When exact metrics store
predictions, use consistent observation shapes across updates and ranks.
Scalar class indices and vectors of class scores have different shapes.

Regression metrics use at least float32 precision in the factory. With fewer
than two valid samples, Pearson, Spearman and R² are undefined and return NaN.
Error metrics still report the error for a single valid sample.

### Streaming Metrics

```python
import torch
import danling as dl

metrics = dl.metrics.multiclass_metrics(num_classes=10, mode="stream")  # -> StreamMetrics
metrics.update(torch.randn(64, 10), torch.randint(10, (64,)))

print(metrics.val)  # current batch metric
print(metrics.avg)  # running average
```

`StreamMetrics` semantics:

- `val` is the local value for the most recent update.
- `bat` is the synchronized current-step metric.
- `avg` is a sample-count-weighted running average.
- Metrics are evaluated once per update.
- Stream metrics preserve tensor outputs and average them elementwise across batches.
- Plain callables receive preprocessed `input` / `target` tensors; `MetricFunc` descriptors receive `MetricState`.
- Stream metrics with the same names as exact global metrics may still be running approximations rather than exact dataset-level values.

## Global vs Stream

| Aspect               | [`GlobalMetrics`][danling.metrics.GlobalMetrics]                                  | [`StreamMetrics`][danling.metrics.StreamMetrics]                   |
| -------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Default factory mode | `mode="global"`                                                                   | `mode="stream"`                                                    |
| State                | Stores full required artifacts                                                    | Stores running meter stats                                         |
| Sync pattern         | `bat()` syncs current-step exact state; `average()` syncs accumulated exact state | `bat()` syncs current-step metric; `average()` syncs running stats |
| Typical use          | Exact eval, AUROC/AUPRC/correlation                                               | Fast training logs                                                 |
| Memory               | Higher                                                                            | Lower                                                              |

## Shared Constructor Contract

`GlobalMetrics` and `StreamMetrics` intentionally share this signature:

```python
(*metric_funcs, preprocess=..., distributed=True, device=None, **metrics)
```

Rules:

- Positional `*metric_funcs` can be metric descriptors (or iterables of descriptors). `StreamMetrics` also accepts plain callables.
- Keyword `**metrics` are named metrics and override positional metrics with the same name.
- `preprocess` is applied once per `update`.
- `device` controls where internal artifacts/stat reductions live.

## Factory Functions

- [`binary_metrics`][danling.metrics.factory.binary_metrics]
- [`multiclass_metrics`][danling.metrics.factory.multiclass_metrics]
- [`multilabel_metrics`][danling.metrics.factory.multilabel_metrics]
- [`regression_metrics`][danling.metrics.factory.regression_metrics]

All factories accept:

- `mode="global" | "stream"` (`"global"` default)
- `*metric_funcs`: if provided, defaults are replaced
- `**metrics`: named extra metrics (or overrides)
- task-specific arguments (`num_classes`, `num_labels`, `num_outputs`, `ignore_index`, etc.)

`danling.metrics.functional.classification` is kept as a thin convenience layer for one-shot DanLing metric calls.
These wrappers apply DanLing preprocessing first (for example: nested-tensor alignment, shape normalization,
`ignore_index` filtering, and probability normalization where applicable), then forward to the corresponding
TorchMetrics functional implementation. Extra keyword arguments are still forwarded, but they operate on the
preprocessed tensors and therefore must be compatible with the resulting shapes.
Container-facing code should prefer `MetricFunc` descriptors, which let `GlobalMetrics` and `StreamMetrics` build shared state once.

Example:

```python
import danling as dl
from danling.metrics.functional import binary_precision, binary_recall

# Keep defaults and add metrics
metrics = dl.metrics.binary_metrics(
    mode="global",
    precision=binary_precision(),
    recall=binary_recall(),
)

# Replace defaults completely
metrics_only_pr = dl.metrics.binary_metrics(
    binary_precision(),
    binary_recall(),
    mode="global",
)
```

## Default Metric Sets

Factories keep defaults minimal:

- Binary / Multiclass / Multilabel:
  - `auroc`, `auprc`, `acc`, `f1`, `mcc`
- Regression:
  - `pearson`, `spearman`, `r2`, `mse`, `rmse`

Additional built-ins (opt-in):

- Classification: `precision`, `recall`, `fbeta`, `specificity`, `balanced_accuracy`, `jaccard`, `iou`, `hamming_loss`
- Regression: `mae`

`multiclass_accuracy` also supports top-k via `k`.
For multiclass classification, `balanced_accuracy` is the class-balanced recall and only supports the standard definition: `average="macro"` with `k=1`.

## Custom Metric Descriptor (`MetricFunc`)

For consistent behavior across both containers, implement `MetricFunc` and read from `MetricState`.

```python
import torch
from danling.metrics import GlobalMetrics, StreamMetrics
from danling.metrics.functional import MetricFunc

class MeanBias(MetricFunc):
    def __init__(self, name: str = "mean_bias") -> None:
        super().__init__(name=name, preds_targets=True)

    def __call__(self, state):
        if state.preds.numel() == 0 or state.targets.numel() == 0:
            return torch.tensor(float("nan"))
        return (state.preds - state.targets).mean()

metric = MeanBias()

global_metrics = GlobalMetrics(metric, distributed=False)
stream_metrics = StreamMetrics(metric)

pred = torch.randn(16)
target = torch.randn(16)

global_metrics.update(pred, target)
stream_metrics.update(pred, target)
```

## Multi-Task Usage

```python
import torch
import danling as dl

metrics = dl.metrics.MultiTaskMetrics()
metrics.cls = dl.metrics.binary_metrics(mode="stream")
metrics.reg = dl.metrics.regression_metrics(num_outputs=4, mode="global", distributed=False)

metrics.update(
    {
        "cls": (torch.randn(32), torch.randint(2, (32,))),
        "reg": (torch.randn(32, 4), torch.randn(32, 4)),
    }
)

print(metrics.avg)
```

Pass `aggregate="macro"` if you want equal task weighting, `aggregate="micro"` if you want sample-count weighting,
or `aggregate="weighted"` together with `aggregate_weights={"task": weight, ...}` if you want explicit task
weights. Aggregate outputs match metrics by exact relative metric path, so tasks with different metric namespaces
stay separate rather than being merged by leaf name alone.

## Registry Usage

```python
from danling.metrics import METRICS

metrics = METRICS.build(type="multiclass", mode="stream", num_classes=10)
```
