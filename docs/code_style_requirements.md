# Code style requirements

Apply these rules to project-owned Python code, including tests, fixtures, and scripts. Keep changes scoped to the task; do not restyle unrelated code or upstream submodules.

## Code readability

- Prefer readable, explicit code over clever abstractions. Keep the main algorithm easy to follow from top to bottom. Do not sacrifice clarity for brevity.
- Separate logical stages with one blank line: input validation, preparation, computation, side effects, and result construction. Use only the stages the operation needs.
- Keep closely related statements together. Do not put a blank line after every statement or add numbered comments to label obvious stages.
- Add concise Russian docstrings to modules, classes, functions, and methods, including fixtures and tests. Leave one blank line after a docstring before following code.
- Use names that explain the value's role. Prefer a named intermediate result when it makes a long condition, nested expression, or conversion easier to follow; avoid aliases that merely rename an obvious expression.
- Prefer explicit loops over comprehensions when there are multiple decisions, side effects, or error handling. Simple comprehensions are fine.
- Extract helper functions when they reduce meaningful duplication or isolate substantial independent logic. Avoid trivial helpers that only add indirection; use a blank line to separate stages that still belong in one function.
- Keep result constructors focused on assembling prepared values. Resolve nested conditional logic before building a result or metadata dictionary.
- Use keyword arguments for project data objects when several positional arguments hide field meanings. Follow the called API for positional-only parameters and conventional short calls.
- Comments explain constraints or non-obvious decisions. Do not narrate the code. Explain temporary limitations using `shortcut: <limit>, <when to upgrade>`.

## Code design principles

Follow KISS (Keep It Simple) and YAGNI (You Aren't Gonna Need It). Prefer the simplest correct implementation that satisfies the current requirements and project contracts.

- Do not design for hypothetical future use cases. Avoid unnecessary abstractions, classes, wrappers, factories, and configuration layers.
- Prefer plain functions and straightforward control flow when they are sufficient. Keep the required agent interface.
- Reuse existing project conventions and utilities. Add dependencies only when they provide clear value for the current task.
- Prefer pandas for reading and writing CSV tables. When pandas is already used in a module, use `pd.read_csv()` and `DataFrame.to_csv()` instead of introducing the standard-library `csv` module.
- Do not introduce fallback mechanisms, compatibility layers, or defensive checks without a concrete requirement or demonstrated failure mode.
- Preserve required validation, forecast isolation, copying, error handling, and session cleanup. Simplification must preserve evaluation semantics and the project contracts.

## Error handling and validation

- Trust documented contracts of libraries and internal functions, including guarantees established by the producing component. Inspect the relevant contract before adding a check.
- Do not duplicate validation already performed by a dependency, constructor, or earlier stage. Do not add defensive checks for states that are impossible under established contracts.
- Add explicit validation only to enforce a domain-specific invariant not already guaranteed, or to provide materially better diagnostics at an input or conversion boundary. A different error message alone is not sufficient justification.
- Prefer propagating existing exceptions. Do not wrap library calls just to replace their exception type or message; preserve their documented failure behavior and diagnostic context.
- Avoid speculative error handling and unnecessary `try`/`except` blocks. Catch exceptions only for a concrete requirement, such as cleanup or failure logging; do not hide programming errors or silently continue after failure.
- Before adding a `raise`, identify the invariant it protects and verify that it is not already enforced elsewhere. If no uncovered invariant or material diagnostic benefit exists, omit the check and let the called operation fail naturally.
- Keep necessary validation at trust boundaries, including agent-output contracts, and preserve required failure propagation and cleanup.

## Examples

### Let libraries enforce their contracts

When `values` is a one-dimensional NumPy array, pandas already validates its length against the index. Avoid duplicating that check:

```python
if len(values) != len(forecast_index):
    raise ValueError("Forecast length must match the index")

forecast = pd.Series(values, index=forecast_index)
```

Let the constructor report mismatched lengths. Validate only the domain requirement that pandas does not enforce, such as finite numerical forecast values at the agent-output boundary:

```python
forecast = pd.Series(values, index=forecast_index)

if not np.isfinite(forecast.to_numpy()).all():
    raise ValueError("Forecast values must be finite")
```

If the shared forecast converter already enforces finiteness, do not repeat that check in the agent or runner.

### Make data fields visible at the call site

Avoid making readers look up the order of several fields:

```python
context = SeriesTrainingContext(
    item_id, dataset_id, prediction_length, history.index.freqstr, history, metadata
)
```

Prefer explicit field names:

```python
context = SeriesTrainingContext(
    item_id=item_id,
    dataset_id=dataset_id,
    prediction_length=prediction_length,
    frequency=history.index.freqstr,
    history=history,
    metadata=metadata,
)
```

### Avoid repeating library argument checks

Do not add stricter argument rules without a concrete project requirement. For example, this repeats `islice` bound validation and adds an unnecessary rejection of Python booleans:

```python
if (
    isinstance(log_first_n_series, bool)
    or not isinstance(log_first_n_series, int)
    or log_first_n_series < 0
):
    raise ValueError("log_first_n_series must be a non-negative integer")

selected_entries = islice(entries, log_first_n_series)
```

When native iterator semantics satisfy the task, use them directly:

```python
selected_entries = islice(entries, log_first_n_series)
```

### Use the library context manager for its resource lifecycle

Do not manually reproduce W&B finalization and introduce an exception group just to replace ordinary exception chaining:

```python
try:
    results = runner.run(datasets, agent_config)
except BaseException as error:
    logger.exception("Run failed; later series will not be started")

    try:
        wandb_run.finish(exit_code=1)
    except BaseException as finish_error:
        logger.exception("W&B finalization failed")
        raise BaseExceptionGroup(
            "Execution and W&B finalization both failed", [error, finish_error]
        ) from None
    raise
else:
    wandb_run.finish(exit_code=0)
```

Let the SDK report the exception and finalize its own run:

```python
with wandb.init(**wandb_kwargs) as wandb_run:
    runner = ExperimentRunner(agent_factory, wandb_run)
    results = runner.run(datasets, agent_config)
```

This does not replace required agent-session cleanup in `finally` or the preservation of simultaneous execution and cleanup failures. Add custom lifecycle handling only when a concrete requirement is not covered by the native context manager.

### Record configuration once at initialization

When `resolved_config` already contains the selected datasets and agent settings, do not repeat the same writes from the runner:

```python
with wandb.init(config=resolved_config) as wandb_run:
    wandb_run.config.update({"datasets": datasets, "agent": agent_config})
```

The code creating the run owns its configuration. Pass it to `wandb.init(config=...)` once; the runner should only record evaluation results.

## Before finishing

Review every code change against all requirements in this document, including missing logical boundaries, unnecessary layers, repeated decisions, and expressions that need rereading. For each added validation, `raise`, or `try`/`except`, verify its necessity against existing contracts and remove duplication. Preserve behavior when making style-only changes.

Use the checks documented in [README.md](../README.md#development-setup-and-checks). Ruff owns mechanical formatting; passing automated checks does not replace reviewing the code against these requirements. Report which checks actually ran and any remaining limitations.
