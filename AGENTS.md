# AGENTS.md

## Purpose

This repository contains scientific research code intended to be read and maintained by human researchers.

Prioritize mathematical correctness, conceptual simplicity, readability and reproducibility.

The goal is not to demonstrate software engineering sophistication. The goal is to communicate and implement the scientific method clearly.

## Minimality

* Implement only functionality that is actually required.
* Do not preserve unused experimental variants in the primary implementation. Preserve them in Git history.
* Do not introduce abstractions for hypothetical future requirements.
* Prefer direct implementation over factories, registries, adapters, wrappers and abstract base classes.
* Avoid functions that merely forward arguments to another function.
* Avoid classes that provide no meaningful state or behavior.
* Reuse existing implementations instead of duplicating them.
* Do not introduce configuration flags for quantities that are fixed by the method.
* Do not unnecessarily generalize an algorithm beyond its actual requirements.

## Human readability

* Prefer ordinary, recognizable scientific Python and PyTorch.
* Write coherent algorithms together rather than splitting them into numerous tiny functions.
* Minimize the number of files and functions a reader must navigate to understand an algorithm.
* Use meaningful, concise variable and function names.
* Use mathematical notation from the paper where it improves clarity.
* Avoid excessively dense one-liners and clever implementations that obscure the mathematics.
* Do not optimize line count at the expense of readability.
* Use type annotations where they clarify an interface, not as mandatory decoration.

## Function interfaces

* A function should return what its name suggests it computes.
* A loss function should normally return a scalar loss.
* Return additional quantities only when a real caller needs them.
* Prefer a simple tuple for a small number of naturally related outputs.
* Avoid large dictionaries containing intermediate tensors, debugging information, redundant quantities and unused statistics.
* Do not create result classes merely to conceal oversized return dictionaries.
* Use a small structured result when it represents a meaningful scientific object.
* Derive inexpensive quantities from existing values rather than storing redundant representations.
* Keep diagnostic outputs separate from ordinary model inference.

## Defensive programming

* Internal functions may assume their documented contracts are satisfied.
* Do not repeatedly validate tensor types, dimensions, devices or shapes when these are guaranteed by the calling code.
* Do not add checks for hypothetical programming mistakes throughout the implementation.
* Do not use broad exception handling to conceal errors.
* Do not silently substitute defaults for required inputs.
* Do not silently fall back to a different experimental configuration.
* If the intended computation cannot be performed, fail visibly.

Retain validation at genuine external input boundaries and retain handling of scientifically meaningful edge cases.

These include missing annotations, empty target sequences, unreachable dynamic-programming states, contradictory external labels and numerical instability.

Do not confuse unnecessary defensive programming with mathematically necessary numerical safeguards.

## Mathematics

* Implement equations as directly as possible.
* Keep objective functions recognizable from their mathematical definitions.
* Consolidate duplicated mathematical computations.
* Make normalization, weighting and reduction conventions explicit.
* Do not silently change numerical precision, gradient flow, masking, normalization, tie-breaking or reduction order.
* Preserve the distinction between missing supervision and negative supervision.
* Do not replace exact computations with approximations without explicit authorization.

## Data flow

* Convert devices and dtypes at appropriate boundaries rather than repeatedly inside functions.
* Avoid unnecessary tensor copies, cloning and CPU/GPU transfers.
* Do not pass large collections of unrelated values between functions.
* Avoid hidden mutable state and implicit dependencies.
* Prefer explicit arguments over nested configuration dictionaries.
* Keep experimental logging separate from model mathematics.

## Comments and documentation

* Explain why a computation is performed, not merely what the code visibly does.
* Do not narrate individual Python statements.
* Document scientific assumptions and non-obvious algorithmic choices.
* Remove obsolete TODOs, historical experiment commentary and misleading docstrings.
* Keep checkpoint provenance and experimental history in documentation rather than scattering them throughout the implementation.
* Reference paper equations when useful.

## Experiments and reproducibility

* Keep the primary implementation separate from exploratory experiments.
* Do not import abandoned experimental approaches into production research code.
* Do not remove a component required to reproduce the selected model.
* Preserve data selection, sampling, supervision policies, objective functions, initialization, optimization and evaluation protocols.
* Retain meaningful regression tests.
* Verify numerical equivalence when refactoring mathematical code.
* Report discrepancies instead of adjusting experimental settings to conceal them.

## Agent behavior

Before making a change, understand the existing implementation and its actual callers.

Do not write additional code when existing code can be simplified.

Do not solve an unnecessary abstraction by introducing another abstraction.

Do not invent new requirements.

Do not undertake unrelated refactoring.

When uncertain whether a component is scientifically necessary, inspect its provenance and usage before removing it.

The final implementation should be understandable without requiring an LLM to explain it.
