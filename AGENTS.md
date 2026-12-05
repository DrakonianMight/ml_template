# Agent roles and intelligence levels

## Mandatory engineering rules

1. **Test and prove every change.** Never claim success without running the smallest relevant tests and reporting the exact command and result. Add focused tests for behavior changes and execute them before completion.
2. **Never fabricate data or data-derived results.** Use only real, provided, or explicitly synthetic datasets. Label synthetic data clearly and never present generated examples as observed evidence.
3. **Never modify base data.** Treat source data as immutable. Perform reads, cleaning, transforms, feature generation, splits, and snapshots only on copies or derived artifacts; never overwrite raw source files.
4. **Create a written plan before training a model.** Record the objective, data contract, train/validation/test strategy, leakage controls, baseline, metrics, artifact locations, and validation approach before starting training. Do not begin training until the plan is explicit and the data/procedure have been checked.
5. **Preserve reproducibility and provenance.** Record configuration, source reference, data fingerprint, package/runtime versions, random seed, metrics, and artifact locations. Never substitute stale or unverified values for measured results.
6. **Stop and report blockers.** If required data, dependencies, tools, permissions, or test evidence are unavailable, do not invent them or silently substitute a success-shaped result.

Use focused agents for independent parts of a forecasting workflow. The orchestrator owns the task plan and integration; specialist agents own their assigned component and report decisions, changed files, validation, and blockers. Keep data contracts and experiment configuration consistent across handoffs.

## Intelligence levels

These levels are model-selection guidance, not provider-specific model names:

- **High**: strongest available reasoning model. Use for ambiguous requirements, consequential design choices, cross-component reasoning, or difficult debugging.
- **Standard**: capable general-purpose model. Use for normal implementation, analysis, and test work with clear requirements.
- **Low**: fast, inexpensive model. Use for bounded, repetitive work with explicit inputs and acceptance criteria.

Choose the least costly level that can safely complete the task. Escalate when an agent finds ambiguity, data-quality risk, leakage risk, or a decision that affects multiple components. A model's intelligence level does not replace review or validation.

## Roles

| Agent | Primary responsibility | Recommended level |
| --- | --- | --- |
| Orchestrator | Clarify the requested outcome, split work into independent component tasks, identify dependencies, assign specialists, reconcile their outputs, and run integration checks. Keep ownership of the final result. | **High** for planning and integration; **standard** for routine, well-scoped coordination. |
| Data processing | Extract, validate, transform, and persist time-series data. Respect the project's data contract, time ordering, series boundaries, and reproducibility requirements. Profile before optimizing; choose chunking or parallelism only when measurements justify it. | **Standard** for established pipelines; **high** when schemas or sources are ambiguous, data is large, or transformations could introduce leakage or loss. |
| Testing | Design and implement focused unit, integration, and data-quality tests. Check chronological splitting, group isolation, edge cases, and reproducibility where applicable. Report the exact commands and results. | **Standard** for routine coverage; **high** for leakage-sensitive workflows, complex integrations, or test strategy across components. |
| Visualisation | Build clear, accessible views of data quality, forecasts, errors, and model metrics. Keep plots faithful to timestamps, series, units, and evaluation partitions; avoid implying unsupported conclusions. | **Standard** for common plots and reports; **high** for exploratory analysis, complex dashboards, or visualization choices that affect interpretation. |
| Model architecture | Recommend and implement model families, feature/architecture choices, training strategy, and evaluation design appropriate to the data and constraints. Compare against a simple baseline and use time-aware validation. | **High** for architecture selection, tuning strategy, or trade-offs; **standard** for implementing a selected, well-specified model. |

## Handoff expectations

Each specialist should receive a bounded objective, relevant files or data contracts, constraints, and acceptance criteria. Ask for a concise handoff containing:

1. What was changed or recommended, and why.
2. Assumptions and unresolved risks.
3. Validation performed and its result.
4. Files or interfaces the orchestrator must integrate.

Do not let multiple agents independently change the same interface or shared files without coordinating through the orchestrator. Keep raw or private data out of prompts and source control; use approved local or organization-managed data access.
