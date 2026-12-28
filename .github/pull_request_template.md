## Summary

- Type and outcome
- Scope, exclusions and preserved behavior
- Roadmap update or reason for no change

## Validation

- Scenarios, commands, results and gaps
- Simplification pass and safeguards retained

<!-- For significant changes, link the reviewed brief and compare estimates with actual costs.
See docs/codex-playbook.md#developer-implementation-contract. For routine work, omit Measurements, Architecture and Tests. Keep Validation and Independent reviews. -->

## Measurements

<!-- If production assumptions matter, summarize sanitized Operator evidence or gaps.
Include version, period, workload and effect on the decision. -->
- Method and offline fixtures for the reviewed commits
- Production and test changes separately, control flow, dependencies and timings
- Database complexity, including schema changes and query or write costs for the same workload. State if unaffected.

## Architecture

- Benefit, responsibilities reused or removed, simpler alternatives and deviations
- Coupled changes, authoritative records, writers, recovery and compatibility removal conditions

## Tests

- Risks covered, fixture complexity, implementation dependencies and remaining gaps

## Independent reviews

- Proposal if applicable, including both verdicts
- Reviewed base and head
- Architect verdict and correctness findings
- Enterprise Architect verdict and complexity findings
- Blockers, fixes, verification and follow-ups
