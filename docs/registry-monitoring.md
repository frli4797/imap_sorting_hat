# Monitor registry services

Use this guide for the registry indexer, automatic sorter and training poller. Verify collection from the pinned release image before cutover. The monitoring checks do not authorize mailbox changes, provider requests or a release.

## Enable restricted metrics

Set `ISH_REGISTRY_METRICS_PORT` on each long-running `ish index poll` and `ish automatic` process you want to scrape. Use a distinct port for each process on the same host. The address defaults to `127.0.0.1`.

Set `ISH_REGISTRY_METRICS_ADDR` only if a scraper needs a specific private interface. The exporter rejects wildcard and public addresses. Use a firewall or an isolated monitoring network. The endpoint has no authentication. In Docker, a loopback listener is local to the container.

The registry exporter serves only its own metrics at `/metrics`. An unset port disables it. The standalone sorter keeps its separate settings and metrics. Training and one-shot commands have no registry exporter.

| Signal | Use |
| --- | --- |
| `ish_registry_passes_total` and `ish_registry_pass_duration_seconds` | Compare complete, partial, blocked and unknown passes by service and mode. |
| `ish_registry_loop_timestamp_seconds` and `ish_registry_last_result_timestamp_seconds` | Check parent activity and received results separately. An idle scheduler can remain active without a recent pass. |
| `ish_registry_last_success_timestamp_seconds` | Check the last clean pass across modes. Use pass counters to distinguish dry runs and live work. |
| `ish_registry_index_progress` | Check known pending, discovery completion and both gap counts. A zero pending count can precede complete discovery. |
| `ish_registry_observed_total` | Check decision reasons, response batches, local provider deferrals, generated and reused inputs, and actual MOVE outcomes. |
| `ish_registry_snapshot_available` | A zero indicates an unavailable read. Treat omitted current gauges as unknown. |
| `ish_registry_provider_claims` and `ish_registry_move_items` | Check outstanding provider inputs, pending or in-flight moves, expired leases, uncertain outcomes and unverified flags. |
| `ish_registry_model_accounts` and `ish_registry_oldest_publication_timestamp_seconds` | Check model compatibility from publication metadata and the oldest compatible publication in scope. |

The scoped index exporter owns all durable gauges for its authorized account.
The automatic exporter reports pass and loop evidence. It does not duplicate registry scrapes.
Current MOVE counts include manual approvals. Outstanding claims include earlier bindings and profiles under the account.
Scrape one index target for each account you want to monitor.

A scrape uses one read-only registry snapshot. It never advances an expired lease. Expired sending items are uncertain until the operator inspects their receipts. An unavailable or interrupted read omits the current model and claim gauges. Index progress is the last observed pass, with `NaN` after a lost report. Use `ish_registry_last_result_timestamp_seconds` to detect stale pass evidence.

## Keep restricted evidence out of central logs

Send only allowlisted stdout events tagged `"event":"ish_registry_v1"` from the registry parents to VictoriaLogs. Use a collector that can separate stdout from stderr before forwarding. Parse JSON and retain only the fields below with the expected types. Discard unknown fields and reject other event sources. Use the fixed values in [the producer](../src/ish/registry_monitoring.py) to validate enums and nested keys.

| Field | Allowed value |
| --- | --- |
| `event`, `service`, `kind` | `ish_registry_v1`. Service is `index`, `automatic` or `training`. Kind is `pass` or `idle`. |
| `mode`, `outcome`, `duration_seconds` | Fixed pass mode and outcome, with a nonnegative duration. |
| `counts`, `progress`, `limits` | Allowlisted work counts, progress counts and boolean limits. |
| `decisions`, `moves`, `provider_batches`, `provider_deferrals` | Fixed category names and nonnegative integer counts. |
| `training_exclusions`, `training_deferrals`, `training_repeated_deferrals` | Fixed reasons and aggregate counts, including failed training attempts. |
| `issues`, `cause` | Fixed issue categories. Lost reports use `child_timeout` or `child_result_unavailable`. |
| `detail_omitted`, `uncertain` | Booleans on a compact event whose full details exceeded the atomic pipe limit. |

Exclude stderr, one-shot CLI output and generic container log forwarding. The automatic worker writes the private recovery key to stderr before applying an operation.
The automatic and training parents keep model publication correlation in restricted stderr. Keep those logs under local operator access. If the collector cannot enforce the separation and allowlist, leave central collection disabled. No collector configuration changes ship with this feature.

Use a pipe for the central stdout stream. The producer drops an event if the pipe is full.
If details exceed the atomic limit, a compact event retains the outcome and uncertainty.
Treat gaps in the event stream as missing evidence.
Check `ish_registry_observed_total{kind="log",outcome="dropped"}` when the exporter is enabled.

Idle checks and repetitive healthy empty passes share a one-minute log cadence.
Metrics still record every received pass and coverage flag.
Coverage flags alone do not make an empty automatic pass log immediately.
The first healthy pass after an error still logs.
Training remains offline and reports aggregate progress. A missing child result shows an unknown pass without item counts. It cannot establish success, record zero work or authorize a retry.

## Investigate stalled or uncertain work

Use the following PromQL expressions as starting points. Adjust windows to match the job cadence and filter by the scrape target.
Process counters reset on restart. Use `rate()` for rates and `increase()` for counts in a time window.

```promql
time() - ish_registry_loop_timestamp_seconds
time() - ish_registry_last_result_timestamp_seconds{service="index"}
increase(ish_registry_passes_total{outcome="unknown"}[15m])
ish_registry_snapshot_available == 0
ish_registry_move_items{state=~"expired_sending|outcome_unknown|flags_unverified"} > 0
ish_registry_provider_claims > 0
ish_registry_model_accounts{state="awaiting_folder_discovery"} > 0
```

Alert separately when a target is absent or has not yet reported a result after restart.
Set the stall window beyond the expected poll cadence and child time limit.
A fresh loop and rising idle counter indicate an active scheduler with no due work.
Use result freshness on permanent index gaps. Alert on those gaps as a separate condition.
A bounded automatic pass can succeed while coverage is limited. An uncertain MOVE makes the pass partial.
Check the discovery bit, both gap counts and the last index outcomes before assuming a queue is drained.
Review training events for exclusion and deferral counts after a failed attempt.
Use the private training report to inspect the last compatible publication.

In VictoriaLogs, match parsed events with `event=ish_registry_v1` and `kind=pass`.
Use these field examples after parsing the event JSON.

| Diagnosis | Example field filter |
| --- | --- |
| Local cooldown | `provider_deferrals.embedding_rate_wait > 0` |
| Provider returned a throttle response | `provider_batches.embedding_rate_wait > 0` |
| Request response recovered | `provider_batches.response_ok > 0` on a later pass |
| Worker report lost | `outcome=unknown` |
| MOVE outcome or flags uncertain | `moves.outcome_unknown > 0` or `moves.flags_unverified > 0` |
| Provider request uncertain | `provider_batches.embedding_request_uncertain > 0` or `issues` contains `embedding_request_uncertain` |
| Abbreviated event still has uncertainty | `uncertain=true` |
| Useful index work | `counts.indexed > 0` or `counts.created > 0` |

For uncertain MOVE results, inspect the restricted recovery key and the operation receipt before taking action. Check mailbox evidence only with separate authorization. A metric cannot authorize resending a MOVE or an embedding request. Keep detailed quality, latency and billing evaluation separate.
