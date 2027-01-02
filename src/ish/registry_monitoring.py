"""Bounded operational evidence for the registry service parents."""

from collections import Counter
import ipaddress
import json
import logging
import os
import stat
import sys
import time

from prometheus_client import CollectorRegistry, Counter as MetricCounter, Gauge, Histogram, start_http_server
from prometheus_client.core import GaugeMetricFamily

_EVENT = "ish_registry_v1"
_SERVICES = {"index", "automatic", "training"}
_MODES = {"dry_run", "live", "unknown"}
_HEALTHY = {"complete", "dry_run", "published"}
_DECISIONS = {"ambiguous", "confident", "disallowed_destination", "index_pending", "low_confidence",
              "same_folder", "vector_unavailable", "index_invalid"}
_MOVES = {"pending", "sending", "acknowledged", "applied", "stale", "unsupported", "not_attempted",
          "outcome_unknown", "flags_unverified", "expired_sending", "expired_pending", "expired_acknowledged"}
_PROVIDER = {"response_ok", "embedding_request_uncertain", "embedding_billing_required",
             "embedding_quota_exhausted", "embedding_credential_rejected", "embedding_rate_wait",
             "embedding_provider_rejected"}
_ISSUES = _PROVIDER | {"embedding_cache_invalid", "embedding_input_too_large", "embedding_input_unavailable",
                       "index_message_too_large", "index_message_unreadable", "index_folder_read_failed", "discovery_failed",
                       "uidvalidity_changed", "uidvalidity_reused", "uidnext_regressed", "configuration_changed"}
_OUTCOMES = {"complete", "partial", "dry_run", "published", "index_pass_failed", "automatic_pass_failed",
             "awaiting_folder_discovery", "model_missing", "model_incompatible", "model_corrupt",
             "model_changed", "training_destinations_changed", "training_generation_changed",
             "insufficient_examples", "established_split_conflict", "established_temporary_absence", "inactive_profile", "embedding_upgrade_held",
             "fit_failed", "publication_failed", "stale_inputs", "training_busy", "training_storage_error",
             "configuration_busy", "configuration_changed", "configuration_invalid", "discovery_failed",
             "credential_unavailable", "deadline_exceeded", "mailbox_read_failed", "account_not_found"}
_EXCLUSIONS = {"temporary_absence", "history_reserved", "history_duplicate", "history_conflict", "old_generation",
               "history_deferred", "history_surplus", "ambiguous", "retired", "ish_move", "uncertain_placement", "inactive_profile",
               "incompatible_input", "ineligible_destination", "missing_label", "missing_vector"}
_DEFERRALS = {"temporary_absence", "insufficient_groups", "insufficient_messages", "missing_vectors", "split_conflict", "unverified_identity"}
_COUNTS = {"indexed", "examined", "proposed", "skipped", "messages_unavailable", "vectors_unavailable",
           "eligible", "fit", "held_out"}
_PROGRESS = ("pending", "discovery_complete", "oversized_pending", "unreadable_pending")
LOGGER = logging.getLogger(__name__)


def _bounded(value, allowed):
    """Collapse unknown strings and other values into one fixed series."""
    return value if isinstance(value, str) and value in allowed else "other"


def _counts(values, allowed=None):
    """Copy counts and normalize labels without copying arbitrary input fields."""
    counts = Counter()
    for key, value in values.items():
        if type(value) is int and value >= 0:
            counts[_bounded(key, allowed) if allowed is not None else key] += value
    return dict(counts)


def public_pass(service, result, duration):
    """Build the public event from known fields rather than filtering a private dump."""
    event = dict(event=_EVENT, service=_bounded(service, _SERVICES), kind="pass", duration_seconds=round(duration, 3),
                 mode="unknown", outcome="unknown")
    if result is None:
        return event
    status = _bounded(result.get("status"), _OUTCOMES)
    event.update(outcome=status, mode=_bounded(result.get("mode", "unknown"), _MODES))
    counts = _counts({key: result.get(key) for key in _COUNTS})
    for field, labels in (("decisions", _DECISIONS), ("provider_batches", _PROVIDER),
                          ("provider_deferrals", _ISSUES)):
        if field in result:
            event[field] = _counts(result[field], labels)
    if "outcomes" in result:
        event["moves"] = dict(Counter(_bounded(item.get("status"), _MOVES) for item in result["outcomes"]))
    incomplete = {name: result[name] for name in ("source_coverage_truncated", "limit_reached", "backlog")
                  if type(result.get(name)) is bool}
    if incomplete:
        event["limits"] = incomplete
    if status in _HEALTHY and set(event.get("moves", {})) - {"applied"}:
        event["outcome"] = "partial"
    if service == "training":
        exclusions = _counts(result.get("excluded", {}), _EXCLUSIONS)
        if exclusions:
            event["training_exclusions"] = exclusions
        deferred, repeated = Counter(), Counter()
        for assessment in result.get("destination_assessment", {}).values():
            reason = assessment.get("reason")
            if reason:
                reason = _bounded(reason, _DEFERRALS)
                deferred[reason] += 1
                if assessment.get("repeated_deferral") is True:
                    repeated[reason] += 1
        if deferred:
            event["training_deferrals"] = dict(deferred)
        if repeated:
            event["training_repeated_deferrals"] = dict(repeated)
    if result.get("issues"):
        event["issues"] = sorted({_bounded(issue, _ISSUES) for issue in result["issues"]})
    embeddings = result.get("embeddings", {})
    progress = _counts({key: result.get(key, embeddings.get(key)) for key in _PROGRESS})
    if type(embeddings.get("discovery_complete")) is bool:
        progress["discovery_complete"] = int(embeddings["discovery_complete"])
    if progress:
        event["progress"] = progress
    counts.update(_counts({key: embeddings.get(key) for key in ("created", "reused")}))
    if counts:
        event["counts"] = counts
    return event


def registry_snapshot(registry, scope, *, now):
    """Read model and claim evidence for one owned account in a short SQLite snapshot."""
    from .account_training import AccountTraining

    owner, account = scope
    trainer = AccountTraining(registry, owner, account)
    with registry._connect(read_only=True) as db:
        db.execute("PRAGMA busy_timeout=50")
        deadline = time.monotonic() + .10
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        db.execute("BEGIN")
        registered = db.execute(
            """SELECT i.account_id FROM accounts a LEFT JOIN account_yaml_imports i ON a.id=i.account_id
               WHERE a.owner_id=? AND a.id=?""", scope,
        ).fetchone()
        if registered is None:
            raise ValueError("Monitoring scope unavailable.")
        models = dict(compatible=0, awaiting_folder_discovery=0, unavailable=0)
        publication = None
        report = None
        if registered[0] is not None:
            model_scope, _, _ = trainer._scope(db)
            report = trainer._compatible_report(db, model_scope)
        if report is None:
            models["unavailable"] = 1
        elif model_scope.awaiting_discovery:
            models["awaiting_folder_discovery"] = 1
        else:
            models["compatible"] = 1
            publication = report["published_at"]

        claims = 0
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='embedding_claims'").fetchone():
            claims = db.execute(
                """SELECT COUNT(*) FROM training_embedding_scopes s JOIN embedding_claims c ON c.scope_id=s.id
                   WHERE s.owner_id=? AND s.account_id=?""", scope,
            ).fetchone()[0]
        moves = Counter(dict.fromkeys(_MOVES, 0))
        for status, count in db.execute(
            """SELECT CASE WHEN o.status='running' AND o.lease_until<=?
                          AND i.status IN ('sending','pending','acknowledged')
                          THEN 'expired_' || i.status ELSE i.status END AS evidence, COUNT(*)
               FROM sorting_operations o JOIN sorting_previews p ON p.id=o.preview_id
               JOIN sorting_items i ON i.operation_id=o.id
               WHERE o.account_id=? AND p.owner_id=? GROUP BY evidence""", (now, account, owner),
        ):
            moves[_bounded(status, _MOVES)] += count
        return dict(models=models, oldest_publication=publication, moves=moves, claims=claims)


class _RegistryEvidence:
    """Expose unavailability without retaining a prior scrape as current evidence."""

    def __init__(self, service, registry, scope):
        self.service, self.registry, self.scope = service, registry, scope

    def describe(self):
        return ()

    def collect(self):
        try:
            state = registry_snapshot(self.registry, self.scope, now=time.time())
        except Exception:
            state = None
        health = GaugeMetricFamily("ish_registry_snapshot_available", "Current registry read succeeded", labels=["service"])
        health.add_metric([self.service], int(state is not None))
        yield health
        if state is None:
            return
        for suffix, help_text, values in (
            ("model_accounts", "Accounts by compatible metadata state", state["models"]),
            ("move_items", "Stored MOVE items by state including manual operations", state["moves"]),
        ):
            gauge = GaugeMetricFamily(f"ish_registry_{suffix}", help_text, labels=["service", "state"])
            for name, value in values.items():
                gauge.add_metric([self.service, name], value)
            yield gauge
        for suffix, help_text, value in (
            ("provider_claims", "Outstanding claimed provider inputs", state["claims"]),
            ("oldest_publication_timestamp_seconds", "Oldest compatible model publication time", state["oldest_publication"]),
        ):
            if value is not None:
                gauge = GaugeMetricFamily(f"ish_registry_{suffix}", help_text, labels=["service"])
                gauge.add_metric([self.service], value)
                yield gauge


class Monitor:
    """Report one completed parent observation and aggregate metrics when enabled."""

    def __init__(self, service):
        self.service = _bounded(service, _SERVICES)
        self.metrics = None
        self._idle_at = float("-inf")
        self._first_healthy = True

    def start(self, registry, *, scope=None):
        """Start the opted-in exporter with its own registry and a restricted bind."""
        port = os.environ.get("ISH_REGISTRY_METRICS_PORT")
        if not port:
            return
        try:
            number = int(port)
            if not 1 <= number <= 65535:
                raise ValueError("Use a valid port.")
            address = ipaddress.ip_address(os.environ.get("ISH_REGISTRY_METRICS_ADDR", "127.0.0.1"))
            if (not address.is_private or address.is_unspecified or address.is_multicast
                    or getattr(address, "ipv4_mapped", None) is not None):
                raise ValueError("Use a restricted address.")
            local = CollectorRegistry()
            if self.service == "index" and scope is not None:
                local.register(_RegistryEvidence(self.service, registry, scope))
            factory = dict(registry=local)
            self.passes = MetricCounter("ish_registry_passes", "Observed child pass outcomes",
                                       ("service", "mode", "outcome"), **factory)
            self.duration = Histogram("ish_registry_pass_duration_seconds", "Observed parent pass time",
                                      ("service", "mode"), **factory)
            self.success = Gauge("ish_registry_last_success_timestamp_seconds", "Last observed successful pass",
                                 ("service",), **factory)
            self.loop_at = Gauge("ish_registry_loop_timestamp_seconds", "Last observed parent activity time",
                                 ("service",), **factory)
            self.result_at = Gauge("ish_registry_last_result_timestamp_seconds", "Last received child report time",
                                   ("service",), **factory)
            self.work = MetricCounter("ish_registry_observed", "Observed counts from child results",
                                      ("service", "mode", "kind", "outcome"), **factory)
            self.progress = Gauge("ish_registry_index_progress", "Last observed index progress; NaN when unknown",
                                  ("service", "kind"), **factory)
            start_http_server(number, addr=str(address), registry=local)
            self.metrics = local
        except Exception:
            LOGGER.warning("Registry metrics unavailable.")

    @staticmethod
    def _emit(event):
        """Write one allowlisted stdout event without waiting on a collector pipe."""
        try:
            line = json.dumps(event, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
            try:
                fd = sys.stdout.fileno()
                pipe = stat.S_ISFIFO(os.fstat(fd).st_mode)
            except (AttributeError, OSError, TypeError, ValueError):
                pipe = False
            if not pipe:
                print(line, end="", flush=True)
                return True
            maximum = os.fpathconf(fd, "PC_PIPE_BUF")
            payload = line.encode()
            if len(payload) > maximum:
                summary = {key: event[key] for key in ("event", "service", "kind", "mode", "outcome", "cause")
                           if key in event}
                summary["detail_omitted"] = True
                summary["uncertain"] = (
                    event.get("outcome") == "unknown"
                    or bool({"outcome_unknown", "flags_unverified"} & event.get("moves", {}).keys())
                    or "embedding_request_uncertain" in event.get("provider_batches", {})
                    or "embedding_request_uncertain" in event.get("issues", ())
                )
                payload = (json.dumps(summary, separators=(",", ":")) + "\n").encode()
                if len(payload) > maximum:
                    return False
            blocking = os.get_blocking(fd)
            if blocking:
                os.set_blocking(fd, False)
            try:
                return os.write(fd, payload) == len(payload)
            finally:
                if blocking:
                    os.set_blocking(fd, True)
        except (OSError, ValueError):
            return False

    def _log(self, event):
        """Keep an exporter-visible count even when a collector does not accept a log."""
        if not self._emit(event) and self.metrics is not None:
            self.work.labels(self.service, "unknown", "log", "dropped").inc()

    def idle(self):
        """Count a schedule check and emit a periodic sanitized idle event."""
        try:
            if self.metrics is not None:
                self.work.labels(self.service, "unknown", "schedule", "idle").inc()
                self.loop_at.labels(self.service).set(time.time())
            now = time.monotonic()
            if now - self._idle_at >= 60:
                self._idle_at = now
                self._log(dict(event=_EVENT, service=self.service, kind="idle"))
        except Exception:
            pass

    def _report(self, event):
        """Share idle cadence with quiet passes while keeping first success and recovery."""
        healthy = event["outcome"] in _HEALTHY
        quiet = healthy and not (
            any(event.get("counts", {}).values()) or event.get("limits", {}).get("backlog")
            or event.get("decisions") or event.get("moves") or event.get("issues")
            or event.get("provider_batches") or event.get("provider_deferrals")
            or event.get("training_exclusions") or event.get("training_deferrals")
            or event.get("progress", {}).get("discovery_complete", 1) == 0
            or event.get("progress", {}).get("pending", 0)
        )
        now = time.monotonic()
        if not quiet or self._first_healthy or now - self._idle_at >= 60:
            if quiet:
                self._idle_at = now
            self._log(event)
        self._first_healthy = not healthy

    def observe(self, result, duration, *, failure=None):
        """Count one result; a lost child provides no item or provider evidence."""
        try:
            if result is not None and result.get("status") == "not_due":
                self.idle()
                return
            event = public_pass(self.service, result, duration)
            if result is None and failure is not None:
                event["cause"] = "child_timeout" if failure == "deadline_exceeded" else "child_result_unavailable"
            self._report(event)
            if self.metrics is None:
                return
            self.loop_at.labels(self.service).set(time.time())
            mode, outcome = event["mode"], event["outcome"]
            self.passes.labels(self.service, mode, outcome).inc()
            self.duration.labels(self.service, mode).observe(duration)
            if result is not None:
                self.result_at.labels(self.service).set(time.time())
            if outcome in _HEALTHY:
                self.success.labels(self.service).set(time.time())
            for kind in ("counts", "decisions", "moves", "provider_batches", "provider_deferrals"):
                for name, count in event.get(kind, {}).items():
                    self.work.labels(self.service, mode, kind, name).inc(count)
            for name, limited in event.get("limits", {}).items():
                if limited:
                    self.work.labels(self.service, mode, "limit", name).inc()
            if "cause" in event:
                self.work.labels(self.service, mode, "failure", event["cause"]).inc()
            for issue in event.get("issues", []):
                self.work.labels(self.service, mode, "issue", issue).inc()
            if self.service == "index":
                for name in _PROGRESS:
                    self.progress.labels(self.service, name).set(event.get("progress", {}).get(name, float("nan")))
        except Exception:
            pass
