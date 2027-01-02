import { accountApi } from "./account-api.js";
import { createFolderTree, folderRuleKey } from "./folder-tree.js";

/** Render offline results without treating absent evidence as a zero rate. */
function showReport(panel, result) {
  const percent = value => value == null ? "unavailable" : (100 * value).toFixed(2) + "%";
  function add(parent, tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;
    parent.append(element);
    return element;
  }
  panel.replaceChildren();
  if (result.status !== "published") {
    const messages = {
      awaiting_folder_discovery: "Waiting for folder discovery.",
      no_compatible_model: "No compatible model is available.",
    };
    add(panel, "p", messages[result.status] || "Model report unavailable.");
    return;
  }
  add(panel, "h3", "Offline model evaluation");
  add(panel, "p", `Published ${new Date(result.published_at * 1000).toLocaleString()} · ${result.evaluation_method || "Method unavailable"}`);
  add(panel, "p", `${result.fit} fit examples · ${result.held_out} grouped holdout examples · Top choice accuracy ${percent(result.accuracy)}`);
  const sources = Object.entries(result.eligible_by_source).map(([name, count]) => `${count} ${name.replaceAll("_", " ")}`);
  if (sources.length) add(panel, "p", "Eligible examples including deferred folders · " + sources.join(" · "));
  const c = result.confidence;
  if (c) {
    add(panel, "p", `Trainer thresholds at evaluation: score > ${c.probability}, gap ≥ ${c.gap}. Live settings may differ.`);
    add(panel, "p", `${c.accepted} confident · ${c.correct} correct · ${c.errors} errors · Precision ${percent(c.precision)} · Coverage ${percent(c.coverage)} · Confident and correct across all examples ${percent(c.correct_share)}`);
  } else {
    add(panel, "p", "Confidence results unavailable for this publication.");
  }
  add(panel, "p", "Held-out labels can include inferred filings. These estimates exclude live mailbox and MOVE checks. They do not measure actual moves.");
  add(panel, "p", "Precision measures how often predictions were correct. Recall measures how often the top choice found the actual folder. Coverage measures how often a prediction passed both thresholds.");
  const list = add(panel, "dl", "");
  for (const [name, row] of Object.entries(result.folders)) {
    add(list, "dt", name);
    if (row.eligible != null) {
      add(list, "dd", `${row.eligible} eligible · ${row.groups ?? "unknown"} distinct inputs · ${row.missing_vectors ?? "unknown"} missing vectors`);
    }
    if (row.reason) {
      add(list, "dd", "Deferred (" + row.reason.replaceAll("_", " ") + ")");
      continue;
    }
    const parts = row.base_fit == null ? "" : ` (${row.base_fit} base, ${row.indexed_supplements} indexed and ${row.retained_supplements} retained supplements)`;
    add(list, "dd", `${row.fit} fit${parts} · ${row.held_out} held out (support)`);
    add(list, "dd", `Top choice · ${row.predicted} predicted here · ${row.correct} correct · Precision ${percent(row.precision)} · Recall ${percent(row.recall)}`);
    const decision = row.confidence;
    if (decision) {
      add(list, "dd", `Confident predictions here · ${decision.accepted} accepted · ${decision.correct} correct · ${decision.errors} errors · Precision ${percent(decision.precision)}`);
      add(list, "dd", `Actual label · Coverage ${percent(decision.coverage)} · Confident and correct ${percent(decision.correct_share)}`);
    }
  }
}

/** Bind the account-specific settings editor to the same HTTP API as the CLI. */
export function createImapSettings({ onSessionExpired, onSave, onVisibilityChanged }) {
  const panel = document.querySelector("#imap-settings");
  const mode = document.querySelector("#imap-mode");
  const form = document.querySelector("#imap-form");
  const status = document.querySelector("#imap-status");
  const edit = document.querySelector("#edit-imap");
  const listNotice = document.querySelector("#imap-list-notice");
  const back = document.querySelector("#back-to-preview");
  const cancelEdits = document.querySelector("#cancel-imap");
  const discard = document.querySelector("#discard-imap");
  const host = document.querySelector("#imap-host");
  const username = document.querySelector("#imap-username");
  const password = document.querySelector("#imap-password");
  const dryRun = document.querySelector("#imap-dry-run");
  const automatic = document.querySelector("#automatic-settings");
  const automaticEnabled = document.querySelector("#automatic-sorting");
  const automaticInterval = document.querySelector("#automatic-interval");
  const automaticWarning = document.querySelector("#automatic-live-warning");
  const automaticLive = document.querySelector("#automatic-live-moves");
  const rollback = document.querySelector("#rollback-imap");
  const discoveries = document.querySelector("#imap-discovery");
  const discoveryStatus = document.querySelector("#imap-discovery-status");
  const manualPaths = document.querySelector("#imap-folder-paths");
  const unlisted = document.querySelector("#imap-unlisted");
  const effectiveStatus = document.querySelector("#imap-effective-status");
  const discoverButton = document.querySelector("#discover-imap");
  const groups = Array.from(form.querySelectorAll("[data-folder-group]"));
  const tree = createFolderTree(document.querySelector("#imap-listed-folders"), (role, name, scope) => {
    const group = groups.find((field) => field.dataset.folderGroup === role);
    const [existing, ...duplicates] = [...group.querySelectorAll(".folder-entry")].filter(
      (row) => folderRuleKey(row.querySelector("input").value) === folderRuleKey(name),
    );
    if (!scope) {
      existing?.remove();
    } else if (existing) {
      existing.querySelector('input[type="checkbox"]').checked = scope === "recursive";
    } else {
      addEntry(group, scope === "recursive" ? { name, include_subfolders: true } : name);
    }
    for (const row of duplicates) row.remove();
    rulesEdited();
  });
  let account = null;
  let active = null;
  let backgroundDiscovery = null;
  let snapshot = null;
  let savedDraft = null;
  let editedIdentity = null;
  const training = document.querySelector("#training");
  const retrain = document.querySelector("#retrain");
  const refresh = document.querySelector("#refresh-training");
  const trainingStatus = document.querySelector("#training-status");
  const folders = document.querySelector("#training-folders");
  let latest = null;
  let checking = null;

  const viewReport = document.querySelector("#view-report");
  const report = document.querySelector("#model-report");
  let reporting = null;

  /** Discard both visible results and late responses for an earlier editor. */
  function clearReport() {
    reporting?.abort();
    reporting = null;
    report.replaceChildren();
    viewReport.setAttribute("aria-expanded", "false");
  }

  viewReport.addEventListener("click", async () => {
    if (report.hasChildNodes()) return clearReport();
    const controller = new AbortController();
    reporting = controller;
    viewReport.setAttribute("aria-expanded", "true");
    report.textContent = "Reading model report…";
    try {
      const response = await accountApi.modelReport(account, controller.signal);
      if (reporting !== controller) return;
      if (response.status === 401) return onSessionExpired();
      const result = await response.json();
      if (reporting !== controller) return;
      if (response.ok && result.revision === snapshot.revision) showReport(report, result);
      else report.textContent = "Report unavailable. Reopen Account details.";
    } catch {
      if (reporting === controller) report.textContent = "Model report unavailable.";
    }
  });

  /** Refresh controls after both typed and tree-driven edits. */
  function trainingControls() {
    const dirty = password.value || (snapshot && savedDraft !== draft());
    document.querySelector("#training-edits").hidden = !dirty;
    if (dirty) clearReport();
    viewReport.disabled = Boolean(active || checking || dirty);
    refresh.disabled = Boolean(active || checking);
    retrain.disabled = Boolean(refresh.disabled || dirty || !latest || latest.requested_at && !latest.finished_at);
  }

  /** Keep attempt results separate from the most recent publication for this mailbox. */
  function showTraining(result) {
    const date = (time) => new Date(time * 1000).toLocaleString();
    const messages = {
      idle: "No retraining requested.", superseded: "Settings changed. Request again for the saved settings.",
      pending: "Waiting for the offline trainer. It normally checks every minute. If the wait persists, ask the operator to check the trainer.",
      running: "Trainer started. Refresh to check completion.",
      awaiting_discovery: "Waiting for the indexer to discover folders with the saved settings.",
      awaiting_index: "Waiting for the indexer to catch up with destination folders.",
      stale_inputs: "Training inputs changed. Request again after indexing settles.",
      published: "Model published. Refresh Preview before approving suggestions.",
    };
    const failed = ["fit_failed", "publication_failed", "training_storage_error"].includes(result.status);
    const lines = [messages[result.status] ||
      `${failed ? "Training failed" : "Deferred"} (${result.status.replaceAll("_", " ")}).`];
    if (result.requested_at) {
      const age = Math.max(0, Math.floor((Date.now() / 1000 - result.requested_at) / 60));
      lines.push(`Requested ${date(result.requested_at)} (${age} min ago).`);
    }
    if (result.finished_at) lines.push(`Finished ${date(result.finished_at)}.`);
    if (result.last_publication) lines.push(`Last mailbox publication ${date(result.last_publication)}.`);
    if (result.gaps != null) lines.push(`Current index: ${result.incomplete} incomplete folders, ${result.gaps} oversized messages, ${result.queued} embedding checks queued.`);
    trainingStatus.textContent = lines.join(" ");
    for (const [name, row] of Object.entries(result.assessment || {})) {
      const term = document.createElement("dt");
      const info = document.createElement("dd");
      term.textContent = name;
      const decision = row.reason ? `Deferred (${row.reason.replaceAll("_", " ")})`
        : result.status === "published" ? "Included" : "Qualified";
      info.textContent = `${decision}. ${row.eligible} eligible, ${row.groups} distinct inputs, ${row.missing_vectors} missing vectors, ${(row.indexed_supplements || 0) + (row.retained_supplements || 0)} supplements.`;
      folders.append(term, info);
    }
  }

  /** A closed or replaced editor must never display another account's result. */
  async function checkTraining(submit = false) {
    if (!snapshot?.imported || (submit && (retrain.disabled || password.value || draft() !== savedDraft))) return;
    const payload = submit ? { revision: snapshot.revision, previous: latest.id } : null;
    clearReport();
    checking?.abort();
    const controller = new AbortController();
    checking = controller;
    trainingControls();
    folders.replaceChildren();
    trainingStatus.textContent = "Checking training…";
    try {
      const response = await accountApi.training(account, payload, controller.signal);
      if (checking !== controller) return;
      if (response.status === 401) return onSessionExpired();
      const result = await response.json();
      if (checking !== controller) return;
      if (!response.ok || snapshot.revision !== result.revision) {
        latest = null;
        trainingStatus.textContent = result.error || "Settings changed. Reopen Account details.";
      } else {
        latest = result;
        showTraining(result);
      }
    } catch {
      if (checking === controller) {
        latest = null;
        trainingStatus.textContent = "Training status unavailable. Refresh to check.";
      }
    } finally {
      if (checking === controller) {
        checking = null;
        trainingControls();
      }
    }
  }

  form.addEventListener("input", trainingControls);
  form.addEventListener("change", trainingControls);
  retrain.addEventListener("click", () => checkTraining(true));
  refresh.addEventListener("click", () => checkTraining());

  /** Disable form actions during requests and keep the editor open while saving. */
  function setBusy(busy, saving = false) {
    for (const control of form.querySelectorAll("input, button, select")) control.disabled = busy;
    edit.disabled = back.disabled = cancelEdits.disabled = saving;
    if (!busy) updateAutomaticControl();
    trainingControls();
  }

  function clearDiscovery() {
    cancelBackgroundDiscovery();
    discoveries.hidden = true;
    manualPaths.open = true;
    tree.render([]);
    effectiveStatus.textContent = "";
    discoverButton.textContent = "Discover folders";
    unlisted.textContent = "";
  }

  function cancelBackgroundDiscovery() {
    backgroundDiscovery?.abort();
    backgroundDiscovery = null;
    discoveryStatus.textContent = "";
  }

  function rulesEdited() {
    trainingControls();
    if (discoveries.hidden) return;
    clearEffective();
    updateRules();
  }

  function clearEffective() {
    tree.clearEffective();
    effectiveStatus.textContent = "Refresh folders to check effective behavior for these rules.";
  }

  function updateRules() {
    const count = tree.update(values());
    unlisted.textContent = count ? `${count} unlisted rule(s) in Edit folder paths manually.` : "";
  }

  function updateAutomaticControl() {
    const identityChanged = snapshot && (host.value !== snapshot.host || username.value !== snapshot.username);
    const blocked = !automaticEnabled.checked || dryRun.checked || identityChanged;
    if (blocked) automaticLive.checked = false;
    automaticLive.disabled = Boolean(active || blocked);
    automaticWarning.hidden = !(snapshot?.automatic_live_moves_possible || automaticLive.checked);
  }

  for (const field of [automaticEnabled, dryRun]) {
    field.addEventListener("change", updateAutomaticControl);
  }

  function identityEdited() {
    const identity = JSON.stringify([host.value, username.value]);
    if (identity === editedIdentity) return;
    editedIdentity = identity;
    updateAutomaticControl();
    if (active) {
      active.abort();
      active = null;
      setBusy(false);
    }
    password.value = "";
    status.textContent = "";
    clearDiscovery();
  }

  for (const field of [host, username]) {
    field.addEventListener("input", identityEdited);
    field.addEventListener("change", identityEdited);
  }
  password.addEventListener("input", clearDiscovery);

  /** Clear settings and credentials, ignoring any response for this editor. */
  function reset() {
    active?.abort();
    active = null;
    clearReport();
    checking?.abort();
    checking = latest = null;
    trainingStatus.textContent = "";
    folders.replaceChildren();
    snapshot = null;
    savedDraft = null;
    editedIdentity = null;
    password.value = "";
    form.reset();
    for (const group of groups) group.querySelector(".folder-entries").replaceChildren();
    mode.textContent = "";
    status.textContent = "";
    form.hidden = true;
    clearDiscovery();
    setBusy(false);
    if (discard.open) discard.close();
  }

  /** Synchronize the editor, its toggle and the Preview's visibility. */
  function setOpen(open) {
    if (panel.hidden === !open) return;
    if (open) onVisibilityChanged(true);
    panel.hidden = !open;
    listNotice.hidden = open || !account;
    edit.setAttribute("aria-expanded", String(open));
    if (!open) onVisibilityChanged(false);
  }

  /** Invalidate private editor state on account or session changes. */
  function select(id) {
    reset();
    setOpen(false);
    account = id;
    edit.hidden = !id;
    listNotice.hidden = !id;
  }

  function addEntry(group, entry = "") {
    const row = document.createElement("div");
    row.className = "folder-entry";
    const inputLabel = document.createElement("label");
    const path = document.createElement("input");
    const name = group.querySelector("legend").textContent.replace(/s$/, "");
    inputLabel.textContent = `${name} name`;
    path.value = typeof entry === "string" ? entry : entry.name;
    path.autocomplete = "off";
    path.required = true;
    inputLabel.append(path);

    const recursiveLabel = document.createElement("label");
    recursiveLabel.className = "imap-option";
    const recursive = document.createElement("input");
    recursive.type = "checkbox";
    recursive.checked = typeof entry !== "string" && entry.include_subfolders;
    recursiveLabel.append(recursive, "Include subfolders");

    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => { row.remove(); rulesEdited(); });
    row.append(inputLabel, recursiveLabel, remove);
    group.querySelector(".folder-entries").append(row);
    return path;
  }

  for (const group of groups) {
    group.querySelector(".add-folder").addEventListener("click", () => {
      addEntry(group).focus();
      rulesEdited();
    });
    group.addEventListener("input", rulesEdited);
  }
  manualPaths.addEventListener("invalid", () => { manualPaths.open = true; }, true);

  /** Render the server settings and record the clean form values. */
  function render(settings, keepTree = false) {
    snapshot = settings;
    host.value = settings.host;
    username.value = settings.username;
    editedIdentity = JSON.stringify([host.value, username.value]);
    password.value = "";
    if (!keepTree) clearDiscovery();
    dryRun.checked = settings.mode === "legacy" || settings.dry_run;
    automatic.hidden = !settings.imported;
    automaticEnabled.checked = Boolean(settings.automatic_sorting);
    automaticInterval.value = settings.poll_interval_seconds ?? 30;
    automaticLive.checked = Boolean(settings.automatic_live_moves);
    updateAutomaticControl();
    const modeMessage = settings.mode === "legacy"
      ? "This account uses legacy YAML. Saving starts managed dry-run mode unless you turn it off."
      : "This account uses managed IMAP settings.";
    mode.textContent = modeMessage + (settings.manual_effective_dry_run ? " Manual approvals are blocked by dry-run." : "");
    rollback.hidden = settings.mode !== "managed" || settings.imported;
    for (const group of groups) {
      group.querySelector(".folder-entries").replaceChildren();
      for (const entry of settings[group.dataset.folderGroup]) addEntry(group, entry);
    }
    if (keepTree) rulesEdited();
    savedDraft = draft();
    form.hidden = false;
    training.hidden = !settings.imported;
    checkTraining();
  }

  /** Read IMAP settings as accepted by the account API, excluding the password. */
  function values() {
    const result = {
      host: host.value, username: username.value, dry_run: dryRun.checked, revision: snapshot.revision,
    };
    for (const group of groups) {
      result[group.dataset.folderGroup] = Array.from(group.querySelectorAll(".folder-entry"), (row) => {
        const [path, recursive] = row.querySelectorAll("input");
        return recursive.checked ? { name: path.value, include_subfolders: true } : path.value;
      });
    }
    return result;
  }

  /** Compare the form as displayed, including unfinished or invalid input. */
  function draft() {
    return JSON.stringify([values(), automaticEnabled.checked, automaticInterval.value, automaticLive.checked]);
  }

  /** Validate credentials and settings before a probe or save. */
  function checkedValues() {
    identityEdited();
    if (!snapshot || !form.reportValidity()) return null;
    if ((host.value !== snapshot.host || username.value !== snapshot.username) && !password.value) {
      status.textContent = "Enter a new password for this IMAP login.";
      password.focus();
      return null;
    }
    const result = values();
    if (password.value) result.password = password.value;
    return result;
  }

  /** Send a request and deliver its result only while this editor still owns it. */
  async function request(path, method, payload, onSuccess, background = false) {
    if (!account || active) return;
    const controller = new AbortController();
    cancelBackgroundDiscovery();
    const message = background ? discoveryStatus : status;
    if (background) {
      backgroundDiscovery = controller;
    } else {
      active = controller;
      setBusy(true, method === "PATCH");
    }
    const ownsRequest = () => (background ? backgroundDiscovery : active) === controller;
    message.textContent = background ? "Discovering folders…" : "Working…";
    try {
      const response = await accountApi.imap(account, path, method, payload, controller.signal);
      if (!ownsRequest()) return;
      if (response.status === 401) {
        onSessionExpired();
        return;
      }
      const result = await response.json();
      if (!ownsRequest()) return;
      if (response.ok) {
        onSuccess(result);
        return result;
      }
      if (result.code === "configuration_changed" || result.code === "revision_conflict") {
        password.value = "";
        clearDiscovery();
      }
      message.textContent = result.error || "IMAP request failed.";
    } catch {
      if (ownsRequest()) message.textContent = "Could not reach the account API.";
    } finally {
      if (active === controller) {
        active = null;
        setBusy(false);
      }
      if (backgroundDiscovery === controller) backgroundDiscovery = null;
    }
  }

  /** Open the editor and focus the form once it is ready, if focus stayed nearby. */
  async function open() {
    if (!account || !panel.hidden) return;
    setOpen(true);
    back.focus();
    const opened = await request("", "GET", null, (settings) => {
      render(settings);
      status.textContent = "";
    });
    if (opened && snapshot === opened && document.activeElement === back) host.focus();
    if (opened?.credential_configured && snapshot === opened) discover({ revision: opened.revision }, true);
  }

  /** Close the editor and discard its draft after any required confirmation. */
  function close() {
    reset();
    setOpen(false);
  }

  /** Ask before leaving an edited form and block navigation while a save resolves. */
  function requestClose() {
    if (panel.hidden || back.disabled) return;
    if (password.value || (snapshot && savedDraft !== draft())) discard.showModal();
    else close();
  }

  edit.addEventListener("click", () => {
    if (panel.hidden) open();
    else requestClose();
  });
  back.addEventListener("click", requestClose);
  cancelEdits.addEventListener("click", requestClose);
  document.querySelector("#keep-imap-edits").addEventListener("click", () => discard.close());
  document.querySelector("#discard-imap-edits").addEventListener("click", close);
  document.querySelector("#test-imap").addEventListener("click", () => {
    const payload = checkedValues();
    if (payload) request("/test", "POST", payload, () => {
      status.textContent = "IMAP login succeeded.";
    });
  });
  function discover(payload, background = false) {
    const ruleSignature = (settings) => JSON.stringify(groups.map((group) =>
      settings[group.dataset.folderGroup].map((entry) => typeof entry === "string"
        ? [entry, false] : [entry.name, Boolean(entry.include_subfolders)]),
    ));
    const requested = ruleSignature(background ? snapshot : payload);
    if (!discoveries.hidden) clearEffective();
    request("/folders?hierarchy=true", "POST", payload, (result) => {
      const current = payload.revision === snapshot.revision && requested === ruleSignature(values());
      const resolved = tree.render(result.hierarchy || result.folders.map((name) => ({ name, selectable: true })), current);
      discoveries.hidden = false;
      discoverButton.textContent = "Refresh folders";
      if (!manualPaths.contains(document.activeElement)) manualPaths.open = false;
      updateRules();
      if (resolved) {
        effectiveStatus.textContent = "Effective behavior for the discovered folders and these rules. Destination eligibility does not indicate training or predictions.";
      } else {
        clearEffective();
      }
      (background ? discoveryStatus : status).textContent = "Folders discovered.";
    }, background);
  }
  discoverButton.addEventListener("click", () => {
    const payload = checkedValues();
    if (payload) discover(payload);
  });
  form.addEventListener("submit", (event) => event.preventDefault());
  document.querySelector("#save-imap").addEventListener("click", () => {
    const payload = checkedValues();
    if (payload && snapshot.imported) {
      payload.automatic_sorting = automaticEnabled.checked;
      payload.poll_interval_seconds = automaticInterval.valueAsNumber;
      if (automaticLive.checked !== snapshot.automatic_live_moves) {
        payload.automatic_live_moves = automaticLive.checked;
      }
    }
    if (payload) request("", "PATCH", payload, (settings) => {
      render(settings, !discoveries.hidden);
      status.textContent = "IMAP settings saved.";
      onSave();
    });
  });
  rollback.addEventListener("click", () => {
    if (snapshot && window.confirm("Return this account to its legacy YAML settings?")) {
      request("", "PATCH", { revision: snapshot.revision, use_legacy: true }, (settings) => {
        render(settings);
        status.textContent = "This account now uses its legacy YAML settings.";
        onSave();
      });
    }
  });

  return { select };
}
