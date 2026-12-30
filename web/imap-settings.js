import { accountApi } from "./account-api.js";
import { createFolderTree, folderRuleKey } from "./folder-tree.js";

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

  /** Disable form actions during requests and keep the editor open while saving. */
  function setBusy(busy, saving = false) {
    for (const control of form.querySelectorAll("input, button, select")) control.disabled = busy;
    edit.disabled = back.disabled = cancelEdits.disabled = saving;
    if (!busy) updateAutomaticControl();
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
