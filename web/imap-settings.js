import { accountApi } from "./account-api.js";

/** Bind the account-specific settings editor to the same HTTP API as the CLI. */
export function createImapSettings({ onSessionExpired, onSave, onVisibilityChanged }) {
  const panel = document.querySelector("#imap-settings");
  const mode = document.querySelector("#imap-mode");
  const form = document.querySelector("#imap-form");
  const status = document.querySelector("#imap-status");
  const edit = document.querySelector("#edit-imap");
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
  const listed = document.querySelector("#imap-listed-folders");
  const targets = document.querySelector("#imap-targets");
  const groups = Array.from(form.querySelectorAll("[data-folder-group]"));
  let account = null;
  let active = null;
  let snapshot = null;
  let savedDraft = null;
  let editedIdentity = null;

  /** Disable form actions during requests and keep the editor open while saving. */
  function setBusy(busy, saving = false) {
    for (const control of form.querySelectorAll("input, button")) control.disabled = busy;
    edit.disabled = back.disabled = cancelEdits.disabled = saving;
    if (!busy) updateAutomaticControl();
  }

  function clearDiscovery() {
    discoveries.hidden = true;
    listed.replaceChildren();
    targets.textContent = "";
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
    edit.setAttribute("aria-expanded", String(open));
    if (!open) onVisibilityChanged(false);
  }

  /** Invalidate private editor state on account or session changes. */
  function select(id) {
    reset();
    setOpen(false);
    account = id;
    edit.hidden = !id;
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
    remove.addEventListener("click", () => row.remove());
    row.append(inputLabel, recursiveLabel, remove);
    group.querySelector(".folder-entries").append(row);
    return path;
  }

  for (const group of groups) {
    group.querySelector(".add-folder").addEventListener("click", () => addEntry(group).focus());
  }

  /** Render the server settings and record the clean form values. */
  function render(settings) {
    snapshot = settings;
    host.value = settings.host;
    username.value = settings.username;
    editedIdentity = JSON.stringify([host.value, username.value]);
    password.value = "";
    clearDiscovery();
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
  async function request(path, method, payload, onSuccess) {
    if (!account || active) return;
    const controller = new AbortController();
    active = controller;
    setBusy(true, method === "PATCH");
    status.textContent = "Working…";
    try {
      const response = await accountApi.imap(account, path, method, payload, controller.signal);
      if (active !== controller) return;
      if (response.status === 401) {
        onSessionExpired();
        return;
      }
      const result = await response.json();
      if (active !== controller) return;
      if (response.ok) {
        onSuccess(result);
        return result;
      }
      if (result.code === "configuration_changed" || result.code === "revision_conflict") {
        password.value = "";
        clearDiscovery();
      }
      status.textContent = result.error || "IMAP request failed.";
    } catch {
      if (active === controller) status.textContent = "Could not reach the account API.";
    } finally {
      if (active === controller) {
        active = null;
        setBusy(false);
      }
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
  document.querySelector("#discover-imap").addEventListener("click", () => {
    const payload = checkedValues();
    if (payload) request("/folders", "POST", payload, (result) => {
      listed.replaceChildren();
      for (const folder of result.folders) {
        const item = document.createElement("li");
        item.textContent = folder;
        listed.append(item);
      }
      const destinations = result.resolved.destination_folders;
      targets.textContent = destinations.length
        ? `Selected leaf destinations: ${destinations.join(", ")}`
        : "No selected destination resolved to a selectable leaf folder.";
      discoveries.hidden = false;
      status.textContent = "Folders discovered.";
    });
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
      render(settings);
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
