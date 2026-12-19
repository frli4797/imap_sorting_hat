/** Bind the account-specific settings editor to the same HTTP API as the CLI. */
function createImapSettings({ onSessionExpired, onSave }) {
  const panel = document.querySelector("#imap-settings");
  const mode = document.querySelector("#imap-mode");
  const form = document.querySelector("#imap-form");
  const status = document.querySelector("#imap-status");
  const edit = document.querySelector("#edit-imap");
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
  let editedIdentity = null;

  function setBusy(busy) {
    for (const control of form.querySelectorAll("input, button")) control.disabled = busy;
    edit.disabled = busy;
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

  function cancel() {
    active?.abort();
    active = null;
    snapshot = null;
    editedIdentity = null;
    password.value = "";
    mode.textContent = "";
    status.textContent = "";
    form.hidden = true;
    panel.hidden = true;
    clearDiscovery();
    setBusy(false);
  }

  function select(id) {
    cancel();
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
    form.hidden = false;
  }

  function values() {
    const result = {
      host: host.value, username: username.value, dry_run: dryRun.checked, revision: snapshot.revision,
    };
    if (password.value) result.password = password.value;
    for (const group of groups) {
      result[group.dataset.folderGroup] = Array.from(group.querySelectorAll(".folder-entry"), (row) => {
        const [path, recursive] = row.querySelectorAll("input");
        return recursive.checked ? { name: path.value, include_subfolders: true } : path.value;
      });
    }
    return result;
  }

  function checkedValues() {
    identityEdited();
    if (!snapshot || !form.reportValidity()) return null;
    if ((host.value !== snapshot.host || username.value !== snapshot.username) && !password.value) {
      status.textContent = "Enter a new password for this IMAP login.";
      password.focus();
      return null;
    }
    return values();
  }

  async function request(path, method, payload, onSuccess) {
    if (!account || active) return;
    const controller = new AbortController();
    active = controller;
    setBusy(true);
    status.textContent = "Working…";
    try {
      const response = await fetch(`/v1/accounts/${encodeURIComponent(account)}/imap${path}`, {
        method, signal: controller.signal,
        ...(payload ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) } : {}),
      });
      if (active !== controller) return;
      if (response.status === 401) {
        onSessionExpired();
        return;
      }
      const result = await response.json();
      if (active !== controller) return;
      if (response.ok) {
        onSuccess(result);
        return true;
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

  edit.addEventListener("click", async () => {
    cancel();
    panel.hidden = false;
    const opened = await request("", "GET", null, (settings) => {
      render(settings);
      status.textContent = "";
    });
    if (opened) host.focus();
  });
  document.querySelector("#cancel-imap").addEventListener("click", () => {
    cancel();
    edit.focus();
  });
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
