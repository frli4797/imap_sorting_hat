const statusLine = document.querySelector("#status");
const signIn = document.querySelector("#sign-in");
const credential = document.querySelector("#credential");
const signInButton = signIn.querySelector("button");
const accountSection = document.querySelector("#accounts");
const account = document.querySelector("#account");
const details = document.querySelector("#details");
const displayName = document.querySelector("#display-name");
const accountId = document.querySelector("#account-id");
const signOut = document.querySelector("#sign-out");
const preview = document.querySelector("#preview");
const previewButton = document.querySelector("#preview-button");
const previewStatus = document.querySelector("#preview-status");
const previewResults = document.querySelector("#preview-results");
const previewRows = previewResults.querySelector("tbody");
const reviewMoves = document.querySelector("#review-moves");
const recoverMoves = document.querySelector("#recover-moves");
const moveStatus = document.querySelector("#move-status");
const moveResults = document.querySelector("#move-results");
const confirmMoves = document.querySelector("#confirm-moves");
const confirmCount = document.querySelector("#confirm-count");
const confirmList = document.querySelector("#confirm-list");
const cancelMoves = document.querySelector("#cancel-moves");
const applyMoves = document.querySelector("#apply-moves");
let latestPreview = null;
let confirmation = null;
let selection = null;
let pendingPreview = null;

const imapSettings = createImapSettings({
  onSessionExpired: () => showSignIn("Your session expired. Sign in again."),
  onSave: () => {
    clearPreview();
    preview.hidden = false;
    previewStatus.textContent = "Settings changed. Run a new preview.";
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(selection.id));
  },
});

const reasons = {
  confident: "Confident",
  low_confidence: "Low confidence",
  ambiguous: "Top choices too close",
  disallowed_destination: "Destination unavailable",
  same_folder: "Same source and destination",
  message_unavailable: "Message unavailable",
};

function clearPreview() {
  pendingPreview?.abort();
  pendingPreview = null;
  preview.hidden = true;
  previewButton.disabled = false;
  previewStatus.textContent = "";
  previewResults.hidden = true;
  previewRows.replaceChildren();
  resetApproval();
  recoverMoves.hidden = true;
  recoverMoves.disabled = false;
  moveStatus.textContent = "";
  moveResults.replaceChildren();
}

function showSignIn(message = "") {
  imapSettings.select(null);
  selection = null;
  clearPreview();
  account.replaceChildren();
  accountSection.hidden = true;
  details.hidden = true;
  displayName.textContent = "";
  accountId.textContent = "";
  signIn.hidden = false;
  statusLine.textContent = message;
  credential.focus();
}

async function loadAccounts() {
  const response = await fetch("/v1/accounts");
  if (response.status === 401) {
    showSignIn();
    return;
  }
  if (!response.ok) throw new Error("Could not load accounts.");
  const accounts = await response.json();
  selection = null;
  clearPreview();
  signIn.hidden = true;
  accountSection.hidden = false;
  details.hidden = true;
  account.replaceChildren(new Option("Choose an account", ""));
  account.disabled = accounts.length === 0;
  statusLine.textContent = accounts.length ? "" : "No mail accounts are registered.";
  for (const summary of accounts) {
    account.add(new Option(`${summary.display_name} · ${summary.id}`, summary.id));
  }
}

signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = credential.value.trim();
  credential.value = "";
  signInButton.disabled = true;
  try {
    const response = await fetch("/session", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    });
    if (response.status === 401) {
      showSignIn("The account credential is invalid.");
      return;
    }
    if (!response.ok) throw new Error("Could not sign in.");
    await loadAccounts();
    if (!account.disabled) account.focus();
  } catch {
    showSignIn("Could not sign in. Try again.");
  } finally {
    signInButton.disabled = false;
  }
});

account.addEventListener("change", async () => {
  const selected = account.value;
  const requested = { id: selected };
  selection = requested;
  imapSettings.select(null);
  clearPreview();
  details.hidden = true;
  statusLine.textContent = "";
  if (!selected) return;

  try {
    const response = await fetch(`/v1/accounts/${encodeURIComponent(selected)}`);
    if (selection !== requested) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (!response.ok) throw new Error("Could not load this account.");
    const summary = await response.json();
    if (selection !== requested) return;
    displayName.textContent = summary.display_name;
    accountId.textContent = summary.id;
    details.hidden = false;
    imapSettings.select(summary.id);
    preview.hidden = false;
    recoverMoves.hidden = !sessionStorage.getItem(operationStorageKey(selected));
  } catch {
    if (selection === requested) statusLine.textContent = "Could not load this account.";
  }
});

previewButton.addEventListener("click", async () => {
  if (!selection?.id) return;
  const selected = selection.id;
  const controller = new AbortController();
  pendingPreview = controller;
  previewButton.disabled = true;
  previewStatus.textContent = "Running read-only preview…";
  resetApproval();
  previewResults.hidden = true;
  previewRows.replaceChildren();
  try {
    const response = await fetch(`/v1/accounts/${encodeURIComponent(selected)}/sorting-preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: controller.signal,
    });
    if (pendingPreview !== controller) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    const result = await response.json();
    if (pendingPreview !== controller) return;
    if (!response.ok) {
      previewStatus.textContent = result.error || "Could not run the sorting preview.";
      return;
    }
    if (result.account_id !== selected) throw new Error("Unexpected preview account.");
    latestPreview = result;
    reviewMoves.hidden = !result.decisions.some((decision) => decision.proposal_id);
    const { examined, proposed, skipped } = result.counts;
    const summary = examined
      ? `${examined} examined · ${proposed} proposed · ${skipped} skipped.`
      : "No unread messages found in the preview.";
    previewStatus.textContent = summary + (result.limit_reached ? " A preview limit was reached." : "");
    for (const decision of result.decisions) {
      const row = previewRows.insertRow();
      const confidence = decision.confidence === null ? "Unavailable" : `${Math.round(decision.confidence * 100)}%`;
      for (const value of [
        decision.source_folder, decision.uidvalidity, decision.uid,
        decision.destination ? `Move to ${decision.destination}` : "Skip",
        confidence, reasons[decision.reason] || decision.reason,
      ]) {
        row.insertCell().textContent = value;
      }
      const approvalCell = row.insertCell();
      if (decision.proposal_id) {
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.value = decision.proposal_id;
        checkbox.setAttribute("aria-label", `Select UID ${decision.uid} from ${decision.source_folder} to ${decision.destination}`);
        checkbox.addEventListener("change", updateReviewButton);
        approvalCell.append(checkbox);
      }
    }
    previewResults.hidden = result.decisions.length === 0;
  } catch {
    if (pendingPreview === controller) previewStatus.textContent = "Could not run the sorting preview.";
  } finally {
    if (pendingPreview === controller) {
      pendingPreview = null;
      previewButton.disabled = false;
    }
  }
});

function operationStorageKey(id) {
  return `ish-move-operation:${id}`;
}

function resetApproval() {
  latestPreview = null;
  confirmation = null;
  if (confirmMoves.open) confirmMoves.close();
  reviewMoves.hidden = true;
  reviewMoves.disabled = true;
}

function updateReviewButton() {
  reviewMoves.disabled = !latestPreview || !previewRows.querySelector("input:checked");
}

function describeMove(item) {
  return `${item.source_folder} UID ${item.uid} → ${item.destination}`;
}

reviewMoves.addEventListener("click", () => {
  if (!latestPreview || !selection) return;
  const ids = Array.from(previewRows.querySelectorAll("input:checked"), (box) => box.value);
  const items = latestPreview.decisions.filter((item) => ids.includes(item.proposal_id));
  if (!items.length) return;
  confirmation = { selection, previewId: latestPreview.preview_id, ids };
  confirmCount.textContent = `Move ${items.length} selected message(s) in ${displayName.textContent}?`;
  confirmList.replaceChildren();
  for (const item of items) {
    const row = document.createElement("li");
    row.textContent = describeMove(item);
    confirmList.append(row);
  }
  confirmMoves.showModal();
});

cancelMoves.addEventListener("click", () => confirmMoves.close());

function renderOperation(result) {
  const label = {
    applied: "Moved", stale: "Stale", unsupported: "Unsupported",
    outcome_unknown: "Outcome unknown", not_attempted: "Not attempted",
    pending: "Pending", sending: "Waiting for acknowledgment",
    acknowledged: "Move acknowledged; checking flags",
    flags_unverified: "Move acknowledged; flags unverified",
  };
  moveStatus.textContent = result.status === "running"
    ? "Move operation is still in progress."
    : "Move operation finished. Check each outcome below.";
  if (result.items.some((item) => item.reason === "dry_run_enabled")) {
    moveStatus.textContent += " Dry-run mode blocked the remaining moves.";
  }
  if (result.items.some((item) => item.status === "outcome_unknown")) {
    moveStatus.textContent += " Verify unknown outcomes in your mailbox before taking further action.";
  }
  if (result.items.some((item) => item.status === "flags_unverified")) {
    moveStatus.textContent += " Check the flags on the acknowledged destination message.";
  }
  moveResults.replaceChildren();
  for (const item of result.items) {
    const row = document.createElement("li");
    const reason = item.reason ? ` (${item.reason.replaceAll("_", " ")})` : "";
    row.textContent = `${describeMove(item)} — ${label[item.status]}${reason}`;
    moveResults.append(row);
  }
}

async function submitMoves() {
  const request = confirmation;
  if (!request || request.selection !== selection) return;
  confirmation = null;
  confirmMoves.close();
  const id = request.selection.id;
  const storageKey = operationStorageKey(id);
  const previous = sessionStorage.getItem(storageKey);
  const key = crypto.randomUUID();
  sessionStorage.setItem(storageKey, key);
  for (const box of previewRows.querySelectorAll("input")) box.disabled = true;
  resetApproval();
  previewButton.disabled = true;
  recoverMoves.hidden = false;
  recoverMoves.disabled = true;
  moveStatus.textContent = "Applying selected moves…";
  moveResults.replaceChildren();
  try {
    const response = await fetch(
      `/v1/accounts/${encodeURIComponent(id)}/previews/${encodeURIComponent(request.previewId)}/apply`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true, proposal_ids: request.ids, idempotency_key: key }),
      },
    );
    const result = await response.json();
    if (!response.ok && response.status < 500 && sessionStorage.getItem(storageKey) === key) {
      if (previous) sessionStorage.setItem(storageKey, previous);
      else sessionStorage.removeItem(storageKey);
    }
    if (selection !== request.selection) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (response.ok) renderOperation(result);
    else moveStatus.textContent = result.error || "Could not apply the moves. Check move status.";
  } catch {
    if (selection === request.selection) {
      moveStatus.textContent = "The response was interrupted. Check move status before trying again.";
    }
  } finally {
    if (selection === request.selection) {
      recoverMoves.disabled = false;
      recoverMoves.hidden = !sessionStorage.getItem(storageKey);
      previewButton.disabled = false;
    }
  }
}

applyMoves.addEventListener("click", submitMoves);

recoverMoves.addEventListener("click", async () => {
  const requested = selection;
  if (!requested) return;
  const key = sessionStorage.getItem(operationStorageKey(requested.id));
  if (!key) return;
  recoverMoves.disabled = true;
  try {
    const response = await fetch(
      `/v1/accounts/${encodeURIComponent(requested.id)}/operations/${encodeURIComponent(key)}`,
    );
    if (selection !== requested) return;
    if (response.status === 401) {
      showSignIn("Your session expired. Sign in again.");
      return;
    }
    if (response.status === 404) {
      moveStatus.textContent = "The server has no record of that operation.";
      moveResults.replaceChildren();
      return;
    }
    if (!response.ok) throw new Error("Status unavailable.");
    const result = await response.json();
    if (selection === requested) renderOperation(result);
  } catch {
    if (selection === requested) moveStatus.textContent = "Could not check move status.";
  } finally {
    if (selection === requested) recoverMoves.disabled = false;
  }
});

signOut.addEventListener("click", async () => {
  signOut.disabled = true;
  try {
    const response = await fetch("/session", { method: "DELETE" });
    if (!response.ok) throw new Error("Could not sign out.");
    showSignIn("Signed out.");
  } catch {
    statusLine.textContent = "Could not sign out. Try again.";
  } finally {
    signOut.disabled = false;
  }
});

loadAccounts().catch(() => showSignIn("Could not load accounts. Try signing in."));
