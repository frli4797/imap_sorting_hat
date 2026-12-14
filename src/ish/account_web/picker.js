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
let selection = null;
let pendingPreview = null;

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
}

function showSignIn(message = "") {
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
    preview.hidden = false;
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
