import { accountApi } from "./account-api.js";
import { createImapSettings } from "./imap-settings.js";
import { createSortingReview } from "./sorting-review.js";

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
let selection = null;

function onSessionExpired() {
  showSignIn("Your session expired. Sign in again.");
}

const sortingReview = createSortingReview({ onSessionExpired });
const imapSettings = createImapSettings({
  onSessionExpired,
  onSave: sortingReview.settingsChanged,
  onVisibilityChanged: sortingReview.setSettingsOpen,
});

function showSignIn(message = "") {
  selection = null;
  sortingReview.select(null);
  imapSettings.select(null);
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
  const response = await accountApi.listAccounts();
  if (response.status === 401) {
    showSignIn();
    return;
  }
  if (!response.ok) throw new Error("Could not load accounts.");
  const accounts = await response.json();
  selection = null;
  sortingReview.select(null);
  signIn.hidden = true;
  accountSection.hidden = false;
  details.hidden = true;
  account.replaceChildren(new Option("Choose an account", ""));
  account.disabled = accounts.length === 0;
  statusLine.textContent = accounts.length ? "" : "No mail accounts are registered.";
  const names = new Map();
  for (const { display_name: name } of accounts) names.set(name, (names.get(name) || 0) + 1);
  for (const summary of accounts) {
    const label = names.get(summary.display_name) > 1
      ? `${summary.display_name} · ${summary.id}`
      : summary.display_name;
    account.add(new Option(label, summary.id));
  }
}

signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = credential.value.trim();
  credential.value = "";
  signInButton.disabled = true;
  try {
    const response = await accountApi.signIn(token);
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
  sortingReview.select(null);
  imapSettings.select(null);
  details.hidden = true;
  statusLine.textContent = "";
  if (!selected) return;

  try {
    const response = await accountApi.getAccount(selected);
    if (selection !== requested) return;
    if (response.status === 401) {
      onSessionExpired();
      return;
    }
    if (!response.ok) throw new Error("Could not load this account.");
    const summary = await response.json();
    if (selection !== requested) return;
    displayName.textContent = summary.display_name;
    accountId.textContent = summary.id;
    details.hidden = false;
    imapSettings.select(summary.id);
    sortingReview.select(summary);
  } catch {
    if (selection === requested) statusLine.textContent = "Could not load this account.";
  }
});

signOut.addEventListener("click", async () => {
  signOut.disabled = true;
  try {
    const response = await accountApi.signOut();
    if (!response.ok) throw new Error("Could not sign out.");
    showSignIn("Signed out.");
  } catch {
    statusLine.textContent = "Could not sign out. Try again.";
  } finally {
    signOut.disabled = false;
  }
});

loadAccounts().catch(() => showSignIn("Could not load accounts. Try signing in."));
