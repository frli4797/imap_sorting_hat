const accountsPath = "/v1/accounts";

function accountPath(id) {
  return `${accountsPath}/${encodeURIComponent(id)}`;
}

function jsonRequest(method, payload, signal) {
  return {
    method,
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
}

/** Send same-origin requests. Views handle responses in their account context. */
export const accountApi = {
  signIn(token) {
    return fetch("/session", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    });
  },

  signOut() {
    return fetch("/session", { method: "DELETE" });
  },

  listAccounts() {
    return fetch(accountsPath);
  },

  getAccount(id) {
    return fetch(accountPath(id));
  },

  modelReport(id, signal) {
    return fetch(`${accountPath(id)}/training/report`, { signal });
  },
  training(id, payload, signal) {
    return fetch(`${accountPath(id)}/training`, payload ? jsonRequest("POST", payload, signal) : { signal });
  },

  preview(id, signal, after) {
    const query = new URLSearchParams({ include_review: "true" });
    if (after) query.set("after", after);
    return fetch(`${accountPath(id)}/sorting-preview?${query}`, jsonRequest("POST", {}, signal));
  },

  applyMoves(id, previewId, selection, key) {
    return fetch(`${accountPath(id)}/previews/${encodeURIComponent(previewId)}/apply`, jsonRequest("POST", {
      confirm: true,
      ...selection,
      idempotency_key: key,
    }));
  },

  operation(id, key) {
    return fetch(`${accountPath(id)}/operations/${encodeURIComponent(key)}`);
  },

  imap(id, path, method, payload, signal) {
    const options = payload ? jsonRequest(method, payload, signal) : { method, signal };
    return fetch(`${accountPath(id)}/imap${path}`, options);
  },
};
