// Обёртка над REST API: ошибки FastAPI (detail) превращаются в понятный текст
async function call(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return body;
}

const post = (path, body) =>
  call(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  health: () => call("/health"),
  search: (body) => post("/search", body),
  ask: (body) => post("/ask", body),
  documents: () => call("/documents"),
  deleteDocument: (id) => call(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  upload(file) {
    const form = new FormData();
    form.append("file", file);
    return call("/documents", { method: "POST", body: form });
  },
};

export const sessionId = localStorage.sessionId || (localStorage.sessionId = crypto.randomUUID());
