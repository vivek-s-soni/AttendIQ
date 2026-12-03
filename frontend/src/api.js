export function getToken() {
  return localStorage.getItem("attendiq_token");
}

export function setToken(token) {
  localStorage.setItem("attendiq_token", token);
}

export function clearToken() {
  localStorage.removeItem("attendiq_token");
}

export async function apiRequest(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };

  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(path, { ...options, headers });
  if (res.status === 204) return null;

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export async function downloadAttendanceCsv(dateFilter) {
  const token = getToken();
  const query = dateFilter ? `?date=${encodeURIComponent(dateFilter)}` : "";
  const res = await fetch(`/attendance/export${query}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to export CSV");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `attendance${dateFilter ? `-${dateFilter}` : ""}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}
