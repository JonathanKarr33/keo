async function nextPage(who, role) {
  if (role === "adjudicator" || who === "3") return "adjudicate.html";
  const [sev, e4b] = await Promise.all([
    fetch("/api/severity/labels").then((r) => r.json()),
    fetch("/api/e4b/labels").then((r) => r.json()),
  ]);
  const sevN = ((sev.summary || {}).by_annotator || {})[who] || {};
  const e4bN = ((e4b.summary || {}).by_annotator || {})[who] || {};
  const sevMax = (sev.summary && sev.summary.n_items) || 100;
  const e4bMax = (e4b.summary && e4b.summary.n_items) || 17;
  if ((sevN.n_rated || 0) < sevMax) return "severity.html";
  if ((e4bN.n_rated || 0) < e4bMax) return "e4b.html";
  return "status.html";
}

(() => {
  const { api, setToken, headers, token } = window.KEOAuth;
  const form = document.getElementById("login-form");
  const err = document.getElementById("login-error");

  if (token()) {
    api("/api/me", { headers: headers() })
      .then(async (me) => {
        location.href = await nextPage(me.annotator, me.role);
      })
      .catch(() => {
        window.KEOAuth.clearToken();
      });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    err.hidden = true;
    const btn = form.querySelector('button[type="submit"]');
    const who = (form.querySelector('input[name="annotator"]:checked') || {}).value || "1";
    const pw = document.getElementById("password").value;
    btn.disabled = true;
    btn.textContent = "Signing in…";
    try {
      const data = await api("/api/login", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify({ annotator: who, password: pw }),
      });
      setToken(data.token);
      location.href = await nextPage(who, data.role);
    } catch (ex) {
      err.textContent = ex.message || "Login failed";
      err.hidden = false;
      btn.disabled = false;
      btn.textContent = "Continue →";
    }
  });
})();
