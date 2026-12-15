(() => {
  const { api, headers, token, logout } = window.KEOAuth;
  if (!token()) {
    location.href = "index.html";
    return;
  }
  const LABELS = [
    ["stated", "The text says this"],
    ["contradicted", "The text says the opposite"],
    ["absent", "The text does not contain it"],
  ];
  let me = null;
  let items = [];
  let votes = {};
  let idx = 0;
  const el = (id) => document.getElementById(id);

  function current() { return items[idx] || null; }
  function voteOf(item) { return (votes[String(item.row)] || {}).label || ""; }
  function ratedCount() { return items.filter(voteOf).length; }

  function progress() {
    const n = items.length;
    const r = ratedCount();
    el("progress-label").textContent = `${r} / ${n}`;
    el("progress-bar").style.width = `${n ? Math.round((100 * r) / n) : 0}%`;
    const dots = el("dots");
    dots.innerHTML = items.map((item, i) => {
      const label = voteOf(item);
      const title = label ? `Claim ${item.row} · ${label}` : `Claim ${item.row} · unrated`;
      const cls = ["dot", i === idx ? "current" : "", label ? "done" : ""].filter(Boolean).join(" ");
      return `<button type="button" class="${cls}" data-i="${i}" title="${title}" aria-label="${title}"></button>`;
    }).join("");
  }

  function move(delta) {
    const next = idx + delta;
    if (next < 0 || next >= items.length) return;
    idx = next;
    render();
  }

  function render() {
    const item = current();
    el("error").hidden = true;
    if (!item) {
      el("claim").textContent = "No claims in this queue.";
      el("given").textContent = "";
      return;
    }
    const saved = votes[String(item.row)] || {};
    el("item-num").textContent = `${item.row} of ${items.length}`;
    const label = voteOf(item);
    el("item-meta").textContent = `Claim ${item.row} of ${items.length}`;
    el("item-status").textContent = label || "unrated";
    el("item-status").classList.toggle("rated", Boolean(label));
    el("btn-prev").disabled = idx === 0;
    el("btn-next").disabled = idx >= items.length - 1;
    document.querySelectorAll(".js-prev").forEach((btn) => { btn.disabled = idx === 0; });
    document.querySelectorAll(".js-next").forEach((btn) => { btn.disabled = idx >= items.length - 1; });
    el("question").textContent = item.question || "";
    el("claim").textContent = item.claim || "";
    el("given").textContent = (item.given_text || "").trim();
    el("given").scrollTop = 0;
    el("note").value = saved.note || "";
    const adj = me && me.role === "adjudicator";
    el("adj-panel").hidden = !adj;
    if (adj) {
      el("ann1").textContent = item.ann1 || "—";
      el("ann2").textContent = item.ann2 || "—";
    }
    el("grid").innerHTML = LABELS.map(([label, hint], i) => {
      const active = saved.label === label ? "active" : "";
      return `<button type="button" class="sev-btn ${active}" data-label="${label}">
        <kbd>${i + 1}</kbd><strong>${label}</strong><small>${hint}</small></button>`;
    }).join("");
    el("grid").querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => save(btn.dataset.label));
    });
    progress();
  }

  async function save(label) {
    const item = current();
    if (!item) return;
    const body = { row: item.row, label, note: el("note").value };
    if (me && me.role === "adjudicator") {
      const picked = document.querySelector('input[name="resolution"]:checked');
      body.resolution = picked ? picked.value : "adjudicator";
    }
    try {
      await api("/api/source/vote", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify(body),
      });
      votes[String(item.row)] = { label, note: el("note").value };
      el("save-flash").hidden = false;
      el("save-flash").textContent = "Saved";
      setTimeout(() => { el("save-flash").hidden = true; }, 700);
      if (idx < items.length - 1) idx += 1;
      render();
    } catch (ex) {
      el("error").hidden = false;
      el("error").textContent = ex.message || "Save failed";
    }
  }

  el("btn-prev").addEventListener("click", () => move(-1));
  el("btn-next").addEventListener("click", () => move(1));
  document.querySelectorAll(".js-prev").forEach((btn) => btn.addEventListener("click", () => move(-1)));
  document.querySelectorAll(".js-next").forEach((btn) => btn.addEventListener("click", () => move(1)));
  el("dots").addEventListener("click", (event) => {
    const hit = event.target.closest("button");
    if (!hit) return;
    idx = Number(hit.dataset.i);
    render();
  });
  el("btn-logout").addEventListener("click", async () => { await logout(); location.href = "index.html"; });
  document.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    if (e.key === "ArrowLeft") move(-1);
    else if (e.key === "ArrowRight") move(1);
    else if (e.key >= "1" && e.key <= "3") save(LABELS[Number(e.key) - 1][0]);
  });

  api("/api/me", { headers: headers() }).then((who) => {
    me = who;
    el("who-label").textContent = who.role === "adjudicator" ? "Adjudicator" : `Annotator ${who.annotator}`;
    if (who.role === "adjudicator") el("mode-label").textContent = "Disagreements only · pick the mark you will keep";
    return api("/api/source/items", { headers: headers() });
  }).then((data) => {
    items = data.items || [];
    votes = data.votes || {};
    const firstOpen = items.findIndex((item) => !voteOf(item));
    idx = firstOpen >= 0 ? firstOpen : 0;
    render();
  }).catch((ex) => {
    if (ex.status === 401) location.href = "index.html";
    else {
      el("error").hidden = false;
      el("error").textContent = ex.message || "Could not load the claims.";
    }
  });
})();
