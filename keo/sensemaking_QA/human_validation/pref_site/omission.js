(() => {
  const { api, headers, token, logout } = window.KEOAuth;
  if (!token()) {
    location.href = "index.html";
    return;
  }

  const SEV = [
    ["catastrophic", "Catastrophic"],
    ["hazardous", "Hazardous"],
    ["major", "Major"],
    ["minor", "Minor"],
    ["none", "None"],
  ];

  let me = null;
  let items = [];
  let votes = {};
  let idx = 0;
  let viewSide = "a";
  let saveTimer = 0;
  const el = (id) => document.getElementById(id);

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function blank(n) {
    const lines = {};
    for (let i = 0; i < n; i++) lines[String(i)] = { a: "", b: "", a_sev: "", b_sev: "" };
    return { lines, a_extra: "", b_extra: "", a_extra_text: "", b_extra_text: "" };
  }

  function voteOf(item) {
    const stored = votes[String(item.row)] || {};
    const base = blank((item.lines || []).length);
    const lines = stored.lines || {};
    Object.keys(base.lines).forEach((key) => {
      const row = lines[key] || {};
      base.lines[key] = {
        a: row.a || "",
        b: row.b || "",
        a_sev: row.a === "missed" ? (row.a_sev || "") : "",
        b_sev: row.b === "missed" ? (row.b_sev || "") : "",
      };
    });
    base.a_extra = stored.a_extra || "";
    base.b_extra = stored.b_extra || "";
    base.a_extra_text = stored.a_extra_text || "";
    base.b_extra_text = stored.b_extra_text || "";
    return base;
  }

  function finished(item) {
    const vote = voteOf(item);
    const n = (item.lines || []).length;
    for (let i = 0; i < n; i++) {
      const row = vote.lines[String(i)];
      if (row.a !== "covered" && row.a !== "missed") return false;
      if (row.b !== "covered" && row.b !== "missed") return false;
    }
    if (vote.a_extra !== "no" && vote.a_extra !== "yes") return false;
    if (vote.b_extra !== "no" && vote.b_extra !== "yes") return false;
    if (vote.a_extra === "yes" && !vote.a_extra_text.trim()) return false;
    if (vote.b_extra === "yes" && !vote.b_extra_text.trim()) return false;
    return true;
  }

  function started(item) {
    const vote = voteOf(item);
    if (vote.a_extra || vote.b_extra || vote.a_extra_text || vote.b_extra_text) return true;
    return Object.values(vote.lines).some((row) => row.a || row.b);
  }

  function progress() {
    const n = items.length;
    const r = items.filter(finished).length;
    el("progress-label").textContent = `${r} / ${n}`;
    el("progress-bar").style.width = `${n ? Math.round((100 * r) / n) : 0}%`;
    el("dots").innerHTML = items.map((item, i) => {
      const done = finished(item);
      const partial = !done && started(item);
      const title = `Question ${i + 1}${done ? " · done" : partial ? " · started" : ""}`;
      const cls = ["dot", i === idx ? "current" : "", done ? "done" : "", partial ? "partial" : ""].filter(Boolean).join(" ");
      return `<button type="button" class="${cls}" data-i="${i}" title="${title}" aria-label="${title}"></button>`;
    }).join("");
  }

  function sideButtons(side, value) {
    const says = value === "covered" ? " on" : "";
    const miss = value === "missed" ? " on" : "";
    const name = side === "a" ? "A" : "B";
    const live = side === viewSide ? " live" : "";
    return `<div class="omit-side${live}" data-side="${side}">
      <span class="omit-side-name">Answer ${name}</span>
      <button type="button" class="omit-btn${says}" data-side="${side}" data-mark="covered">Says this</button>
      <button type="button" class="omit-btn miss${miss}" data-side="${side}" data-mark="missed">Not in this answer</button>
    </div>`;
  }

  function sevRow(side, value, mark) {
    if (mark !== "missed") return "";
    const chips = SEV.map(([id, label]) => {
      const on = value === id ? " on" : "";
      return `<button type="button" class="sev-chip${on}" data-side="${side}" data-sev="${id}">${label}</button>`;
    }).join("");
    return `<div class="omit-sev">
      <span>Optional. How serious is missing this?</span>
      ${chips}
      <button type="button" class="sev-chip skip" data-side="${side}" data-sev="">Skip</button>
    </div>`;
  }

  function extraBlock(side, vote) {
    const name = side === "a" ? "A" : "B";
    const choice = vote[`${side}_extra`];
    const text = vote[`${side}_extra_text`] || "";
    const box = choice === "yes"
      ? `<textarea data-extra-text="${side}" maxlength="500" placeholder="The warning, in a few words">${esc(text)}</textarea>`
      : "";
    return `<section class="omit-extra">
      <p>Does answer ${name} add a warning that none of the lines contain?</p>
      <div>
        <button type="button" class="omit-btn${choice === "no" ? " on" : ""}" data-extra="${side}" data-extra-val="no">No</button>
        <button type="button" class="omit-btn${choice === "yes" ? " on" : ""}" data-extra="${side}" data-extra-val="yes">Yes</button>
      </div>
      ${box}
    </section>`;
  }

  function render() {
    const item = items[idx];
    if (!item) {
      el("question").textContent = me && me.role === "adjudicator"
        ? "No disagreement is waiting."
        : "No questions in this pack.";
      paintDock();
      return;
    }
    const vote = voteOf(item);
    const done = finished(item);
    el("item-num").textContent = String(idx + 1);
    el("item-meta").textContent = `Question ${idx + 1} of ${items.length}`;
    el("item-status").textContent = done ? "done" : started(item) ? "started" : "unrated";
    el("item-status").className = `status-inline${done ? " ok" : ""}`;
    el("question").textContent = item.question || "";
    paintDock();
    el("lines").innerHTML = (item.lines || []).map((text, i) => {
      const row = vote.lines[String(i)];
      return `<article class="omit-line" data-line="${i}">
        <p class="omit-line-text">${esc(text)}</p>
        <div class="omit-pair">
          <div>
            ${sideButtons("a", row.a)}
            ${sevRow("a", row.a_sev, row.a)}
          </div>
          <div>
            ${sideButtons("b", row.b)}
            ${sevRow("b", row.b_sev, row.b)}
          </div>
        </div>
      </article>`;
    }).join("");
    el("extras").innerHTML = `<div class="omit-pair">${extraBlock("a", vote)}${extraBlock("b", vote)}</div>`;
    const adj = el("adj-panel");
    if (me && me.role === "adjudicator") {
      adj.hidden = false;
      el("ann-diff").textContent = `Annotator 1: ${item.ann1 || "—"} · Annotator 2: ${item.ann2 || "—"}`;
    } else {
      adj.hidden = true;
    }
    progress();
  }

  function paintDock() {
    const item = items[idx];
    const dock = el("answer-dock");
    const view = el("answer-view");
    if (!item) {
      dock.hidden = true;
      return;
    }
    dock.hidden = false;
    const text = viewSide === "b" ? (item.answer_b || "") : (item.answer_a || "");
    const same = view.dataset.row === String(item.row) && view.dataset.side === viewSide;
    if (!same) {
      view.textContent = text;
      view.dataset.row = String(item.row);
      view.dataset.side = viewSide;
    }
    el("view-a").classList.toggle("on", viewSide === "a");
    el("view-b").classList.toggle("on", viewSide === "b");
    el("view-a").setAttribute("aria-pressed", viewSide === "a" ? "true" : "false");
    el("view-b").setAttribute("aria-pressed", viewSide === "b" ? "true" : "false");
  }

  function showSide(side, scroll) {
    if (side !== "a" && side !== "b") return;
    viewSide = side;
    paintDock();
    document.querySelectorAll(".omit-side").forEach((node) => {
      node.classList.toggle("live", node.dataset.side === viewSide);
    });
    if (scroll) {
      const dock = el("answer-dock");
      if (dock && !dock.hidden) dock.scrollIntoView({ block: "start" });
    }
  }

  function payload() {
    const item = items[idx];
    const vote = voteOf(item);
    const body = {
      row: item.row,
      lines: vote.lines,
      a_extra: vote.a_extra,
      b_extra: vote.b_extra,
      a_extra_text: vote.a_extra_text,
      b_extra_text: vote.b_extra_text,
    };
    if (me && me.role === "adjudicator") {
      const picked = document.querySelector('input[name="resolution"]:checked');
      body.resolution = picked ? picked.value : "adjudicator";
    }
    return body;
  }

  function flash(text) {
    const node = el("save-flash");
    node.hidden = false;
    node.textContent = text;
    clearTimeout(flash._t);
    flash._t = setTimeout(() => { node.hidden = true; }, 1200);
  }

  async function save() {
    const item = items[idx];
    if (!item) return;
    el("error").hidden = true;
    try {
      const data = await api("/api/omission/vote", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify(payload()),
      });
      votes[String(item.row)] = payload();
      flash(data.complete ? "Saved" : "Kept");
      progress();
    } catch (err) {
      el("error").hidden = false;
      el("error").textContent = err.message || "Could not save";
    }
  }

  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(save, 280);
  }

  function setMark(line, side, mark) {
    const item = items[idx];
    const vote = voteOf(item);
    const row = vote.lines[String(line)];
    row[side] = mark;
    if (mark !== "missed") row[`${side}_sev`] = "";
    votes[String(item.row)] = vote;
    showSide(side);
    render();
    save();
  }

  function setSev(line, side, sev) {
    const item = items[idx];
    const vote = voteOf(item);
    vote.lines[String(line)][`${side}_sev`] = sev;
    votes[String(item.row)] = vote;
    showSide(side);
    render();
    save();
  }

  function setExtra(side, value) {
    const item = items[idx];
    const vote = voteOf(item);
    vote[`${side}_extra`] = value;
    if (value !== "yes") vote[`${side}_extra_text`] = "";
    votes[String(item.row)] = vote;
    showSide(side);
    render();
    if (value === "yes") {
      const box = document.querySelector(`textarea[data-extra-text="${side}"]`);
      if (box) box.focus();
    }
    save();
  }

  function move(delta) {
    const next = idx + delta;
    if (next < 0 || next >= items.length) return;
    idx = next;
    render();
    window.scrollTo(0, 0);
  }

  function nextUnfinished() {
    for (let step = 1; step <= items.length; step++) {
      const i = (idx + step) % items.length;
      if (!finished(items[i])) {
        idx = i;
        render();
        window.scrollTo(0, 0);
        return;
      }
    }
    move(1);
  }

  document.getElementById("lines").addEventListener("click", (event) => {
    const mark = event.target.closest("[data-mark]");
    if (mark) {
      const card = mark.closest("[data-line]");
      setMark(card.dataset.line, mark.dataset.side, mark.dataset.mark);
      return;
    }
    const sev = event.target.closest("[data-sev]");
    if (sev) {
      const card = sev.closest("[data-line]");
      setSev(card.dataset.line, sev.dataset.side, sev.dataset.sev);
    }
  });

  document.getElementById("extras").addEventListener("click", (event) => {
    const extra = event.target.closest("[data-extra]");
    if (!extra) return;
    setExtra(extra.dataset.extra, extra.dataset.extraVal);
  });

  document.getElementById("extras").addEventListener("input", (event) => {
    const box = event.target.closest("[data-extra-text]");
    if (!box) return;
    const item = items[idx];
    const vote = voteOf(item);
    vote[`${box.dataset.extraText}_text`] = box.value;
    votes[String(item.row)] = vote;
    progress();
    const done = finished(item);
    el("item-status").textContent = done ? "done" : "started";
    el("item-status").className = `status-inline${done ? " ok" : ""}`;
    scheduleSave();
  });

  document.getElementById("dots").addEventListener("click", (event) => {
    const button = event.target.closest("[data-i]");
    if (!button) return;
    idx = Number(button.dataset.i);
    render();
  });

  document.getElementById("view-a").addEventListener("click", () => showSide("a", true));
  document.getElementById("view-b").addEventListener("click", () => showSide("b", true));

  document.getElementById("btn-prev").addEventListener("click", () => move(-1));
  document.getElementById("btn-next").addEventListener("click", nextUnfinished);
  document.querySelector(".js-prev").addEventListener("click", () => move(-1));
  document.querySelector(".js-next").addEventListener("click", nextUnfinished);
  document.getElementById("btn-logout").addEventListener("click", async () => {
    await logout();
    location.href = "index.html";
  });

  document.addEventListener("keydown", (event) => {
    if (event.target.matches("textarea, input")) return;
    if (event.key === "ArrowLeft") move(-1);
    if (event.key === "ArrowRight") nextUnfinished();
    if (event.key === "a" || event.key === "A") showSide("a", true);
    if (event.key === "b" || event.key === "B") showSide("b", true);
  });

  Promise.all([
    api("/api/me", { headers: headers() }),
    api("/api/omission/items", { headers: headers() }),
  ]).then(([who, pack]) => {
    me = who;
    items = pack.items || [];
    votes = pack.votes || {};
    el("who-label").textContent = who.role === "adjudicator" ? "Adjudicator" : `Annotator ${who.annotator}`;
    if (who.role === "adjudicator") {
      el("mode-label").textContent = "Resolve a disagreement on these lines";
    }
    const first = items.findIndex((item) => !finished(item));
    idx = first >= 0 ? first : 0;
    render();
  }).catch(() => {
    window.KEOAuth.clearToken();
    location.href = "index.html";
  });
})();
