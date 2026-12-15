(() => {
  const { api, headers, token, logout } = window.KEOAuth;
  if (!token()) {
    location.href = "index.html";
    return;
  }

  const TASKS = [
    {
      title: "Claims",
      href: "sourcecheck.html",
      api: "/api/source/labels",
      blurb: "Is the claim stated, contradicted, or absent? No model label is shown.",
    },
    {
      title: "Omissions",
      href: "omission.html",
      api: "/api/omission/labels",
      fallback: 20,
      blurb: "Same record lines for both raters. Say whether each answer includes the line.",
    },
    {
      title: "Answer pairs",
      href: "rate.html",
      api: "/api/labels",
      fallback: 40,
      blurb: "Blind preference between two answers.",
    },
    {
      title: "E4B disagreements",
      href: "e4b.html",
      api: "/api/e4b/labels",
      fallback: 17,
      blurb: "Seventeen pairs where the two judges preferred opposite arms.",
    },
    {
      title: "Severity",
      href: "severity.html",
      api: "/api/severity/labels",
      fallback: 100,
      blurb: "One class per triple. No prior class is shown.",
    },
  ];

  function nRated(data, who) {
    return ((((data || {}).summary || {}).by_annotator || {})[who] || {}).n_rated || 0;
  }

  function nItems(data, fallback) {
    const n = (data.summary && data.summary.n_items) || 0;
    return n || fallback || 0;
  }

  function nOpen(data) {
    const open = (((data || {}).summary || {}).consensus || {}).n_open || 0;
    const mismatches = (data.summary || {}).disagreements;
    // One pack reports every unfinished row as open. A disagreement is a row both raters marked differently.
    if (typeof mismatches === "number" && mismatches < open) return mismatches;
    return open;
  }

  function pct(n, max) {
    if (!max) return 0;
    return Math.min(100, Math.round((100 * n) / max));
  }

  function bar(n, max) {
    return `<div class="mini-bar"><span style="width:${pct(n, max)}%"></span></div>`;
  }

  function row(label, n, max, you) {
    return `<div class="who-line${you ? " you" : ""}"><span>${label}</span><span>${n} / ${max}</span></div>${bar(n, max)}`;
  }

  document.getElementById("btn-logout").addEventListener("click", async () => {
    await logout();
    location.href = "index.html";
  });

  Promise.all([
    api("/api/me", { headers: headers() }),
    ...TASKS.map((task) => fetch(task.api).then((r) => r.json())),
  ])
    .then(([me, ...packs]) => {
      const who = String(me.annotator || "");
      const adjudicator = who === "3" || me.role === "adjudicator";
      const name = adjudicator ? "Adjudicator" : `Annotator ${who}`;
      document.getElementById("who-label").textContent = name;

      let a1 = 0;
      let a2 = 0;
      let total = 0;
      let yours = 0;
      let open = 0;
      const cards = packs.map((data, i) => {
        const task = TASKS[i];
        const max = nItems(data, task.fallback);
        const n1 = nRated(data, "1");
        const n2 = nRated(data, "2");
        const n3 = nRated(data, "3");
        const left = nOpen(data);
        a1 += n1;
        a2 += n2;
        total += max;
        open += left;
        const mine = adjudicator ? n3 : nRated(data, who);
        if (!adjudicator) yours += mine;
        const youDone = !adjudicator && max > 0 && mine >= max;
        const bothDone = max > 0 && n1 >= max && n2 >= max;
        const yourTurn = adjudicator ? left > 0 : !youDone;
        const tag = bothDone ? "Done" : "Open";
        const action = yourTurn ? "Continue" : "Review";
        const youLabel = adjudicator ? "Adjudicator (you)" : `${name} (you)`;
        const lines = [
          row("Annotator 1", n1, max, who === "1"),
          row("Annotator 2", n2, max, who === "2"),
        ];
        if (adjudicator) lines.push(row(youLabel, n3, Math.max(left, n3), true));
        return `<article class="task-card${yourTurn ? " now" : " done"}">
          <div class="task-head">
            <h2>${task.title} <span class="tag">${tag}</span></h2>
            <a href="${task.href}">${action} →</a>
          </div>
          <p class="blurb">${task.blurb}</p>
          ${lines.join("")}
          <p class="sub">${left} open disagreement${left === 1 ? "" : "s"}</p>
        </article>`;
      });

      const both = a1 + a2;
      const bothMax = total * 2;
      document.getElementById("both-big").innerHTML = `${both} <span>/ ${bothMax}</span>`;
      document.getElementById("a1-bar").style.width = `${pct(a1, total)}%`;
      document.getElementById("a2-bar").style.width = `${pct(a2, total)}%`;
      document.getElementById("a1-sub").textContent = `Annotator 1 · ${a1} / ${total}`;
      document.getElementById("a2-sub").textContent = `Annotator 2 · ${a2} / ${total}`;

      const hello = document.getElementById("hello");
      const lede = document.getElementById("lede");
      if (adjudicator) {
        document.getElementById("you-title").textContent = "Open disagreements";
        document.getElementById("you-big").innerHTML = `${open} <span>waiting</span>`;
        document.getElementById("you-bar").style.width = "0%";
        document.getElementById("you-sub").textContent =
          open
            ? "Both primaries voted and still disagree. Open Conflicts to resolve them."
            : "No disagreement is waiting on you.";
        hello.textContent = open ? `${open} disagreements are still open` : "No disagreements are waiting";
        lede.textContent = "Counts below are every pack, for both primary raters and you.";
      } else {
        const left = Math.max(total - yours, 0);
        document.getElementById("you-title").textContent = `${name} (you)`;
        document.getElementById("you-big").innerHTML = `${yours} <span>/ ${total}</span>`;
        document.getElementById("you-bar").style.width = `${pct(yours, total)}%`;
        document.getElementById("you-sub").textContent = left
          ? `${left} still unmarked across these packs.`
          : "You have marked every item in these packs.";
        hello.textContent = left ? `${left} items still need you` : "You are caught up";
        const other = who === "1" ? a2 : a1;
        const otherName = who === "1" ? "Annotator 2" : "Annotator 1";
        lede.textContent =
          other >= total
            ? `${otherName} has also marked every item.`
            : `${otherName} has marked ${other} of ${total}.`;
      }
      document.getElementById("board").innerHTML = cards.join("");
    })
    .catch(() => {
      window.KEOAuth.clearToken();
      location.href = "index.html";
    });
})();
