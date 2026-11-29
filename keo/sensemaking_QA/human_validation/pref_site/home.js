(() => {
  const title = document.getElementById("home-title");
  const lede = document.getElementById("home-lede");
  const next = document.getElementById("home-next");

  function rated(data, who) {
    const row = (((data || {}).summary || {}).by_annotator || {})[who] || {};
    return row.n_rated || 0;
  }

  Promise.all([
    fetch("/api/labels").then((r) => r.json()),
    fetch("/api/severity/labels").then((r) => r.json()),
    fetch("/api/e4b/labels").then((r) => r.json()),
  ]).then(([prefs, sev, e4b]) => {
    const sevMax = (sev.summary && sev.summary.n_items) || 100;
    const e4bMax = (e4b.summary && e4b.summary.n_items) || 17;
    const pairs = [1, 2].map((who) => rated(prefs, String(who)));
    const sevs = [1, 2].map((who) => rated(sev, String(who)));
    const e4bs = [1, 2].map((who) => rated(e4b, String(who)));

    document.getElementById("tag-pairs").textContent =
      pairs.every((n) => n >= 40) ? "Done" : "Open";
    document.getElementById("blurb-pairs").textContent =
      `Annotator 1 ${pairs[0]}/40 · Annotator 2 ${pairs[1]}/40.`;

    const sevCard = document.getElementById("tag-sev").closest(".feature");
    const sevDone = sevs.every((n) => n >= sevMax);
    sevCard.classList.toggle("done", sevDone);
    sevCard.classList.toggle("now", !sevDone);
    document.getElementById("tag-sev").textContent = sevDone ? "Done" : "Open";
    document.getElementById("blurb-sev").textContent =
      `Annotator 1 ${sevs[0]}/${sevMax} · Annotator 2 ${sevs[1]}/${sevMax}. No prior class is shown.`;

    const e4bCard = document.getElementById("tag-e4b").closest(".feature");
    const e4bDone = e4bs.every((n) => n >= e4bMax);
    e4bCard.classList.toggle("done", e4bDone);
    e4bCard.classList.toggle("now", !e4bDone);
    document.getElementById("tag-e4b").textContent = e4bDone ? "Done" : "Open";
    document.getElementById("blurb-e4b").textContent =
      `Annotator 1 ${e4bs[0]}/${e4bMax} · Annotator 2 ${e4bs[1]}/${e4bMax}.`;

    const open = [];
    if (!sevDone) open.push("severity");
    if (!e4bDone) open.push("the E4B pairs");
    title.textContent = open.length
      ? "Annotator 2 still has open packs"
      : "Both raters are caught up";
    lede.textContent = open.length
      ? `Still open: ${open.join(" and ")}. Sign in and you will land on the first unfinished pack. Do not open a scoring key.`
      : "Pairs, severity, and the E4B disagreements are filled for both primary raters.";
    next.textContent = open.length
      ? "Annotator 2 continues with the first open pack."
      : "Open Status to review the three packs.";
  }).catch(() => {
    lede.textContent = "Could not read the vote files. The packs are still linked above.";
  });
})();
