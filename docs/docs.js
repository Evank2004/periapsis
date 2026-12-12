(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

  /* ---------- theme ---------- */
  const root = document.documentElement;
  const saved = localStorage.getItem("periapsis-theme");
  const prefersDark = matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = saved || (prefersDark ? "dark" : "light");
  const themeBtn = $("#themeBtn");
  function syncThemeIcon() {
    themeBtn.innerHTML = root.dataset.theme === "dark" ? '<i class="bi bi-sun"></i>' : '<i class="bi bi-moon-stars"></i>';
  }
  syncThemeIcon();
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("periapsis-theme", root.dataset.theme);
    syncThemeIcon();
    drawPlayground();
  });

  /* ---------- mobile menu ---------- */
  const sidebar = $("#sidebar");
  $("#menuBtn").addEventListener("click", () => sidebar.classList.toggle("open"));
  sidebar.addEventListener("click", (e) => { if (e.target.closest("a")) sidebar.classList.remove("open"); });

  /* ---------- code blocks ---------- */
  function highlight(src) {
    return esc(src).replace(
      /(#.*$)|("[^"\n]*"|'[^'\n]*')|\b(import|from|as|def|return|for|in|if|else|elif|True|False|None|with|lambda)\b|\b(\d+\.?\d*(?:e-?\d+)?)\b|\b([A-Za-z_][A-Za-z0-9_]*)(?=\()/gm,
      (m, c, s, k, n, f) =>
        c ? `<span class="tok-c">${c}</span>` :
          s ? `<span class="tok-s">${s}</span>` :
            k ? `<span class="tok-k">${k}</span>` :
              n ? `<span class="tok-n">${n}</span>` :
                f ? `<span class="tok-f">${f}</span>` : m
    );
  }
  function enhanceCode(scope = document) {
    $$("pre > code", scope).forEach((code) => {
      const pre = code.parentElement;
      if (pre.parentElement.classList.contains("codeblock")) return;
      const lang = (code.className.match(/language-(\w+)/) || [])[1] || "";
      const raw = code.textContent.replace(/^\n/, "").replace(/\s+$/, "");
      if (lang === "python" || lang === "py") code.innerHTML = highlight(raw);
      else code.textContent = raw;
      const wrap = document.createElement("div");
      wrap.className = "codeblock";
      pre.replaceWith(wrap);
      wrap.appendChild(pre);
      const btn = document.createElement("button");
      btn.className = "copy"; btn.type = "button"; btn.title = "Copy"; btn.innerHTML = '<i class="bi bi-clipboard"></i>';
      btn.addEventListener("click", () => {
        navigator.clipboard.writeText(raw).then(() => {
          btn.innerHTML = '<i class="bi bi-check2"></i>';
          setTimeout(() => (btn.innerHTML = '<i class="bi bi-clipboard"></i>'), 1400);
        });
      });
      wrap.appendChild(btn);
    });
  }

  /* ---------- parameter reference ---------- */
  const paramRoot = $("#param-reference");
  const paramIndex = {};
  PARAMETERS.forEach((p) => { [p.code, ...(p.variants || [])].forEach((c) => (paramIndex[c] = p.code)); });
  let activeGroup = "all";

  function paramCard(p) {
    const related = (p.related || [])
      .filter((r) => paramIndex[r])
      .map((r) => `<a href="#param-${paramIndex[r]}">${esc(r)}</a>`).join("");
    const variants = p.variants && p.variants.length
      ? `<div class="variants">Also: ${p.variants.map((v) => `<code>${esc(v)}</code>`).join("")}</div>` : "";
    const search = [p.code, ...(p.variants || []), p.name, p.symbol, p.summary].join(" ").toLowerCase();
    return `
      <article class="param" id="param-${esc(p.code)}" data-group="${p.group}" data-search="${esc(search)}">
        <header>
          <span class="pcode">${esc(p.code)}</span>
          <span class="pname">${esc(p.name)}</span>
          <span class="psym">${esc(p.symbol)}</span>
          <span class="unit">${esc(p.unit)}</span>
        </header>
        ${variants}
        <p class="summary">${esc(p.summary)}</p>
        <span class="lbl">What it does</span><p>${esc(p.does)}</p>
        ${p.prior ? `<span class="lbl">Choosing a prior</span><p>${esc(p.prior)}</p>` : ""}
        ${p.example ? `<pre><code class="language-python">${esc(p.example)}</code></pre>` : ""}
        ${related ? `<span class="lbl">See also</span><div class="rel">${related}</div>` : ""}
      </article>`;
  }

  function renderParams() {
    const chips = [`<button class="chip on" data-g="all">All</button>`]
      .concat(Object.entries(PARAM_GROUPS).map(([k, g]) => `<button class="chip" data-g="${k}">${esc(g.title)}</button>`)).join("");
    const groups = Object.entries(PARAM_GROUPS).map(([k, g]) => `
      <div class="pgroup" data-group="${k}">
        <h3>${esc(g.title)}</h3><p>${esc(g.blurb)}</p>
        ${PARAMETERS.filter((p) => p.group === k).map(paramCard).join("")}
      </div>`).join("");
    paramRoot.innerHTML = `
      <div class="pfilter">
        <input id="pfilterInput" type="search" placeholder="Filter parameters by name, symbol or keyword (e.g. period, K1, jitter)">
        <div class="chips">${chips}</div>
      </div>
      <div id="pgroups">${groups}</div>
      <p class="nohit" id="nohit">No parameters match that filter.</p>`;
    $$(".chip", paramRoot).forEach((c) => c.addEventListener("click", () => {
      activeGroup = c.dataset.g;
      $$(".chip", paramRoot).forEach((x) => x.classList.toggle("on", x === c));
      applyFilter();
    }));
    $("#pfilterInput").addEventListener("input", applyFilter);
  }
  function applyFilter() {
    const q = $("#pfilterInput").value.trim().toLowerCase();
    let any = false;
    $$(".pgroup", paramRoot).forEach((g) => {
      let shown = 0;
      $$(".param", g).forEach((card) => {
        const ok = (activeGroup === "all" || card.dataset.group === activeGroup) && (!q || card.dataset.search.includes(q));
        card.style.display = ok ? "" : "none";
        if (ok) shown++;
      });
      g.style.display = shown ? "" : "none";
      if (shown) any = true;
    });
    $("#nohit").style.display = any ? "none" : "block";
  }
  function goToParam(id) {
    const card = document.getElementById(id);
    if (!card || !card.classList.contains("param")) return false;
    if (card.style.display === "none") {
      activeGroup = "all"; $("#pfilterInput").value = "";
      $$(".chip", paramRoot).forEach((x) => x.classList.toggle("on", x.dataset.g === "all"));
      applyFilter();
    }
    card.scrollIntoView({ behavior: "smooth", block: "start" });
    card.classList.add("flash");
    setTimeout(() => card.classList.remove("flash"), 1800);
    return true;
  }
  renderParams();
  enhanceCode();

  /* ---------- heading anchors ---------- */
  $$(".content h2, .content h3").forEach((h) => {
    if (!h.id) h.id = slug(h.textContent);
    h.insertAdjacentHTML("beforeend", `<a class="anchor" href="#${h.id}" aria-label="Link to this section">#</a>`);
  });
  document.addEventListener("click", (e) => {
    const a = e.target.closest('a[href^="#param-"]');
    if (!a) return;
    if (goToParam(a.getAttribute("href").slice(1))) { e.preventDefault(); history.replaceState(null, "", a.getAttribute("href")); }
  });
  addEventListener("load", () => { if (location.hash.startsWith("#param-")) setTimeout(() => goToParam(location.hash.slice(1)), 150); });

  /* ---------- sidebar + toc scrollspy ---------- */
  const sections = $$(".content section[id]");
  const sideLinks = $$("#sidebar a");
  const tocBox = $("#toc");
  let currentSection = null;
  function buildToc(sec) {
    const hs = $$("h3", sec).filter((h) => h.id && !h.closest(".param"));
    tocBox.innerHTML = hs.length ? `<h6>On this page</h6>` + hs.map((h) => `<a href="#${h.id}">${esc(h.childNodes[0].textContent)}</a>`).join("") : "";
  }
  function spy() {
    const y = innerHeight * 0.3;
    let cur = sections[0];
    sections.forEach((s) => { if (s.getBoundingClientRect().top <= y) cur = s; });
    if (cur !== currentSection) {
      currentSection = cur;
      sideLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + cur.id));
      const act = $("#sidebar a.active"); if (act) act.scrollIntoView({ block: "nearest" });
      buildToc(cur);
    }
    const hs = $$("h3", cur).filter((h) => h.id && !h.closest(".param"));
    let curH = null;
    hs.forEach((h) => { if (h.getBoundingClientRect().top <= y) curH = h; });
    $$("#toc a").forEach((a) => a.classList.toggle("active", curH && a.getAttribute("href") === "#" + curH.id));
  }
  addEventListener("scroll", spy, { passive: true });
  addEventListener("resize", spy);
  spy();

  /* ---------- search ---------- */
  const input = $("#searchInput"), results = $("#searchResults");
  const index = [];
  sections.forEach((s) => {
    const h2 = $("h2", s);
    index.push({ title: h2.childNodes[0].textContent, hint: "Section", href: "#" + s.id, text: h2.textContent.toLowerCase() });
    $$("h3", s).filter((h) => !h.closest(".param")).forEach((h) => {
      index.push({ title: h.childNodes[0].textContent, hint: h2.childNodes[0].textContent, href: "#" + h.id, text: h.textContent.toLowerCase() });
    });
  });
  PARAMETERS.forEach((p) => {
    index.push({
      title: `${p.code}  ·  ${p.name}`, hint: "Parameter", href: "#param-" + p.code,
      text: [p.code, ...(p.variants || []), p.name, p.symbol].join(" ").toLowerCase(),
    });
  });
  let sel = -1;
  function runSearch() {
    const q = input.value.trim().toLowerCase();
    if (!q) { results.classList.remove("show"); return; }
    const hits = index.filter((i) => i.text.includes(q)).slice(0, 12);
    results.innerHTML = hits.length
      ? hits.map((h) => `<a href="${h.href}"><span>${esc(h.title)}</span><small>${esc(h.hint)}</small></a>`).join("")
      : `<a style="pointer-events:none"><small>No results</small></a>`;
    results.classList.add("show"); sel = -1;
  }
  input.addEventListener("input", runSearch);
  input.addEventListener("keydown", (e) => {
    const items = $$("a", results);
    if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); e.preventDefault(); }
    else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); e.preventDefault(); }
    else if (e.key === "Enter") { (items[Math.max(sel, 0)] || {}).click && items[Math.max(sel, 0)].click(); return; }
    else if (e.key === "Escape") { input.blur(); results.classList.remove("show"); return; }
    items.forEach((a, i) => a.classList.toggle("sel", i === sel));
  });
  results.addEventListener("click", (e) => {
    const a = e.target.closest("a[href]"); if (!a) return;
    results.classList.remove("show"); input.value = "";
    const id = a.getAttribute("href").slice(1);
    if (id.startsWith("param-")) { e.preventDefault(); goToParam(id); history.replaceState(null, "", "#" + id); }
  });
  document.addEventListener("click", (e) => { if (!e.target.closest(".search-wrap")) results.classList.remove("show"); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !/input|textarea/i.test(document.activeElement.tagName)) { e.preventDefault(); input.focus(); }
  });

  /* ---------- orbit playground ---------- */
  const skyCv = $("#pgSky"), rvCv = $("#pgRv");
  const ctl = {};
  ["e", "inc", "om", "Om", "phase"].forEach((k) => (ctl[k] = $("#pg-" + k)));
  let playing = true, phase = 0;
  const TAU = Math.PI * 2, deg = Math.PI / 180;

  function kepler(M, e) {
    let E = e < 0.8 ? M : Math.PI;
    for (let i = 0; i < 30; i++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
    return E;
  }
  const trueAnom = (E, e) => 2 * Math.atan2(Math.sqrt(1 + e) * Math.sin(E / 2), Math.sqrt(1 - e) * Math.cos(E / 2));
  function sky(nu, e, i, om, Om) {
    const r = (1 - e * e) / (1 + e * Math.cos(nu)), u = om + nu;
    return {
      n: r * (Math.cos(Om) * Math.cos(u) - Math.sin(Om) * Math.sin(u) * Math.cos(i)),
      e: r * (Math.sin(Om) * Math.cos(u) + Math.cos(Om) * Math.sin(u) * Math.cos(i)),
    };
  }
  function fit(cv) {
    const dpr = devicePixelRatio || 1, w = cv.clientWidth;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(w * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, w); return { g, w };
  }
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();

  function drawPlayground() {
    if (!skyCv) return;
    const e = +ctl.e.value, inc = +ctl.inc.value * deg, om = +ctl.om.value * deg, Om = +ctl.Om.value * deg;
    $("#pg-e-v").textContent = e.toFixed(2);
    $("#pg-inc-v").textContent = ctl.inc.value + "°";
    $("#pg-om-v").textContent = ctl.om.value + "°";
    $("#pg-Om-v").textContent = ctl.Om.value + "°";
    $("#pg-phase-v").textContent = phase.toFixed(2);
    const gold = css("--accent"), blue = css("--link");

    /* sky view: East to the left, North up */
    let { g, w } = fit(skyCv);
    const s = w * 0.24, cx = w / 2, cy = w / 2;
    const P = (pt) => [cx - pt.e * s, cy - pt.n * s];
    g.strokeStyle = "rgba(255,255,255,.08)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, cy); g.lineTo(w, cy); g.moveTo(cx, 0); g.lineTo(cx, w); g.stroke();
    g.fillStyle = "#8791ab"; g.font = "11px Inter, sans-serif";
    g.fillText("N", cx + 6, 14); g.fillText("E", 6, cy - 6);
    // line of nodes
    g.setLineDash([4, 4]); g.strokeStyle = "rgba(124,196,255,.5)";
    const a1 = P({ n: Math.cos(Om) * 1.9, e: Math.sin(Om) * 1.9 }), a2 = P({ n: -Math.cos(Om) * 1.9, e: -Math.sin(Om) * 1.9 });
    g.beginPath(); g.moveTo(...a1); g.lineTo(...a2); g.stroke(); g.setLineDash([]);
    // orbit
    g.strokeStyle = blue; g.lineWidth = 2; g.beginPath();
    for (let k = 0; k <= 240; k++) { const [x, y] = P(sky((k / 240) * TAU, e, inc, om, Om)); k ? g.lineTo(x, y) : g.moveTo(x, y); }
    g.stroke();
    // periapsis
    const [px, py] = P(sky(0, e, inc, om, Om));
    g.fillStyle = gold; g.beginPath(); g.arc(px, py, 5, 0, TAU); g.fill();
    g.fillStyle = gold; g.fillText("periapsis", px + 9, py + 4);
    // companion star at focus
    g.fillStyle = "#fff"; g.beginPath(); g.arc(cx, cy, 6, 0, TAU); g.fill();
    // moving body
    const M = phase * TAU, nu = trueAnom(kepler(M, e), e), [bx, by] = P(sky(nu, e, inc, om, Om));
    g.fillStyle = "#ff6b6b"; g.beginPath(); g.arc(bx, by, 6, 0, TAU); g.fill();

    /* radial velocity */
    ({ g, w } = fit(rvCv));
    const pad = 30, pw = w - pad * 1.5, ph = w - pad * 2, vmax = 2;
    const X = (t) => pad + t * pw, Y = (v) => pad + ph / 2 - (v / vmax) * (ph / 2);
    g.strokeStyle = "rgba(255,255,255,.12)"; g.beginPath(); g.moveTo(pad, Y(0)); g.lineTo(pad + pw, Y(0)); g.stroke();
    g.fillStyle = "#8791ab"; g.font = "11px Inter, sans-serif";
    g.fillText("γ", 8, Y(0) + 4); g.fillText("phase →", pad + pw - 44, w - 8); g.fillText("velocity", 8, 16);
    const vel = (nu_) => Math.sin(inc) * (Math.cos(nu_ + om) + e * Math.cos(om));
    g.strokeStyle = gold; g.lineWidth = 2; g.beginPath();
    for (let k = 0; k <= 240; k++) {
      const t = k / 240, nn = trueAnom(kepler(t * TAU, e), e);
      k ? g.lineTo(X(t), Y(vel(nn))) : g.moveTo(X(t), Y(vel(nn)));
    }
    g.stroke();
    g.fillStyle = "#ff6b6b"; g.beginPath(); g.arc(X(phase), Y(vel(nu)), 6, 0, TAU); g.fill();
  }
  function tick() {
    if (playing && skyCv) { phase = (phase + 0.0022) % 1; ctl.phase.value = phase; drawPlayground(); }
    requestAnimationFrame(tick);
  }
  if (skyCv) {
    Object.values(ctl).forEach((c) => c.addEventListener("input", () => {
      if (c === ctl.phase) { phase = +c.value; playing = false; $("#pgPlay").innerHTML = '<i class="bi bi-play-fill"></i> Play'; }
      drawPlayground();
    }));
    $("#pgPlay").addEventListener("click", () => {
      playing = !playing;
      $("#pgPlay").innerHTML = playing ? '<i class="bi bi-pause-fill"></i> Pause' : '<i class="bi bi-play-fill"></i> Play';
    });
    addEventListener("resize", drawPlayground);
    drawPlayground();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) requestAnimationFrame(tick); else playing = false;
  }

  /* ---------- math ---------- */
  function renderMath() {
    if (window.renderMathInElement) {
      renderMathInElement(document.body, {
        delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }],
        ignoredTags: ["script", "style", "textarea", "pre", "code"],
      });
    }
  }
  if (document.readyState === "complete") renderMath(); else addEventListener("load", renderMath);
})();
