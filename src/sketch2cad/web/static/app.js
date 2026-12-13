/* ZAi-Fi Sketch to CAD: client. No framework, no inline markup from data: everything the
   server returns is placed with textContent / setAttribute only. */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = "http://www.w3.org/2000/svg";
  const STATE_TEXT = {
    bound: "Sized",
    outlier: "Does not fit the scale",
    unbound: "Not matched to a line",
    rejected: "Not a dimension",
    read: "Read",
  };
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const h = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  async function api(path, opts) {
    const r = await fetch(path, opts);
    let body = null;
    try { body = await r.json(); } catch { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.detail) || `The server answered ${r.status}.`);
    return body;
  }

  // ------------------------------------------------------------------ reader status
  let reader = { online: false, model: "" };
  async function checkReader() {
    try {
      const hlt = await api("/api/health");
      reader = hlt.reader;
      $("#max-mb").textContent = hlt.max_upload_mb;
    } catch { reader = { online: false }; }
    const box = $("#reader");
    box.dataset.state = reader.online ? "online" : "offline";
    $("#reader-text").textContent = reader.online ? "Size reader online" : "Size reader offline";
    box.title = reader.online ? `Model: ${reader.model}` : "Sizes cannot be read right now. Give a scale instead.";
    const sw = $("#opt-read");
    sw.disabled = !reader.online;
    if (!reader.online) sw.checked = false;
    $("#reader-note").hidden = reader.online;
  }

  // ------------------------------------------------------------------ views + routing
  function show(id) {
    for (const v of $$(".view")) v.hidden = v.id !== id;
    document.body.dataset.view = id.replace("view-", ""); // the backdrop quietens while there is work to read
    window.scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
  }
  let pollTimer = null;
  let board = null; // the live view of a conversion
  let visit = 0; // anything started for an earlier page address is dropped
  function leaveWork() {
    visit += 1;
    clearTimeout(pollTimer);
    board?.destroy();
    board = null;
  }
  function route() {
    leaveWork();
    const m = location.hash.match(/^#\/(drawing|replay)\/([0-9a-f]{32})$/);
    if (m) return openJob(m[2], m[1] === "replay");
    show("view-start");
    document.title = "ZAiFi | Sketch to CAD";
    loadRecent();
  }
  addEventListener("hashchange", route);

  // ------------------------------------------------------------------ start: upload
  const drop = $("#drop");
  const fileInput = $("#file");
  const startErr = $("#start-error");
  function showStartError(msg) { startErr.textContent = msg; startErr.hidden = !msg; }

  async function upload(file) {
    showStartError("");
    if (!file) return;
    const scale = $("#opt-scale").value.trim().replace(",", ".");
    if (scale && !(Number(scale) > 0 && Number(scale) <= 10)) {
      showStartError("Scale must be a number of millimetres per pixel, for example 0.25.");
      $("#opt-scale").focus();
      return;
    }
    const fd = new FormData();
    fd.append("file", file, file.name || "pasted-sketch.png");
    fd.append("read_dims", $("#opt-read").checked ? "true" : "false");
    fd.append("scale", scale);
    drop.classList.add("is-over");
    try {
      const job = await api("/api/jobs", { method: "POST", body: fd });
      location.hash = `#/drawing/${job.id}`;
    } catch (e) {
      showStartError(e.message);
    } finally {
      drop.classList.remove("is-over");
      fileInput.value = "";
    }
  }
  fileInput.addEventListener("change", () => upload(fileInput.files[0]));
  const camera = $("#camera");
  camera.addEventListener("change", () => { upload(camera.files[0]); camera.value = ""; });
  for (const ev of ["dragenter", "dragover"]) {
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); });
  }
  for (const ev of ["dragleave", "dragend"]) drop.addEventListener(ev, () => drop.classList.remove("is-over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("is-over");
    upload(e.dataTransfer.files[0]);
  });
  // a file dropped anywhere on the start page is taken too
  addEventListener("dragover", (e) => { if (!$("#view-start").hidden) e.preventDefault(); });
  addEventListener("drop", (e) => {
    if ($("#view-start").hidden || drop.contains(e.target)) return;
    e.preventDefault();
    upload(e.dataTransfer.files[0]);
  });
  addEventListener("paste", (e) => {
    if ($("#view-start").hidden) return;
    const f = [...(e.clipboardData?.files || [])][0];
    if (f) upload(f);
  });

  async function loadRecent() {
    let list = [];
    try { list = await api("/api/jobs"); } catch { /* no list */ }
    const box = $("#recent"), ol = $("#recent-list");
    ol.replaceChildren();
    for (const j of list) {
      const li = h("li");
      const a = h("a");
      a.href = `#/drawing/${j.id}`;
      a.append(h("span", "recent-name", stem(j.name)),
        h("span", "recent-state", j.state === "done" ? "Ready" : j.state === "failed" ? "Failed" : "Converting"));
      li.append(a);
      ol.append(li);
    }
    box.hidden = list.length === 0;
  }

  // ------------------------------------------------------------------ working
  async function openJob(id, replay) {
    const mine = visit;
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (e) {
      if (mine !== visit) return;
      show("view-start");
      showStartError(e.message);
      return;
    }
    if (mine !== visit) return;
    if (job.state === "done" && !replay) return showResult(job);
    showWork(job, replay);
  }

  function stopped(message) {
    $("#work-verb").textContent = "Could not convert";
    $("#work-error").textContent = message;
    $("#work-error").hidden = false;
    $("#work-back").hidden = false;
  }

  // The board plays what the engine reports; the result opens when it has shown everything.
  function showWork(job, replay) {
    const mine = visit;
    let latest = job, seen = 0;
    show("view-work");
    document.title = `Converting ${stem(job.name)} | ZAiFi`;
    $("#work-verb").textContent = "Converting";
    $("#work-name").textContent = stem(job.name);
    $("#work-error").hidden = true;
    $("#work-back").hidden = true;
    const open = () => {
      if (mine !== visit) return;
      if (replay) { location.replace(`#/drawing/${job.id}`); return; }
      leaveWork();
      showResult(latest);
    };
    const skip = $("#work-skip");
    skip.hidden = true;
    skip.onclick = open;
    board = window.LiveBoard.create({
      jobId: job.id, desk: $("#desk"), caption: $("#board-caption"), ledger: $("#ledger"), ruler: $("#steps"),
      onSettled: open,
    });
    const poll = async () => {
      let next;
      try { next = await api(`/api/jobs/${job.id}/live?after=${seen}`); } catch (e) {
        if (mine === visit) stopped(e.message);
        return;
      }
      if (mine !== visit) return;
      latest = next;
      seen += next.events.length;
      board.feed(next.events);
      board.status(next);
      skip.hidden = next.state !== "done";
      if (next.state === "failed") stopped(next.error);
      else if (next.state !== "done") pollTimer = setTimeout(poll, 600);
    };
    poll();
  }

  // ------------------------------------------------------------------ result
  const svg = $("#canvas");
  const viewer = $("#viewer");
  let D = null;          // drawing.json
  let vb = null;         // current viewBox {x, y, w, h}
  let full = null;       // fitted viewBox
  let lens = null;       // lens parts
  let mode = "cad";
  let view = "traced";   // which drawing is shown: "redrawn" (the fitted script) or "traced"
  let drawings = {};     // the drawing.json of each, by view
  let shownJob = null;
  let kept = {};         // the lines removed from each drawing, by view

  async function showResult(job) {
    let traced, redrawn = null;
    try { traced = await api(`/api/jobs/${job.id}/drawing`); } catch (e) {
      show("view-start");
      showStartError(e.message);
      return;
    }
    if (job.summary.alternative) {
      try { redrawn = await api(`/api/jobs/${job.id}/script_drawing`); } catch (e) { redrawn = null; }
    }
    show("view-result");
    drawings = { traced, redrawn };
    shownJob = job;
    removed.clear();
    kept = {};
    $("#view-seg").hidden = !redrawn;
    document.title = `${stem(job.name)} | ZAiFi Sketch to CAD`;
    showView(redrawn ? "redrawn" : "traced");
    viewer.focus({ preventScroll: true });
  }

  // swap the drawing, the size list and the downloads; removed lines belong to the drawing they were removed from
  function showView(v) {
    kept[view] = [...removed];
    view = v;
    D = drawings[v];
    for (const b of $$("#view-seg .seg-btn")) b.setAttribute("aria-pressed", String(b.dataset.view === v));
    // the photo lines up with the traced drawing only: a redrawn one has no page alignment
    $("#compare-seg").hidden = !D.underlay;
    renderPanel(shownJob);
    renderDrawing(shownJob.id);
    for (const b of $$(".chip[data-layer]")) applyLayer(b);
    setMode("cad");
    startEditing(shownJob);
    for (const id of kept[v] || []) { removed.add(id); markRemoved(id, true); }
    showEdits();
  }
  for (const b of $$("#view-seg .seg-btn")) b.addEventListener("click", () => { if (drawings[b.dataset.view] && b.dataset.view !== view) showView(b.dataset.view); });

  const stem = (n) => (n || "sketch").replace(/\.[a-z0-9]{2,5}$/i, "");
  function fmt(v, d = 2) { return Number(v).toFixed(d).replace(/\.?0+$/, ""); }

  function renderPanel(job) {
    const s = job.summary;
    $("#result-title").textContent = stem(job.name);
    const sc = s.scale;
    const alt = view === "redrawn" ? s.alternative : null;
    const all = alt ? alt.dimensions : s.dimensions;
    const modelish = !!alt || sc.method.startsWith("model");
    let meta;
    if (alt) meta = `Redrawn by the vision model, then fitted to your sketch. Check every line and size against it.${alt.fitted ? "" : " The fit did not improve it, so it is as the model wrote it."}`;
    else if (s.units === "px") meta = "No size could be read, so the drawing is in pixels, not millimetres.";
    else if (sc.method.startsWith("model")) meta = `Drawn by the vision model in ${fmt(job.seconds, 1)} s. Check every line and size against your sketch.`;
    else if (sc.method.startsWith("given")) meta = `Sized from the scale you gave: ${fmt(sc.mm_per_px_x, 4)} mm per pixel.`;
    else meta = `Sized from ${sc.dimensions_used} written dimension${sc.dimensions_used === 1 ? "" : "s"}. Converted in ${fmt(job.seconds, 1)} s.`;
    $("#result-meta").textContent = meta;
    const matched = all.filter((d) => d.status === "bound").length;
    $("#tb-units").textContent = !alt && s.units === "px" ? "Pixels" : "Millimetres";
    $("#tb-scale").textContent = alt ? "From the written sizes" : s.units === "px" ? "Not to scale" : `1 px = ${Number(sc.mm_per_px_x.toPrecision(3))} mm`;
    $("#tb-sizes").textContent = all.length ? `${matched} of ${all.length}` : "None read";
    $("#tb-time").textContent = job.seconds == null ? "" : `${fmt(job.seconds, 1)} s`;
    $("#watch-again").href = `#/replay/${job.id}`;
    const base = `/api/jobs/${job.id}`;
    const pre = alt ? "script_" : "";
    $("#dl-dxf").href = `${base}/${pre}dxf?download=1`;
    $("#dl-svg").href = `${base}/${pre}svg?download=1`;
    $("#dl-report").href = `${base}/report?download=1`;
    $("#dl-input").href = `${base}/input?download=1`;

    const flags = (alt ? [] : s.flags).filter((f) => !f.startsWith("MODEL-DRAWN")).map((f) => f.startsWith("UNSCALED") ? "The drawing has no scale. Give a scale and convert again to get millimetres."
      : f.startsWith("vision model") ? "The dimension reader did not answer, so no sizes were read." : f);
    const out = all.filter((d) => d.status === "outlier").length;
    if (out) flags.push(`${out} dimension${out > 1 ? "s do" : " does"} not fit the scale of the others. ${out > 1 ? "They were" : "It was"} not applied.`);
    // sizes are matched by rules that can pick the wrong line or the wrong scale: always say so
    if (alt && alt.sizes_missing.length) flags.push(`${alt.sizes_missing.length === 1 ? "A written size is" : alt.sizes_missing.length + " written sizes are"} not in this drawing: ${alt.sizes_missing.join(", ")}.`);
    if (all.length) flags.unshift(alt ? "Sizes are checked against the drawing and can still be wrong. Check each one against your sketch." : "Sizes are matched automatically and can be wrong. Check the overall size and each dimension against your drawing.");
    const fl = $("#flags");
    fl.replaceChildren(...flags.map((f) => h("li", null, f)));
    $("#flags-block").hidden = flags.length === 0;
    $("#flags-title").textContent = `${flags.length} thing${flags.length === 1 ? "" : "s"} to check`;

    const ul = $("#dims");
    ul.replaceChildren();
    const order = { bound: 0, outlier: 1, unbound: 2, read: 3, rejected: 4 };
    const dims = [...all].sort((a, b) => (order[a.status] ?? 9) - (order[b.status] ?? 9));
    for (const d of dims) {
      const li = h("li", "dim");
      const state = (modelish && { bound: "Found", unbound: "Not found" }[d.status]) || STATE_TEXT[d.status] || d.status;
      li.append(h("span", "dim-label", d.text || "?"), h("span", `dim-state s-${d.status}`, state));
      const why = d.status === "bound" ? (d.bound.length > 1 && d.kind !== "linear" ? `${d.bound.length} features` : "") : plainReason(d);
      if (why) li.append(h("span", "dim-why", why));
      if (d.status === "bound" && d.bound.length) {
        li.dataset.bound = "1";
        li.tabIndex = 0;
        li.setAttribute("role", "button");
        li.setAttribute("aria-label", `${d.text}: show on the drawing`);
        const ids = d.bound;
        li.addEventListener("mouseenter", () => highlight(ids, true));
        li.addEventListener("mouseleave", () => highlight(ids, false));
        li.addEventListener("focus", () => highlight(ids, true));
        li.addEventListener("blur", () => highlight(ids, false));
        const go = () => zoomTo(ids);
        li.addEventListener("click", go);
        li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      }
      ul.append(li);
    }
    const found = modelish ? "found in the drawing" : "sized";
    const sized = `${dims.filter((d) => d.status === "bound").length} of ${dims.length} ${found}`;
    $("#dim-count").textContent = !dims.length ? "" : sized;
    const empty = $("#dims-empty");
    empty.hidden = dims.length > 0;
    empty.textContent = job.read_dims ? "No dimension labels were found on the sketch." : "Dimensions were not read for this drawing.";
    $("#notes").replaceChildren(...(alt ? [alt.changes, alt.fit_note].filter(Boolean).map((n) => `Fit to the sketch: ${n}`) : s.notes).map((n) => h("li", null, n.charAt(0).toUpperCase() + n.slice(1) + ".")));
  }

  function plainReason(d) {
    const r = d.reason || "";
    if (/drawing has this size/.test(r)) return "Nothing in the model's drawing has this size. Check it.";
    if (/not checked/.test(r)) return "Not checked against the drawing.";
    if (d.status === "outlier") return "Probably misread, or matched to the wrong feature.";
    if (d.status === "rejected") return "The text is not a size, so it was left as a note.";
    if (/PCD/i.test(r)) return "No ring of holes was found for the pitch circle.";
    if (/45-degree/.test(r)) return "No chamfer edge was found next to the label.";
    if (/arc/.test(r)) return "No arc was found next to the label.";
    if (/circle/.test(r)) return "No circle was found next to the label.";
    if (r) return "No dimension line with both ends on the part was found.";
    return "";
  }

  // ---------------- drawing
  function T(p) { return [p[0] - D.bbox[0], D.bbox[3] - p[1]]; }

  function renderDrawing(jobId) {
    svg.replaceChildren();
    el("title", { id: "canvas-title" }, svg).textContent = "CAD drawing";
    const [x0, y0, x1, y1] = D.bbox;
    const W = x1 - x0, H = y1 - y0;
    const defs = el("defs", {}, svg);
    const clip = el("clipPath", { id: "lens-clip" }, defs);
    const clipCircle = el("circle", { cx: -999, cy: -999, r: 10 }, clip);
    if (D.underlay) {
      el("image", { class: "underlay", href: `/api/jobs/${jobId}/underlay`, x: 0, y: 0, width: W, height: H,
        preserveAspectRatio: "none" }, svg);
    }
    const groups = {};
    for (const name of ["OUTLINE", "INFERRED", "HIDDEN", "CENTER", "DIM", "TEXT"]) {
      groups[name] = el("g", { class: `ly-${name}`, "data-layer": name }, svg);
    }
    for (const e of D.entities) {
      const g = groups[e.layer] || groups.OUTLINE;
      let n;
      if (e.type === "line") {
        const [a, b] = [T(e.p1), T(e.p2)];
        n = el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, g);
      } else if (e.type === "circle") {
        const c = T(e.c);
        n = el("circle", { cx: c[0], cy: c[1], r: e.r }, g);
      } else {
        const r = e.r, rad = Math.PI / 180;
        const s = T([e.c[0] + r * Math.cos(e.a0 * rad), e.c[1] + r * Math.sin(e.a0 * rad)]);
        const t = T([e.c[0] + r * Math.cos(e.a1 * rad), e.c[1] + r * Math.sin(e.a1 * rad)]);
        const sweep = ((e.a1 - e.a0) % 360 + 360) % 360;
        n = el("path", { d: `M${s[0]} ${s[1]}A${r} ${r} 0 ${sweep > 180 ? 1 : 0} 0 ${t[0]} ${t[1]}` }, g);
      }
      n.classList.add("ent");
      n.dataset.id = e.id;
    }
    drawDims(groups, Math.max(W, H));
    // lens (drawn last, above everything; the underlay is clipped to it in lens mode)
    const lensG = el("g", { class: "lens", "pointer-events": "none" }, svg);
    lens = {
      clip: clipCircle,
      g: lensG,
      rim: el("circle", { class: "lens-rim", r: 10 }, lensG),
      edge: el("circle", { class: "lens-edge", r: 10 }, lensG),
      gleam: el("path", { class: "lens-gleam" }, lensG),
    };
    lensG.style.display = "none";
    full = { x: 0, y: 0, w: W, h: H };
    setView({ ...full });
  }

  function drawDims(groups, size) {
    const ts = Math.min(Math.max(size * 0.024, 2.4), 14);
    const arrow = (g, tip, dir) => {
      const [dx, dy] = dir, L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L, a = ts * 0.75, w = ts * 0.22;
      const p = [[tip[0], tip[1]], [tip[0] - ux * a - uy * w, tip[1] - uy * a + ux * w], [tip[0] - ux * a + uy * w, tip[1] - uy * a - ux * w]];
      el("path", { class: "arrow", d: `M${p[0]}L${p[1]}L${p[2]}Z` }, g);
    };
    const text = (g, at, str, anchor = "middle", rotate = 0) => {
      const t = el("text", { class: "dim-text", x: at[0], y: at[1], "font-size": ts, "text-anchor": anchor }, g);
      if (rotate) t.setAttribute("transform", `rotate(${rotate} ${at[0]} ${at[1]})`);
      t.textContent = str;
    };
    for (const d of D.dims) {
      if (d.kind === "text") {
        text(groups.TEXT, T(d.base), d.text, "middle");
        continue;
      }
      const g = el("g", {}, groups.DIM);
      if (d.kind === "linear") {
        const horiz = Math.abs(d.angle) < 45;
        const a = T(d.p1), b = T(d.p2), base = T(d.base);
        const A = horiz ? [a[0], base[1]] : [base[0], a[1]];
        const B = horiz ? [b[0], base[1]] : [base[0], b[1]];
        const ext = (p, q) => {
          const dx = q[0] - p[0], dy = q[1] - p[1], L = Math.hypot(dx, dy) || 1;
          el("line", { x1: p[0] + dx / L * ts * 0.4, y1: p[1] + dy / L * ts * 0.4, x2: q[0] + dx / L * ts * 0.5, y2: q[1] + dy / L * ts * 0.5 }, g);
        };
        ext(a, A); ext(b, B);
        el("line", { x1: A[0], y1: A[1], x2: B[0], y2: B[1] }, g);
        arrow(g, A, [A[0] - B[0], A[1] - B[1]]);
        arrow(g, B, [B[0] - A[0], B[1] - A[1]]);
        const m = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
        if (horiz) text(g, [m[0], m[1] - ts * 0.45], d.text);
        else text(g, [m[0] - ts * 0.45, m[1]], d.text, "middle", -90);
      } else {
        const c = T(d.c), rad = d.angle * Math.PI / 180;
        const dir = [Math.cos(rad), -Math.sin(rad)];
        const rim = [c[0] + dir[0] * d.r, c[1] + dir[1] * d.r];
        const knee = [c[0] + dir[0] * (d.r + ts * 2.2), c[1] + dir[1] * (d.r + ts * 2.2)];
        const right = dir[0] >= 0;
        const tail = [knee[0] + (right ? 1 : -1) * ts * 1.6, knee[1]];
        el("path", { d: `M${rim}L${knee}L${tail}`, fill: "none" }, g);
        arrow(g, rim, [rim[0] - knee[0], rim[1] - knee[1]]);
        text(g, [tail[0] + (right ? 1 : -1) * ts * 0.3, tail[1] + ts * 0.35], d.text, right ? "start" : "end");
      }
    }
  }

  function highlight(ids, on) {
    for (const id of ids) {
      const n = svg.querySelector(`[data-id="${CSS.escape(id)}"]`);
      if (n) n.classList.toggle("is-hl", on);
    }
  }

  // ---------------- remove lines that should not be there, then download again
  const removed = new Set();
  let editing = false;
  let editJob = null;

  function startEditing(job) {
    editJob = job;
    removed.clear();
    setEditing(false);
  }
  function setEditing(on) {
    editing = on;
    $("#edit-toggle").setAttribute("aria-pressed", String(on));
    $("#tool-select").setAttribute("aria-pressed", String(!on));
    viewer.classList.toggle("mode-edit", on);
    showEdits();
  }
  function showEdits() {
    const n = removed.size;
    $("#edit-box").hidden = !editing && !n;
    $("#edit-status").textContent = n ? `${n} line${n === 1 ? "" : "s"} removed. Click one again to put it back.`
      : "Click a line that should not be there to remove it.";
    $("#dl-edited").hidden = !n;
    $("#edit-reset").hidden = !n;
    $("#edit-error").hidden = true;
  }
  const entityNode = (id) => svg.querySelector(`[data-id="${CSS.escape(id)}"]`);
  function markRemoved(id, on) {
    for (const k of [id, `C${id}h`, `C${id}v`]) entityNode(k)?.classList.toggle("is-removed", on);
  }
  // distance in drawing units from p (mm, y up) to an entity
  function distanceTo(e, p) {
    if (e.type === "line") {
      const [x1, y1] = e.p1, dx = e.p2[0] - x1, dy = e.p2[1] - y1;
      const t = Math.max(0, Math.min(1, ((p[0] - x1) * dx + (p[1] - y1) * dy) / (dx * dx + dy * dy || 1)));
      return Math.hypot(p[0] - x1 - t * dx, p[1] - y1 - t * dy);
    }
    const vx = p[0] - e.c[0], vy = p[1] - e.c[1];
    const rim = Math.abs(Math.hypot(vx, vy) - e.r);
    if (e.type === "circle") return rim;
    const turn = (a) => ((a % 360) + 360) % 360;
    if (turn(Math.atan2(vy, vx) * 180 / Math.PI - e.a0) <= turn(e.a1 - e.a0)) return rim;
    return Math.min(...[e.a0, e.a1].map((a) =>
      Math.hypot(vx - e.r * Math.cos(a * Math.PI / 180), vy - e.r * Math.sin(a * Math.PI / 180))));
  }
  function toggleAt(clientX, clientY) {
    const m = svg.getScreenCTM();
    if (!m || !D) return;
    const [ux, uy] = toUser(clientX, clientY);
    const p = [ux + D.bbox[0], D.bbox[3] - uy];
    let best = null, near = 9 / m.a; // within 9 screen pixels
    for (const e of D.entities) {
      if (/^C.*[hv]$/.test(e.id)) continue; // centre marks follow their circle
      if (entityNode(e.id)?.closest(".is-hidden")) continue;
      const d = distanceTo(e, p);
      if (d <= near) { near = d; best = e; }
    }
    if (!best) return;
    const on = !removed.has(best.id);
    if (on) removed.add(best.id); else removed.delete(best.id);
    markRemoved(best.id, on);
    showEdits();
  }
  $("#tool-select").addEventListener("click", () => setEditing(false));
  $("#edit-toggle").addEventListener("click", () => setEditing(true));
  $("#edit-reset").addEventListener("click", () => {
    for (const id of removed) markRemoved(id, false);
    removed.clear();
    showEdits();
  });
  $("#dl-edited").addEventListener("click", async () => {
    const err = $("#edit-error");
    err.hidden = true;
    try {
      const r = await fetch(`/api/jobs/${editJob.id}/export`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ removed: [...removed], which: view }),
      });
      if (!r.ok) throw new Error(r.status === 404 ? "This drawing is no longer available." : `The server answered ${r.status}.`);
      const url = URL.createObjectURL(await r.blob());
      const a = h("a");
      a.href = url;
      a.download = `${stem(editJob.name)}-${view === "redrawn" ? "redrawn-" : ""}edited.dxf`;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    }
  });

  // ---------------- view: pan / zoom
  function setView(v) {
    vb = v;
    svg.setAttribute("viewBox", `${v.x} ${v.y} ${v.w} ${v.h}`);
    if (lens) sizeLens();
  }
  function toUser(clientX, clientY) {
    const m = svg.getScreenCTM();
    if (!m) return [0, 0];
    const p = new DOMPoint(clientX, clientY).matrixTransform(m.inverse());
    return [p.x, p.y];
  }
  function zoomAt(f, cx, cy) {
    const [ux, uy] = cx == null ? [vb.x + vb.w / 2, vb.y + vb.h / 2] : toUser(cx, cy);
    const w = Math.min(Math.max(vb.w / f, full.w / 40), full.w * 4);
    const k = w / vb.w;
    setView({ x: ux - (ux - vb.x) * k, y: uy - (uy - vb.y) * k, w, h: vb.h * k });
  }
  function animateTo(target) {
    if (reduceMotion) return setView(target);
    const from = { ...vb }, t0 = performance.now(), dur = 380;
    const step = (now) => {
      const t = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - t, 3);
      setView({ x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e,
        w: from.w + (target.w - from.w) * e, h: from.h + (target.h - from.h) * e });
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function zoomTo(ids) {
    const boxes = ids.map((id) => svg.querySelector(`[data-id="${CSS.escape(id)}"]`)).filter(Boolean).map((n) => n.getBBox());
    if (!boxes.length) return;
    const x0 = Math.min(...boxes.map((b) => b.x)), y0 = Math.min(...boxes.map((b) => b.y));
    const x1 = Math.max(...boxes.map((b) => b.x + b.width)), y1 = Math.max(...boxes.map((b) => b.y + b.height));
    const pad = Math.max(x1 - x0, y1 - y0) * 0.6 + full.w * 0.04;
    animateTo({ x: x0 - pad, y: y0 - pad, w: x1 - x0 + 2 * pad, h: y1 - y0 + 2 * pad });
  }
  $("#zoom-in").addEventListener("click", () => zoomAt(1.4));
  $("#zoom-out").addEventListener("click", () => zoomAt(1 / 1.4));
  $("#zoom-fit").addEventListener("click", () => animateTo({ ...full }));
  viewer.addEventListener("wheel", (e) => {
    if (!vb) return;
    e.preventDefault();
    zoomAt(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)), e.clientX, e.clientY);
  }, { passive: false });
  let drag = null;
  viewer.addEventListener("pointerdown", (e) => {
    if (!vb || e.button !== 0) return;
    viewer.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, vb: { ...vb } };
    viewer.classList.add("is-panning");
  });
  viewer.addEventListener("pointermove", (e) => {
    if (mode === "lens") moveLens(e.clientX, e.clientY);
    if (!drag) return;
    const m = svg.getScreenCTM();
    if (!m) return;
    setView({ ...drag.vb, x: drag.vb.x - (e.clientX - drag.x) / m.a, y: drag.vb.y - (e.clientY - drag.y) / m.d });
  });
  const endDrag = () => { drag = null; viewer.classList.remove("is-panning"); };
  viewer.addEventListener("pointerup", (e) => {
    // a press that did not move is a click, not a pan
    if (editing && drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) toggleAt(e.clientX, e.clientY);
  });
  viewer.addEventListener("pointerup", endDrag);
  viewer.addEventListener("pointercancel", endDrag);
  viewer.addEventListener("pointerleave", () => { if (mode === "lens") moveLens(null); });
  viewer.addEventListener("keydown", (e) => {
    if (!vb) return;
    const step = vb.w * 0.08;
    const k = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (k) { e.preventDefault(); setView({ ...vb, x: vb.x + k[0], y: vb.y + k[1] }); }
    else if (e.key === "+" || e.key === "=") zoomAt(1.25);
    else if (e.key === "-") zoomAt(0.8);
    else if (e.key === "0") animateTo({ ...full });
  });
  addEventListener("resize", () => { if (lens) sizeLens(); });

  // ---------------- compare: CAD / lens / overlay
  let lensAt = null;
  function sizeLens() {
    const px = Math.min(110, viewer.clientWidth * 0.16);
    const r = px * vb.w / Math.max(1, svg.clientWidth);
    lens.r = r;
    for (const c of [lens.clip, lens.rim, lens.edge]) c.setAttribute("r", r);
    lens.edge.setAttribute("r", r * 0.985);
    if (lensAt) placeLens(lensAt);
  }
  function placeLens(p) {
    lensAt = p;
    const [x, y] = p, r = lens.r;
    for (const c of [lens.clip, lens.rim, lens.edge]) { c.setAttribute("cx", x); c.setAttribute("cy", y); }
    const a0 = 200 * Math.PI / 180, a1 = 250 * Math.PI / 180, rr = r * 0.82;
    lens.gleam.setAttribute("d", `M${x + rr * Math.cos(a0)} ${y + rr * Math.sin(a0)}A${rr} ${rr} 0 0 1 ${x + rr * Math.cos(a1)} ${y + rr * Math.sin(a1)}`);
  }
  function moveLens(cx, cy) {
    if (cx == null) { lens.g.style.display = "none"; lens.clip.setAttribute("cx", -1e6); return; }
    lens.g.style.display = "";
    placeLens(toUser(cx, cy));
  }
  function setMode(m) {
    mode = m;
    for (const b of $$("#compare-seg .seg-btn")) b.setAttribute("aria-pressed", String(b.dataset.mode === m));
    viewer.classList.toggle("mode-lens", m === "lens");
    viewer.classList.toggle("mode-overlay", m === "overlay");
    const u = svg.querySelector(".underlay");
    if (u) {
      if (m === "lens") u.setAttribute("clip-path", "url(#lens-clip)");
      else u.removeAttribute("clip-path");
    }
    if (lens) {
      if (m === "lens") {
        lens.g.style.display = "";
        const r = viewer.getBoundingClientRect();
        moveLens(r.left + r.width / 2, r.top + r.height / 2);
      } else lens.g.style.display = "none";
    }
  }
  for (const b of $$("#compare-seg .seg-btn")) b.addEventListener("click", () => setMode(b.dataset.mode));
  function applyLayer(b) {
    const on = b.getAttribute("aria-pressed") === "true";
    const layers = { OUTLINE: ["OUTLINE", "INFERRED", "HIDDEN"], CENTER: ["CENTER"], DIM: ["DIM", "TEXT"] }[b.dataset.layer];
    for (const name of layers) svg.querySelector(`[data-layer="${name}"]`)?.classList.toggle("is-hidden", !on);
  }
  for (const b of $$(".chip[data-layer]")) {
    b.addEventListener("click", () => {
      b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
      applyLayer(b);
    });
  }

  // ------------------------------------------------------------------ boot
  checkReader();
  setInterval(checkReader, 20000);
  route();
})();
