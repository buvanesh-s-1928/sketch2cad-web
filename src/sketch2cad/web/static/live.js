/* ZAi-Fi Sketch to CAD: the live board. The conversion happens on paper in front of you: the photo is
   straightened, the written sizes are circled, the strokes are traced and cleaned, the matched
   dimensions are drawn and the files slide out. Every shape comes from the server's /live events (the
   engine's own intermediate results). Text from the server is placed with textContent only. */
window.LiveBoard = (() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const STAGES = ["page", "read", "trace", "size", "write"];
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");

  const sv = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const h = (tag, cls, text, parent) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const mix = (a, b, t) => a.map((p, i) => [lerp(p[0], b[i][0], t), lerp(p[1], b[i][1], t)]);
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const d = (pts) => (pts.length ? "M" + pts.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join("L") : "");
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  // the part of a polyline up to `len` along it, and the point where it ends
  function upTo(pts, len) {
    const out = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      const [ax, ay] = pts[i - 1], [bx, by] = pts[i];
      const s = Math.hypot(bx - ax, by - ay);
      if (len <= s) {
        const t = s ? len / s : 0;
        out.push([ax + (bx - ax) * t, ay + (by - ay) * t]);
        return out;
      }
      len -= s;
      out.push(pts[i]);
    }
    return out;
  }
  const lengthOf = (pts) => pts.reduce((s, p, i) => (i ? s + Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]) : 0), 0);

  // CSS transform that carries the four points `src` onto `dst` (a perspective map)
  function matrix3d(src, dst) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]];
      [b[c], b[p]] = [b[p], b[c]];
      for (let r = c + 1; r < 8; r++) {
        const f = A[r][c] / A[c][c];
        for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
        b[r] -= f * b[c];
      }
    }
    const x = new Array(8);
    for (let r = 7; r >= 0; r--) {
      let s = b[r];
      for (let k = r + 1; k < 8; k++) s -= A[r][k] * x[k];
      x[r] = s / A[r][r];
    }
    const [a, bb, c, dd, e, f, g, i] = x;
    return `matrix3d(${a},${dd},0,${g},${bb},${e},0,${i},0,0,1,0,${c},${f},0,1)`;
  }

  // a loop drawn round a label by hand: a little uneven, ending past where it began
  function loop(box, pad, seed) {
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    const rx = (box[2] - box[0]) / 2 + pad, ry = (box[3] - box[1]) / 2 + pad * 0.8;
    const pts = [];
    for (let i = 0; i <= 44; i++) {
      const a = -2.4 + (i / 40) * Math.PI * 2;
      const wob = 1 + 0.07 * Math.sin(a * 2 + seed) + 0.04 * Math.sin(a * 5 + seed * 3) + 0.06 * (i / 44);
      pts.push([cx + Math.cos(a) * rx * 1.12 * wob, cy + Math.sin(a) * ry * 1.12 * wob]);
    }
    return pts;
  }

  function create({ jobId, desk, caption, ledger, ruler, onSettled }) {
    const base = `/api/jobs/${jobId}`;
    const events = new Map();
    const waiters = [];
    let job = { state: "queued", read_dims: true, stage: "queued" };
    let finished = false, dead = false, timer = null, started = false;
    let page = null; // the page event: sizes of photo and page
    let photoAspect = 4 / 3;
    let sheetShown = false;
    const tags = new Map(); // label index -> paper tag
    const outline = []; // cleaned outline paths, in the order matched sizes refer to

    desk.replaceChildren();
    ledger.replaceChildren();
    for (const li of ruler.querySelectorAll("li")) li.className = "";

    // ---------------------------------------------------------- what lies on the desk
    const sheet = h("div", "lv-sheet", null, desk);
    sheet.hidden = true;
    const flat = h("img", "lv-flat", null, sheet);
    flat.alt = "";
    const svg = sv("svg", { class: "lv-ink", preserveAspectRatio: "none", "aria-hidden": "true" }, sheet);
    const layer = (cls) => sv("g", { class: cls }, svg);
    const marks = layer("lv-marks"), raw = layer("lv-raw"), clean = layer("lv-clean"), pencil = layer("lv-pencil");
    sv("path", { class: "wood", d: "M0 0L5-12L12-5Z" }, pencil);
    sv("path", { class: "lead", d: "M0 0L2.2-5.2L5.2-2.2Z" }, pencil);
    sv("path", { class: "body", d: "M5-12L30-37L37-30L12-5Z" }, pencil);
    sv("path", { class: "ferrule", d: "M30-37L34-41L41-34L37-30Z" }, pencil);
    sv("path", { class: "rubber", d: "M34-41L37-44Q41-47 44-44Q47-41 44-37L41-34Z" }, pencil);
    pencil.style.display = "none";
    const tagLayer = h("div", "lv-tags", null, sheet);
    const lamp = h("div", "lv-lamp", null, sheet);
    const wipe = h("div", "lv-wipe", null, sheet);
    wipe.hidden = true;

    const holder = h("div", "lv-photo", null, desk);
    const photo = h("img", null, null, holder);
    photo.alt = "Your sketch";
    for (const c of ["tl", "tr", "br", "bl"]) h("span", `lv-tape ${c}`, null, holder);
    const over = sv("svg", { class: "lv-over", "aria-hidden": "true" }, desk);

    const slips = h("div", "lv-slips", null, desk);
    for (const [name, what] of [["DXF", "for your CAD"], ["SVG", "drawing"], ["JSON", "report"]]) {
      const s = h("div", "lv-slip", null, slips);
      h("b", null, name, s);
      h("span", null, what, s);
    }

    // ---------------------------------------------------------- geometry of the desk
    function fit(aspect) {
      const W = desk.clientWidth, H = desk.clientHeight;
      const pad = clamp(Math.min(W, H) * 0.06, 14, 40);
      const w = Math.max(10, Math.min(W - 2 * pad, (H - 2 * pad) * aspect));
      return { x: (W - w) / 2, y: (H - w / aspect) / 2, w, h: w / aspect };
    }
    const place = (el, r) => {
      el.style.left = `${r.x}px`;
      el.style.top = `${r.y}px`;
      el.style.width = `${r.w}px`;
      el.style.height = `${r.h}px`;
    };
    function layout() {
      if (!desk.clientWidth) return;
      if (!sheetShown) place(holder, fit(photoAspect));
      if (page) {
        const r = fit(page.page[0] / page.page[1]);
        place(sheet, r);
        svg.style.setProperty("--u", (page.page[0] / r.w).toFixed(4)); // page px per screen px
      }
    }
    const resized = new ResizeObserver(layout);
    resized.observe(desk);

    // ---------------------------------------------------------- time
    const instant = () => reduce.matches || document.hidden;
    function tween(ms, fn) {
      return new Promise((done) => {
        if (dead) return done();
        if (instant()) { fn(1); return done(); }
        const t0 = performance.now();
        let last = false;
        const finish = () => {
          if (last) return;
          last = true;
          clearTimeout(safety);
          if (!dead) fn(1);
          done();
        };
        const safety = setTimeout(finish, ms + 400); // frames stop in a background tab
        const step = (now) => {
          if (last || dead) return finish();
          const t = clamp((now - t0) / ms, 0, 1);
          if (t >= 1) return finish();
          fn(t);
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    }
    const pause = (ms) => new Promise((done) => setTimeout(done, dead || document.hidden ? 0 : ms));

    // ---------------------------------------------------------- events from the server
    const wake = () => waiters.splice(0).forEach((f) => f());
    const need = (type) => new Promise((done) => {
      const check = () => {
        if (dead) return done(null);
        if (events.has(type)) return done(events.get(type));
        if (finished) return done(null);
        waiters.push(check);
      };
      check();
    });

    // ---------------------------------------------------------- words beside the drawing
    const say = (text) => { if (!dead && caption.textContent !== text) caption.textContent = text; };
    function note(what, detail) {
      if (dead) return null;
      const li = h("li", null, null, ledger);
      h("span", "k", what, li);
      if (detail) h("span", "v", detail, li);
      return li;
    }
    function step(name) {
      const at = STAGES.indexOf(name);
      for (const li of ruler.querySelectorAll("li")) {
        const i = STAGES.indexOf(li.dataset.stage);
        li.classList.toggle("is-done", i < at);
        li.classList.toggle("is-active", i === at);
        if (i === at) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
      }
    }
    const skipStep = (name) => ruler.querySelector(`[data-stage="${name}"]`)?.classList.add("is-skipped");

    // ---------------------------------------------------------- the photo arrives
    photo.onload = () => {
      if (page || !photo.naturalWidth) return;
      photoAspect = photo.naturalWidth / photo.naturalHeight;
      layout();
      holder.classList.add("is-in");
    };
    photo.onerror = () => { if (!page) holder.classList.add("is-blank"); }; // PDF, TIFF: wait for the preview
    photo.src = `${base}/input`;
    layout();
    step("page");

    const load = (img, src) => new Promise((done) => {
      img.onload = () => done(true);
      img.onerror = () => done(false);
      img.src = src;
    });

    // ---------------------------------------------------------- 1. find the page and flatten it
    async function scenePage(p) {
      step("page");
      say("Looking for the edges of the paper");
      const shot = new Image();
      if (await load(shot, `${base}/photo`)) photo.src = shot.src;
      holder.classList.remove("is-blank");
      photoAspect = p.photo[0] / p.photo[1];
      layout();
      holder.classList.add("is-in");
      const flatReady = load(flat, `${base}/page`);
      await pause(450);
      await flatReady;
      if (dead) return;
      page = p;
      svg.setAttribute("viewBox", `0 0 ${p.page[0]} ${p.page[1]}`);
      const from = fit(photoAspect), to = fit(p.page[0] / p.page[1]);
      const corners = (r) => [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]];

      if (p.quad) {
        const full = [[0, 0], [from.w, 0], [from.w, from.h], [0, from.h]];
        const src = p.quad.map(([x, y]) => [x * from.w, y * from.h]);
        const edge = sv("path", { class: "lv-quad" }, over);
        const brackets = [0, 1, 2, 3].map(() => sv("path", { class: "lv-corner" }, over));
        await tween(650, (t) => {
          const now = mix(full, src, ease(t)).map(([x, y]) => [x + from.x, y + from.y]);
          edge.setAttribute("d", `${d(now)}Z`);
          now.forEach(([x, y], i) => {
            const sx = i === 0 || i === 3 ? 1 : -1, sy = i < 2 ? 1 : -1;
            brackets[i].setAttribute("d", `M${x} ${y + 16 * sy}V${y}H${x + 16 * sx}`);
          });
        });
        say("Page found. Straightening it");
        await pause(300);
        holder.classList.add("is-loose"); // the tape comes off
        over.classList.add("is-out");
        const img = photo.style;
        await tween(280, (t) => {
          img.clipPath = `polygon(${mix(full, src, ease(t)).map(([x, y]) => `${x}px ${y}px`).join(",")})`;
        });
        const dst = corners(to).map(([x, y]) => [x - from.x, y - from.y]);
        await tween(800, (t) => { img.transform = matrix3d(src, mix(src, dst, ease(t))); });
      } else {
        say("No separate page edge: the whole photo is the page");
        holder.classList.add("is-loose");
        await tween(600, (t) => {
          const k = ease(t);
          place(holder, { x: lerp(from.x, to.x, k), y: lerp(from.y, to.y, k), w: lerp(from.w, to.w, k), h: lerp(from.h, to.h, k) });
        });
      }
      if (dead) return;

      // a lamp passes across: behind it the shadows and paper tint are gone
      sheet.hidden = false;
      sheetShown = true;
      layout();
      sheet.classList.add("is-wiping");
      flat.style.clipPath = "inset(0 100% 0 0)";
      wipe.hidden = false;
      say("Taking out shadows and paper tint");
      await tween(800, (t) => {
        const k = ease(t);
        flat.style.clipPath = `inset(0 ${(100 * (1 - k)).toFixed(2)}% 0 0)`;
        wipe.style.left = `${(100 * k).toFixed(2)}%`;
      });
      wipe.hidden = true;
      flat.style.clipPath = "";
      sheet.classList.remove("is-wiping");
      holder.hidden = true;
      over.replaceChildren();
      note(p.quad ? "Page found and straightened" : "Whole photo used", `${p.page[0]} × ${p.page[1]} px`);
      await pause(200);
    }

    // without a preview (it failed, or another engine drew the part) the board just waits
    function sceneWaiting() {
      say(job.state === "queued" ? queueText() : "Working on your drawing");
    }
    const queueText = () => (job.ahead ? `Waiting for ${plural(job.ahead, "drawing")} ahead of yours` : "Starting");

    // ---------------------------------------------------------- 2. the reader finds the sizes
    async function sceneRead() {
      step("read");
      if (job.read_dims && !events.has("labels")) {
        lamp.classList.add("is-reading");
        const t0 = Date.now();
        const tick = () => {
          const s = Math.round((Date.now() - t0) / 1000);
          say(s < 40 ? `The reader is looking at the whole sheet for written sizes · ${s} s`
            : `The reader is busy. Your place in line is kept, this can take several minutes · ${s} s`);
        };
        tick();
        timer = setInterval(tick, 1000);
      }
      const data = await need("labels");
      clearInterval(timer);
      lamp.classList.remove("is-reading");
      if (!data || dead) return;
      if (!data.asked || (data.failed && !data.labels.length)) {
        skipStep("read");
        note(data.asked ? "The reader did not answer" : "Written sizes not read",
          "Lines are traced, not sized from the sketch");
        return;
      }
      if (!data.labels.length) {
        note("No written sizes found");
        return;
      }
      say(`Found ${plural(data.labels.length, "written label")}`);
      const row = note("Sizes read");
      const chips = h("span", "lv-chips", null, row);
      const each = clamp(1100 / data.labels.length, 40, 180);
      const order = [...data.labels].sort((a, b) => (a.box?.[1] ?? 1e9) - (b.box?.[1] ?? 1e9));
      for (const lab of order) {
        if (dead) return;
        h("span", lab.ok ? "lv-chip" : "lv-chip is-note", lab.text || "?", chips);
        if (!lab.box || !page) continue;
        const [W, H] = page.page;
        const pts = loop(lab.box, (lab.box[3] - lab.box[1]) * 0.28, lab.i * 1.7);
        const ring = sv("path", { class: lab.ok ? "ring" : "ring is-note" }, marks);
        const len = lengthOf(pts);
        await tween(each, (t) => ring.setAttribute("d", d(upTo(pts, len * t))));
        const tag = h("span", lab.ok ? "lv-tag" : "lv-tag is-note", lab.text || "?", tagLayer);
        tag.style.left = `${clamp((100 * (lab.box[0] + lab.box[2])) / 2 / W, 4, 96)}%`;
        tag.style.top = `${clamp((100 * lab.box[1]) / H, 6, 100)}%`;
        tags.set(lab.i, tag);
      }
      await pause(350);
    }

    // ---------------------------------------------------------- 3. trace, fit, clean up
    async function sceneTrace() {
      step("trace");
      say("Following the ink");
      const data = await need("strokes");
      if (data && !dead && page) {
        sheet.classList.add("is-tracing");
        const paths = data.strokes.map(() => sv("path", {}, raw));
        const lens = data.strokes.map((s) => Math.max(1, lengthOf(s.ink)));
        const total = lens.reduce((a, b) => a + b, 0);
        const unit = page.page[0] / sheet.clientWidth;
        let at = 0, before = 0; // the stroke being drawn and the length of those before it
        pencil.style.display = "";
        await tween(clamp(700 + data.strokes.length * 35, 1000, 2400), (t) => {
          const reach = t * total;
          while (at < paths.length && before + lens[at] <= reach) {
            paths[at].setAttribute("d", d(data.strokes[at].ink));
            before += lens[at++];
          }
          if (at >= paths.length) return;
          const part = upTo(data.strokes[at].ink, reach - before);
          paths[at].setAttribute("d", d(part));
          const tip = part[part.length - 1];
          pencil.setAttribute("transform", `translate(${tip[0]} ${tip[1]}) scale(${unit})`);
        });
        data.strokes.forEach((s, i) => paths[i].setAttribute("d", d(s.ink)));
        pencil.style.display = "none";
        note("Strokes traced", String(data.total));
        say("Fitting a straight line, an arc or a circle to each stroke");
        await pause(250);
        await tween(650, (t) => {
          const k = ease(t);
          data.strokes.forEach((s, i) => paths[i].setAttribute("d", d(mix(s.ink, s.fit, k))));
        });
        await pause(150);
      }
      const cl = await need("cleaned");
      if (!cl || dead || !page) return;
      clean.setAttribute("transform", `rotate(${cl.turn[0]} ${cl.turn[1]} ${cl.turn[2]})`);
      const ann = sv("g", { class: "ann" }, clean);
      for (const a of cl.annotation) sv("path", { class: a.centre ? "centre" : "", d: a.d }, ann);
      const part = sv("g", { class: "part" }, clean);
      for (const path of cl.outline) outline.push(sv("path", { d: path }, part));
      sheet.classList.add("is-tracing", "is-clean");
      say(cl.annotation.length ? "Dimension and centre lines set aside, corners closed, edges squared"
        : "Corners closed, edges squared");
      note("Cleaned up", plural(cl.outline.length, "part edge") +
        (cl.annotation.length ? `, ${plural(cl.annotation.length, "other line")} set aside` : " kept"));
      await pause(700);
    }

    // ---------------------------------------------------------- 4. sizes onto the lines
    function dimensionLine(g, a, b) {
      const unit = page.page[0] / sheet.clientWidth;
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, s = 9 * unit, w = 3 * unit;
      const head = (tip, dir) => sv("path", { class: "arrow", d: d([tip,
        [tip[0] - dir * ux * s - uy * w, tip[1] - dir * uy * s + ux * w],
        [tip[0] - dir * ux * s + uy * w, tip[1] - dir * uy * s - ux * w]]) + "Z" }, g);
      const line = sv("path", {}, g);
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      return {
        grow: (k) => line.setAttribute("d", d(mix([mid, mid], [a, b], k))),
        ends: () => { head(a, -1); head(b, 1); },
        mid,
      };
    }

    async function matched(g, m) {
      for (const k of m.prims) outline[k]?.classList.add("is-hit");
      let target = m.anchor, line = null;
      const unit = page.page[0] / sheet.clientWidth;
      if (m.a !== undefined) { // a width or a height: two extension lines and a dimension line
        const x = m.kind === "span_x";
        const at = x ? m.anchor[1] : m.anchor[0];
        const pt = (along, across) => (x ? [along, across] : [across, along]);
        const over = (from) => at + Math.sign(at - from || 1) * 7 * unit;
        const ext = [[pt(m.a, m.from[0]), pt(m.a, over(m.from[0]))], [pt(m.b, m.from[1]), pt(m.b, over(m.from[1]))]];
        const exts = ext.map(() => sv("path", { class: "ext" }, g));
        await tween(220, (t) => ext.forEach(([p, q], i) => exts[i].setAttribute("d", d([p, mix([p], [q], ease(t))[0]]))));
        line = dimensionLine(g, pt(m.a, at), pt(m.b, at));
        target = line.mid;
        await tween(260, (t) => line.grow(ease(t)));
        line.ends();
      } else if (m.r !== undefined) { // a hole or an arc: a leader onto its rim
        const dx = m.anchor[0] - m.c[0], dy = m.anchor[1] - m.c[1], L = Math.hypot(dx, dy) || 1;
        const rim = [m.c[0] + (dx / L) * m.r, m.c[1] + (dy / L) * m.r];
        const lead = sv("path", {}, g);
        await tween(300, (t) => lead.setAttribute("d", d([m.anchor, mix([m.anchor], [rim], ease(t))[0]])));
        const a = 9 * unit, w = 3 * unit, side = L > m.r ? 1 : -1, ux = (-dx / L) * side, uy = (-dy / L) * side;
        sv("path", { class: "arrow", d: d([rim, [rim[0] - ux * a - uy * w, rim[1] - uy * a + ux * w],
          [rim[0] - ux * a + uy * w, rim[1] - uy * a - ux * w]]) + "Z" }, g);
      } else if (m.ring) { // a pitch circle through a ring of holes
        const [cx, cy, r] = m.ring;
        const round = Array.from({ length: 73 }, (_, i) =>
          [cx + r * Math.cos((i / 72) * Math.PI * 2), cy + r * Math.sin((i / 72) * Math.PI * 2)]);
        const circle = sv("path", { class: "pitch" }, g);
        await tween(500, (t) => circle.setAttribute("d", d(upTo(round, lengthOf(round) * ease(t)))));
      }
      return target;
    }

    // where a size tag comes to rest: on its dimension line, stepping aside if another is there
    const taken = [];
    function settle(tag, x, y) {
      const w = tag.offsetWidth, ht = tag.offsetHeight;
      const hits = (cy) => taken.some(([ax, ay, aw, ah]) => Math.abs(ax - x) < (aw + w) / 2 + 2 && Math.abs(ay - cy) < (ah + ht) / 2 + 2);
      let cy = y;
      for (let k = 1; k <= 6 && hits(cy); k++) cy = y + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (ht + 3);
      taken.push([x, cy, w, ht]);
      return cy;
    }
    // the corner of the sheet with the least drawn in it, for the scale stamp
    function emptyCorner() {
      const [W, H] = page.page;
      const pts = (events.get("strokes")?.strokes || []).flatMap((s) => s.fit)
        .concat((events.get("labels")?.labels || []).filter((l) => l.box).flatMap((l) => [[l.box[0], l.box[1]], [l.box[2], l.box[3]]]));
      const corners = { bl: (p) => p[0] < W * 0.34 && p[1] > H * 0.78, br: (p) => p[0] > W * 0.66 && p[1] > H * 0.78,
        tl: (p) => p[0] < W * 0.34 && p[1] < H * 0.22, tr: (p) => p[0] > W * 0.66 && p[1] < H * 0.22 };
      return Object.entries(corners).map(([name, inside]) => [name, pts.filter(inside).length]).sort((a, b) => a[1] - b[1])[0][0];
    }

    async function sceneSize() {
      step("size");
      say("Matching each size to the lines it measures");
      const s = await need("sized");
      if (!s || dead || !page) return;
      const [W, H] = page.page;
      const turn = clean.getAttribute("transform");
      const dims = sv("g", { class: "lv-dims" }, clean);
      marks.classList.add("is-faded");
      const [deg, px, py] = (turn?.match(/-?[\d.]+/g) || [0, 0, 0]).map(Number);
      const onPage = ([x, y]) => { // from the straightened frame back to the page
        const t = (deg * Math.PI) / 180;
        return [px + (x - px) * Math.cos(t) - (y - py) * Math.sin(t), py + (x - px) * Math.sin(t) + (y - py) * Math.cos(t)];
      };
      const done = new Set();
      const gap = clamp(900 / Math.max(1, s.matches.length), 30, 170);
      await Promise.all(s.matches.map(async (m, n) => { // each starts a beat after the one before
        await pause(n * gap);
        if (dead) return;
        const g = sv("g", {}, dims);
        const target = onPage(await matched(g, m));
        const tag = tags.get(m.i);
        if (tag) {
          tag.classList.add("is-bound");
          if (!done.has(m.i)) {
            const x = (clamp(target[0] / W, 0.03, 0.97)) * sheet.clientWidth;
            const y = settle(tag, x, clamp(target[1] / H, 0.04, 0.98) * sheet.clientHeight);
            tag.style.left = `${(100 * x) / sheet.clientWidth}%`;
            tag.style.top = `${(100 * y) / sheet.clientHeight}%`;
          }
          done.add(m.i);
        }
        await pause(350);
        for (const k of m.prims) outline[k]?.classList.remove("is-hit");
      }));
      if (dead) return;
      for (const [i, tag] of tags) {
        const st = s.status[i];
        if (st === "bound") tag.classList.add("is-bound"); // also the solver's, which draws no dimension line
        else if (st === "outlier") tag.classList.add("is-outlier");
        else if (st === "unbound") tag.classList.add("is-unmatched");
      }
      const labels = s.status.filter((v) => v !== "rejected").length;
      const bound = s.status.filter((v) => v === "bound").length;
      const stamp = h("div", `lv-stamp at-${emptyCorner()}`, null, sheet);
      if (s.units === "mm") {
        h("b", null, `1 px = ${Number(s.scale.x.toPrecision(3))} mm`, stamp);
        h("span", null, s.scale.given ? "from the scale you gave" : `from ${plural(s.scale.used, "written size")}`, stamp);
        note("Sized in millimetres", labels ? `${bound} of ${labels} sizes matched to a line` : "from your scale");
      } else {
        h("b", null, "Not to scale", stamp);
        h("span", null, "drawn in pixels", stamp);
        note("No size could be applied", "The drawing stays in pixels");
      }
      say(s.units === "mm" ? "Sized" : "No size could be applied, so the drawing stays in pixels");
      await pause(750);
    }

    // ---------------------------------------------------------- 5. the files
    async function sceneWrite() {
      step("write");
      say("Writing the CAD files");
      const w = await need("written");
      if (!w || dead) return;
      sheet.classList.add("is-final");
      await pause(350);
      slips.classList.add("is-out");
      note("Files written", `${w.entities} CAD entities`);
      await pause(1100);
    }

    async function run() {
      sceneWaiting();
      const p = await need("page");
      if (dead) return;
      if (p) {
        await scenePage(p);
        await sceneRead();
        if (dead) return;
        if (!(job.state === "failed" && !events.has("strokes"))) await sceneTrace();
        if (events.has("sized") || !finished) await sceneSize();
        if (events.has("written") || !finished) await sceneWrite();
      } else {
        while (!finished && !dead) await pause(500);
      }
      if (dead) return;
      if (job.state === "failed") { say("Stopped here"); return; }
      step("done");
      for (const li of ruler.querySelectorAll("li")) li.classList.add("is-done");
      say("Done");
      onSettled();
    }

    return {
      feed(list) {
        for (const e of list) events.set(e.type, e.data);
        if (list.length) wake();
      },
      status(next) {
        job = next;
        finished = next.state === "done" || next.state === "failed";
        if (!started) { started = true; run(); }
        else if (next.state === "queued" && !page) say(queueText());
        wake();
      },
      destroy() {
        dead = true;
        clearInterval(timer);
        resized.disconnect();
        wake();
      },
    };
  }

  return { create };
})();
