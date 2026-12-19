/* What an AI sees of INFINITO (landing/red/): the memory as a network, the tools as nodes, panels born from them.
   Data in herramientas.js. Plain script, no modules, nothing from other sites: it runs under script-src 'self' and
   also opened as a file. The portal draws a person's own memory with this same file (src/infinito3/remote_red.py,
   whose copy in assets/ a test keeps equal): there the data comes as JSON in <script type="application/json"
   id="red-data">, each family brings its real items, and this script only ever writes them as text. The breathing of the nodes came first and sets the tone: everything else is built around it.
   With "reduce motion" on, the network still breathes and what a click starts still plays (as on the landing);
   only the slide of the cascade goes. */
(function () {
  "use strict";

  var DATA = window.INFINITO_RED, given = document.getElementById("red-data");
  if (!DATA && given) { try { DATA = JSON.parse(given.textContent); } catch (err) { DATA = null; } }
  var canvas = document.querySelector(".net");
  if (!DATA || !canvas || !canvas.getContext) return;
  // The words of the panels; the portal sends them in the person's language.
  var WORDS = { close: "cerrar", closeLabel: "Cerrar ", toolNote: "Lo que la IA lee de esta herramienta", access: "Acceso",
                family: "Familia", reach: "Alcanza", points: " puntos de la red", via: "vía ", of: " de ", open: "Abrir" };
  Object.keys(DATA.words || {}).forEach(function (k) { WORDS[k] = DATA.words[k]; });

  var ctx = canvas.getContext("2d");
  var NODE = 4;          // node diameter, CSS px at zoom 1
  var HALO = 12;         // halo diameter
  var BAR = 40;          // bottom bar height
  var ZMIN = 0.5, ZMAX = 2;
  var MAX_PANELS = 3;
  var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  var EASE = "cubic-bezier(.22, .8, .24, 1)";
  var MORPH = "cubic-bezier(.45, .05, .2, 1)";   // even enough that the panel is seen growing out of its node
  var RGB = { content: [190, 207, 236], tool: [238, 243, 255], recall: [245, 181, 68], status: [34, 211, 238],
              apps: [167, 139, 250], dispositivos: [52, 211, 153] };
  var EDGE = "150, 168, 198";

  /* ---------- the network, the same on every visit (seeded) ---------- */

  function seeded(seed) {
    return function () {
      seed = seed + 0x6D2B79F5 | 0;
      var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  var rand = seeded(DATA.seed || 1);
  function gauss() { return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); }
  function pick(list) { return list[Math.floor(rand() * list.length)]; }

  var W = 0, H = 0, dpr = 1;
  var nodes = [], edges = [], byTool = {}, families = DATA.families;
  // Apps and devices are sections of their own: their nodes are not tools but who and what writes in the memory.
  var SECTIONS = DATA.sections || {}, memberInfo = {};
  Object.keys(SECTIONS).forEach(function (id) {
    SECTIONS[id].items.forEach(function (item) { memberInfo[item.name] = { item: item, section: id }; });
  });
  function family(id) { return families.find(function (f) { return f.id === id; }); }

  function measure() {
    W = window.innerWidth; H = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }

  function build() {
    var aspect = Math.max(0.55, Math.min(2.2, W / Math.max(1, H - BAR)));
    var centers = families.map(function (fam, i) {
      var r = 18 * Math.sqrt(fam.size);
      if (i === 0) return { x: gauss() * 20, y: gauss() * 14, r: r };
      var a = (i - 1) / (families.length - 1) * Math.PI * 2 - Math.PI / 2 + (rand() - 0.5) * 0.35;
      var d = 1 + (rand() - 0.5) * 0.3;
      return { x: Math.cos(a) * 330 * aspect * d, y: Math.sin(a) * 330 * d, r: r };
    });
    for (var it = 0; it < 240; it++) {           // push clusters apart until they no longer overlap
      for (var i = 0; i < centers.length; i++) {
        for (var j = i + 1; j < centers.length; j++) {
          var a = centers[i], b = centers[j];
          var dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, need = a.r + b.r + 34;
          if (d < need) {
            var push = (need - d) / 2 / d;
            if (i !== 0) { a.x -= dx * push; a.y -= dy * push; }
            b.x += dx * push; b.y += dy * push;
          }
        }
      }
    }

    families.forEach(function (fam, f) {
      var c = centers[f], lobes = [], own = [];
      // Real items gather by their group (a memory's client, say): one lobe each for the first five, one for the rest.
      var groups = [];
      (fam.items || []).forEach(function (item) { if (groups.indexOf(item.g || "") < 0) groups.push(item.g || ""); });
      var count = fam.items ? Math.max(1, Math.min(groups.length, 6)) : 2 + Math.floor(rand() * 2);
      for (var l = 0; l < count; l++) {
        if (!fam.items || count === 1) lobes.push({ x: c.x + gauss() * c.r * 0.32, y: c.y + gauss() * c.r * 0.32 });
        else {
          var la = l / count * Math.PI * 2 + rand() * 0.5;
          lobes.push({ x: c.x + Math.cos(la) * c.r * 0.5, y: c.y + Math.sin(la) * c.r * 0.5 });
        }
      }
      function lobeOf(item) { return lobes[Math.min(groups.indexOf(item.g || ""), count - 1)]; }
      function place(minD, spread, at) {
        for (var tries = 0; tries < 60; tries++) {
          var lobe = at || pick(lobes);
          var x = lobe.x + gauss() * c.r * spread, y = lobe.y + gauss() * c.r * spread;
          if (Math.hypot(x - c.x, y - c.y) > c.r * 1.25) continue;
          var ok = own.every(function (n) { return Math.hypot(n.x - x, n.y - y) >= (n.hub ? Math.max(minD, 22) : minD); });
          if (ok || tries === 59) return { x: x, y: y };
        }
      }
      var hubs = fam.tools || fam.members, via = fam.tools ? fam.tools[0] : fam.section;
      hubs.forEach(function (name, t) {
        var p = t === 0 ? { x: c.x + gauss() * 6, y: c.y + gauss() * 6 } : place(26, 0.3), node;
        if (fam.tools) node = makeNode(p, f, name, name, null, RGB[(DATA.tools[name] || {}).panel] || RGB.tool);
        else { node = makeNode(p, f, null, fam.section, null, RGB[fam.section] || RGB.tool); node.member = name; }
        node.hub = true;
        byTool[name] = node; own.push(node);
      });
      if (fam.items) fam.items.forEach(function (item) {
        var q = place(15, fam.items.length > 40 ? 0.3 : 0.4, lobeOf(item)), n = makeNode(q, f, null, via, item.k, RGB.content);
        n.item = item;
        own.push(n);
      });
      else for (var k = hubs.length; k < fam.size; k++) {
        var q = place(15, 0.4);
        own.push(makeNode(q, f, null, via, pick(fam.kinds), RGB.content));
      }
      fam.nodes = own;
      fam.center = c;
    });

    var seen = {};
    function link(a, b) {
      if (a === b) return;
      var key = a.i < b.i ? a.i + "-" + b.i : b.i + "-" + a.i;
      if (seen[key]) return;
      seen[key] = true;
      edges.push({ a: a, b: b, e: 0, e2: 0, te: 0, te2: 0 });
      a.adj.push(b); b.adj.push(a);
    }
    function nearest(from, list, n) {
      return list.filter(function (x) { return x !== from; })
        .sort(function (p, q) { return dist(from, p) - dist(from, q); }).slice(0, n);
    }
    families.forEach(function (fam) {
      var content = fam.nodes.filter(function (n) { return !n.hub; });
      fam.nodes.forEach(function (n) {
        nearest(n, fam.nodes, n.hub ? 1 : 2).forEach(function (m) { link(n, m); });
      });
      (fam.tools || fam.members).forEach(function (name, t) {
        var many = !fam.tools ? 1 + Math.floor(rand() * 2) : t === 0 ? 7 : 3 + Math.floor(rand() * 3);
        var tool = byTool[name], near = nearest(tool, content, 12);
        for (var k = 0; k < many && near.length; k++) link(tool, near.splice(Math.floor(rand() * near.length), 1)[0]);
      });
    });
    // Neighbouring clusters touch where they are closest.
    for (var i = 0; i < families.length; i++) {
      for (var j = i + 1; j < families.length; j++) {
        var A = families[i], B = families[j];
        if (dist(A.center, B.center) > A.center.r + B.center.r + 170) continue;
        var best = null;
        A.nodes.forEach(function (p) { B.nodes.forEach(function (q) { if (!best || dist(p, q) < dist(best[0], best[1])) best = [p, q]; }); });
        if (best) link(best[0], best[1]);
      }
    }
    // recall reaches into every family; overview watches the hubs that carry open work.
    var recall = byTool.recall, overview = byTool.overview;
    families.forEach(function (fam) {
      if (recall && fam.id !== "memoria" && fam.id !== "boveda") {
        nearest(recall, fam.nodes.filter(function (n) { return !n.hub; }), 1).forEach(function (m) { link(recall, m); });
      }
    });
    if (overview) ["recall", "task_list", "cognition_follow_ups", "company_recall"]
      .forEach(function (name) { if (byTool[name]) link(overview, byTool[name]); });
    if (byTool.people_tag_photo && family("fotos")) nearest(byTool.people_tag_photo, family("fotos").nodes, 2).forEach(function (m) { link(byTool.people_tag_photo, m); });
    // Each app signed memories of its own; overview lists every app with its last activity.
    var apps = family("apps"), memory = family("memoria");
    // With real memories, an app reaches the last three it signed, and none it did not.
    if (apps && memory) apps.members.forEach(function (name) {
      var content = memory.nodes.filter(function (n) { return !n.hub; });
      var signed = content.filter(function (n) { return n.item && n.item.a === name; }).slice(0, 3);
      (signed.length || memory.items ? signed : nearest(byTool[name], content, 1)).forEach(function (m) { link(byTool[name], m); });
      if (overview) link(overview, byTool[name]);
    });
    // Each device is reached through the tools that read what it saw.
    Object.keys(memberInfo).forEach(function (name) {
      (memberInfo[name].item.tools || []).forEach(function (tool) { if (byTool[tool] && byTool[name]) link(byTool[name], byTool[tool]); });
    });

    // World bounds, to fit the network to the screen.
    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    nodes.forEach(function (n) { minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x); minY = Math.min(minY, n.y); maxY = Math.max(maxY, n.y); });
    world = { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, w: maxX - minX + 60, h: maxY - minY + 60 };
  }

  function makeNode(p, fam, tool, via, kind, rgb) {
    var n = {
      i: nodes.length, x: p.x, y: p.y, fam: fam, tool: tool, via: via, kind: kind, rgb: rgb, adj: [],
      period: 3 + rand() * 2, phase: rand() * Math.PI * 2,     // breathing: 3–5 s, out of step with the others
      s: 1, f: 1, g: 0, h: 0, ts: 1, tf: 1, tg: 0, th: 0, pulse: -9, open: false
    };
    nodes.push(n);
    return n;
  }
  function dist(p, q) { return Math.hypot(p.x - q.x, p.y - q.y); }

  /* ---------- camera: drag, wheel zoom 0.5–2, a short inertia ---------- */

  var world, fit = 1;
  var cam = { x: 0, y: 0, z: 1, tz: 1, ax: 0, ay: 0 };
  function scale() { return fit * cam.z; }
  function centerX() { return W / 2; }
  function centerY() { return (H - BAR) / 2; }
  function toScreen(n) { var s = scale(); return { x: (n.x - cam.x) * s + centerX(), y: (n.y - cam.y) * s + centerY() }; }
  function refit() {
    fit = Math.min(W / world.w, (H - BAR) / world.h);
    if (W < 700) fit = Math.max(fit, 0.62);
  }
  function zoomAt(z, ax, ay) {
    var s0 = scale();
    var wx = cam.x + (ax - centerX()) / s0, wy = cam.y + (ay - centerY()) / s0;
    cam.z = z;
    var s1 = scale();
    cam.x = wx - (ax - centerX()) / s1; cam.y = wy - (ay - centerY()) / s1;
  }

  /* ---------- breathing and drawing ---------- */

  var sprites = {};
  function haloSprite(rgb) {
    var key = rgb.join(",");
    if (sprites[key]) return sprites[key];
    var c = document.createElement("canvas"), size = 64;
    c.width = c.height = size;
    var g = c.getContext("2d"), grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    grad.addColorStop(0, "rgba(" + key + ",0.85)");
    grad.addColorStop(0.28, "rgba(" + key + ",0.38)");
    grad.addColorStop(0.62, "rgba(" + key + ",0.10)");
    grad.addColorStop(1, "rgba(" + key + ",0)");
    g.fillStyle = grad; g.fillRect(0, 0, size, size);
    return (sprites[key] = c);
  }

  // Opacity only, nothing moves: it keeps breathing with "reduce motion" on, like the landing's ambient light.
  function breath(n, t) {
    return 0.7 + 0.1 * Math.sin(t * Math.PI * 2 / n.period + n.phase);   // 60 % – 80 %
  }

  var last = 0, dim = 0, tdim = 0, inertia = null;
  function frame(now) {
    var dt = Math.min(0.05, Math.max(0, (now - last) / 1000)), t = now / 1000;
    last = now;
    var k = 1 - Math.exp(-dt / 0.055);       // ~200 ms to settle: a soft ease-out

    if (inertia) {
      var u = (now - inertia.t0) / 200;
      if (u >= 1) inertia = null;
      else {
        var f = (1 - u) * (1 - u), s0 = scale();
        cam.x -= inertia.vx * f * dt * 1000 / s0; cam.y -= inertia.vy * f * dt * 1000 / s0;
      }
    }
    if (Math.abs(cam.tz - cam.z) > 1e-4) zoomAt(cam.z + (cam.tz - cam.z) * (1 - Math.exp(-dt / 0.07)), cam.ax, cam.ay);

    dim += (tdim - dim) * k;
    nodes.forEach(function (n) {
      n.s += (n.ts - n.s) * k; n.f += (n.tf - n.f) * k; n.g += (n.tg - n.g) * k; n.h += (n.th - n.h) * k;
    });
    edges.forEach(function (e) { e.e += (e.te - e.e) * k; e.e2 += (e.te2 - e.e2) * k; });

    draw(t);
    requestAnimationFrame(frame);
  }

  function draw(t) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var s = scale(), ox = centerX() - cam.x * s, oy = centerY() - cam.y * s;
    var size = Math.sqrt(cam.z), pad = 40;

    // Edges: the calm ones in one stroke, the lit ones one by one.
    var base = 0.2 - 0.12 * dim;
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(" + EDGE + "," + base.toFixed(3) + ")";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    var lit = [];
    edges.forEach(function (e) {
      if (e.e > 0.004 || e.e2 > 0.004) { lit.push(e); return; }
      ctx.moveTo(e.a.x * s + ox, e.a.y * s + oy); ctx.lineTo(e.b.x * s + ox, e.b.y * s + oy);
    });
    ctx.stroke();
    lit.forEach(function (e) {
      var a = base + (0.2 - base) * e.e2;
      a = a + (0.6 - a) * e.e;
      ctx.strokeStyle = "rgba(" + EDGE + "," + a.toFixed(3) + ")";
      ctx.lineWidth = 1.5 + 0.5 * e.e;
      ctx.beginPath();
      ctx.moveTo(e.a.x * s + ox, e.a.y * s + oy); ctx.lineTo(e.b.x * s + ox, e.b.y * s + oy);
      ctx.stroke();
    });

    // Nodes: a halo, then the dot.
    nodes.forEach(function (n) {
      var x = n.x * s + ox, y = n.y * s + oy;
      if (x < -pad || y < -pad || x > W + pad || y > H + pad) return;
      var u = (t - n.pulse) / 0.45, pulse = u >= 0 && u <= 1 ? 1 + Math.sin(Math.PI * u) : 1;
      var sc = Math.max(n.s, pulse) * size;
      var alpha = Math.min(1, Math.max(0, breath(n, t) * n.f + n.g + (pulse > 1 ? (pulse - 1) * 0.5 : 0)));
      var halo = (n.hub ? 0.75 : 0.45) + n.h * 0.55 + (n.open ? 0.45 : 0);
      var hs = HALO * sc * (n.open ? 1.35 : 1);
      ctx.globalAlpha = Math.min(1, alpha * halo);
      ctx.drawImage(haloSprite(n.rgb), x - hs / 2, y - hs / 2, hs, hs);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = "rgb(" + n.rgb.join(",") + ")";
      ctx.beginPath();
      ctx.arc(x, y, NODE / 2 * sc, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
  }

  /* ---------- hover: the node, its edges, two hops of light, the rest dims ---------- */

  var hovered = null, hoverKey = null;
  var tip = document.querySelector(".tip"), tipName = tip.querySelector(".tip-name"), tipSub = tip.querySelector(".tip-sub");

  // target: one node, or every node of a section (key "s:<id>"), lit as one.
  function setHover(target, key) {
    key = key || (target ? "n" + target.i : null);
    if (key === hoverKey) return;
    hoverKey = key;
    var group = !target ? [] : Array.isArray(target) ? target : [target];
    var node = group[0] || null, self = new Set(group), one = new Set(), two = new Set();
    hovered = node;
    group.forEach(function (g) { g.adj.forEach(function (m) { if (!self.has(m)) one.add(m); }); });
    one.forEach(function (m) { m.adj.forEach(function (q) { if (!self.has(q) && !one.has(q)) two.add(q); }); });
    nodes.forEach(function (n) {
      if (!node) { n.ts = 1; n.tf = 1; n.tg = 0; n.th = 0; }
      else if (self.has(n)) { n.ts = 1.5; n.tf = 0; n.tg = 1; n.th = 1; }
      else if (one.has(n)) { n.ts = 1; n.tf = 0; n.tg = 0.95; n.th = 0.6; }
      else if (two.has(n)) { n.ts = 1; n.tf = 1.3; n.tg = 0; n.th = 0.3; }   // lit by 30 %
      else { n.ts = 1; n.tf = 0.57; n.tg = 0; n.th = 0; }                    // the rest, near 40 %
    });
    edges.forEach(function (e) {
      e.te = node && (self.has(e.a) || self.has(e.b)) ? 1 : 0;
      e.te2 = node && !e.te && ((one.has(e.a) && two.has(e.b)) || (one.has(e.b) && two.has(e.a))) ? 1 : 0;
    });
    tdim = node ? 1 : 0;
    canvas.classList.toggle("pointing", !!node);
    barWords.forEach(function (w) { w.classList.toggle("hot", !!node && w.dataset.tool === (node.tool || node.via)); });
    if (!node) { tip.classList.remove("on"); return; }
    var id = node.tool || node.via, info = DATA.tools[id] || {}, section = SECTIONS[id];
    if (group.length > 1) {
      tipName.textContent = section.title;
      tipSub.textContent = section.items.map(function (item) { return item.name; }).join(" · ");
    } else if (node.item) {
      tipName.textContent = short(node.item.t, 72);
      tipSub.textContent = node.item.s || "";
    } else if (node.member) {
      tipName.textContent = node.member;
      tipSub.textContent = section.label + " · " + memberInfo[node.member].item.detail;
    } else {
      tipName.textContent = section ? section.title : id;
      tipSub.textContent = node.tool ? families[node.fam].name + " · " + (DATA.access[info.access] || "") : node.kind;
    }
    tip.hidden = false;
    tip.classList.add("on");
  }

  function short(text, n) { text = String(text || "").replace(/\s+/g, " ").trim(); return text.length > n ? text.slice(0, n - 1) + "…" : text; }

  function placeTip(x, y) {
    var r = tip.getBoundingClientRect(), left = x + 16, top = y + 14;
    if (left + r.width > W - 8) left = x - r.width - 12;
    if (top + r.height > H - BAR - 8) top = y - r.height - 12;
    tip.style.transform = "translate(" + Math.round(left) + "px," + Math.round(top) + "px)";
  }

  function hit(x, y) {
    var best = null, bestD = Math.max(12, 9 * Math.sqrt(cam.z));
    nodes.forEach(function (n) {
      var p = toScreen(n), d = Math.hypot(p.x - x, p.y - y) - (n.hub ? 3 : 0);
      if (d < bestD) { bestD = d; best = n; }
    });
    return best;
  }

  /* ---------- pointer: drag, pinch, click ---------- */

  var pointers = new Map(), drag = null, pinch = null;

  canvas.addEventListener("pointerdown", function (ev) {
    canvas.setPointerCapture(ev.pointerId);
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    inertia = null;
    if (pointers.size === 1) {
      drag = { x0: ev.clientX, y0: ev.clientY, t0: performance.now(), moved: 0, hist: [{ x: ev.clientX, y: ev.clientY, t: performance.now() }] };
    } else if (pointers.size === 2) {
      var p = Array.from(pointers.values());
      pinch = { d: Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) || 1, z: cam.z, mx: (p[0].x + p[1].x) / 2, my: (p[0].y + p[1].y) / 2 };
      if (drag) drag.moved = 99;
    }
  });

  canvas.addEventListener("pointermove", function (ev) {
    var prev = pointers.get(ev.pointerId);
    if (!prev) {
      if (ev.pointerType === "mouse") { setHover(hit(ev.clientX, ev.clientY)); if (hovered) placeTip(ev.clientX, ev.clientY); }
      return;
    }
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pinch && pointers.size >= 2) {
      var p = Array.from(pointers.values());
      var d = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) || 1, mx = (p[0].x + p[1].x) / 2, my = (p[0].y + p[1].y) / 2;
      var s0 = scale();
      cam.x -= (mx - pinch.mx) / s0; cam.y -= (my - pinch.my) / s0;
      pinch.mx = mx; pinch.my = my;
      var z = clamp(pinch.z * d / pinch.d, ZMIN, ZMAX);
      zoomAt(z, mx, my); cam.tz = z;
      return;
    }
    if (!drag) return;
    var dx = ev.clientX - prev.x, dy = ev.clientY - prev.y, s = scale();
    drag.moved += Math.abs(dx) + Math.abs(dy);
    if (drag.moved > 4) {
      canvas.classList.add("dragging");
      setHover(null);
      cam.x -= dx / s; cam.y -= dy / s;
    }
    var now = performance.now();
    drag.hist.push({ x: ev.clientX, y: ev.clientY, t: now });
    while (drag.hist.length > 2 && now - drag.hist[0].t > 90) drag.hist.shift();
  });

  function release(ev) {
    if (!pointers.has(ev.pointerId)) return;
    pointers.delete(ev.pointerId);
    if (pointers.size < 2) pinch = null;
    if (pointers.size > 0 || !drag) return;
    canvas.classList.remove("dragging");
    var d = drag;
    drag = null;
    if (ev.type === "pointercancel") return;
    if (d.moved <= 4 && performance.now() - d.t0 < 600) {
      var node = hit(ev.clientX, ev.clientY);
      if (node) openPanel(node.item ? null : node.tool || node.via, node);
      if (ev.pointerType !== "mouse") setHover(null);
      return;
    }
    var h = d.hist, a = h[0], b = h[h.length - 1], span = b.t - a.t;
    if (span > 0 && performance.now() - b.t < 80) {
      inertia = { vx: (b.x - a.x) / span, vy: (b.y - a.y) / span, t0: performance.now() };
    }
  }
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", function (ev) { if (ev.pointerType === "mouse" && !drag) setHover(null); });

  canvas.addEventListener("wheel", function (ev) {
    ev.preventDefault();
    var step = ev.deltaMode === 1 ? ev.deltaY * 0.05 : ev.deltaY * 0.0016;
    cam.tz = clamp(cam.tz * Math.exp(-step), ZMIN, ZMAX);
    cam.ax = ev.clientX; cam.ay = ev.clientY;
  }, { passive: false });

  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

  /* ---------- panels: born from their node, at most three, stacked 30 px apart ---------- */

  var layer = document.querySelector(".panels");
  var panels = [], zTop = 1;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // tool: a tool or a section by name; with none, the real item of fromNode (a memory, a task…).
  function openPanel(tool, fromNode) {
    var item = !tool && fromNode ? fromNode.item : null;
    var info = DATA.tools[tool], section = SECTIONS[tool];
    var node = item ? fromNode : byTool[tool] || fromNode || (section && section.items[0] && byTool[section.items[0].name]);
    if ((!item && !info && !section) || !node) return;
    tip.classList.remove("on");          // the panel takes over from the tooltip
    node.pulse = performance.now() / 1000;
    var key = item ? "item:" + node.i : tool;
    var same = panels.find(function (p) { return p.tool === key; });
    if (same) { focusPanel(same); return; }
    if (panels.length >= MAX_PANELS) closePanel(panels[0]);

    var kind = item ? "item" : section ? "section" : info.panel || "tool";
    var title = item ? item.h || families[node.fam].name : section ? section.title : tool;
    var root = el("section", "panel " + kind + (section ? " " + tool : ""));
    root.setAttribute("role", "region");
    root.setAttribute("aria-label", title);
    var head = el("div", "panel-head");
    head.appendChild(el("h2", "panel-name", title));
    var close = el("button", "panel-close", WORDS.close);
    close.type = "button";
    close.setAttribute("aria-label", WORDS.closeLabel + title);
    head.appendChild(close);
    root.appendChild(head);
    var body = el("div", "panel-body");
    var items = kind === "item" ? itemBody(root, body, item) : kind === "recall" ? recallBody(root, body)
      : kind === "status" ? statusBody(root, body) : kind === "section" ? sectionBody(root, body, section)
      : toolBody(root, body, tool, info);
    root.appendChild(body);

    var rec = { tool: key, el: root, node: node, kind: kind };
    close.addEventListener("click", function () { closePanel(rec); });
    root.addEventListener("pointerdown", function () { focusPanel(rec); });
    panels.push(rec);
    node.open = true;
    layer.appendChild(root);
    layout(rec);
    focusPanel(rec);
    syncBar();

    // The morph: from a dot on the node to the full panel, 400 ms.
    var r = root.getBoundingClientRect(), p = toScreen(node);
    p.x = clamp(p.x, 0, W); p.y = clamp(p.y, 0, H - BAR);
    var delay = 90, grow = 400;
    if (root.animate) {
      root.animate([
        { transform: "translate(" + (p.x - r.left - 6) + "px," + (p.y - r.top - 6) + "px) scale(" + 12 / r.width + "," + 12 / r.height + ")", borderRadius: "50%", opacity: 0.4 },
        { transform: "none", borderRadius: "8px", opacity: 1 }
      ], { duration: grow, delay: delay, easing: MORPH, fill: "backwards" });
    }
    // Then the content, one by one, 100 ms apart, from the top.
    var start = delay + grow;
    items.forEach(function (item, i) { reveal(item, start + i * (kind === "status" ? 60 : 100)); });
    if (kind === "status") measureLive(root, start);
  }

  function reveal(item, delay) {
    if (!item.animate) { item.classList.remove("in"); return; }
    var from = reduce ? "none" : "translateY(20px)";        // with "reduce motion", a fade without the slide
    var a = item.animate([{ opacity: 0, transform: from }, { opacity: 1, transform: "none" }],
      { duration: 380, delay: delay, easing: EASE, fill: "forwards" });
    a.onfinish = function () { item.classList.remove("in"); a.cancel(); };
  }

  function recallBody(root, body) {
    var cfg = DATA.recall;
    root.insertBefore(el("p", "panel-call", cfg.call), null);
    root.appendChild(el("p", "panel-note", cfg.note));
    return cfg.cards.map(function (c) {
      var card = el("div", "card in");
      card.tabIndex = 0;
      card.setAttribute("role", "button");
      card.setAttribute("aria-expanded", "false");
      card.appendChild(el("h3", "card-title", c.title));
      card.appendChild(el("p", "card-text", c.body));
      var more = el("div", "card-more"), wrap = el("div"), full = el("div", "card-full");
      c.full.forEach(function (line) { full.appendChild(el("p", null, line)); });
      var go = c.href && anchor(c.href, c.go || WORDS.open);
      if (go) { var row = el("p", "card-go"); row.appendChild(go); full.appendChild(row); }
      wrap.appendChild(full); more.appendChild(wrap); card.appendChild(more);
      card.appendChild(el("p", "card-when", c.when));
      function toggle() { card.setAttribute("aria-expanded", card.getAttribute("aria-expanded") === "true" ? "false" : "true"); }
      card.addEventListener("click", function (ev) { if (!full.contains(ev.target)) toggle(); });
      card.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); toggle(); } });
      body.appendChild(card);
      return card;
    });
  }

  function format(m, v) { return m.of ? v + WORDS.of + m.of : v + (m.unit || "").replace(" ", "\u00a0"); }

  function statusBody(root, body) {
    var cfg = DATA.status;
    root.appendChild(el("p", "panel-call", cfg.call));
    root.appendChild(el("p", "panel-note", cfg.note));
    var list = el("ul", "metrics");
    var items = cfg.metrics.map(function (m) {
      var li = el("li", "metric in"), row = el("div", "metric-row");
      row.appendChild(el("span", "metric-label", m.label));
      var value = el("span", "metric-value", format(m, 0));
      row.appendChild(value);
      var track = el("div", "metric-bar"), fill = el("div", "metric-fill");
      track.appendChild(fill); li.appendChild(row); li.appendChild(track);
      li._metric = { m: m, value: value, fill: fill, part: Math.min(1, m.value / (m.of || m.max || 100)) };
      list.appendChild(li);
      return li;
    });
    body.appendChild(list);
    return items;
  }

  // Bars sweep left to right in 800 ms and the figures count up with them, as if measured right now.
  function measureLive(root, delay) {
    var rows = Array.from(root.querySelectorAll(".metric")).map(function (li) { return li._metric; });
    var t0 = performance.now() + delay, D = 800;
    rows.forEach(function (r) { r.fill.style.transform = "scaleX(0)"; });
    function tick(now) {
      var u = clamp((now - t0) / D, 0, 1), e = 1 - Math.pow(1 - u, 3);
      rows.forEach(function (r) {
        r.fill.style.transform = "scaleX(" + (r.part * e).toFixed(4) + ")";
        r.value.textContent = format(r.m, Math.round(r.m.value * e));
      });
      if (u < 1 && root.isConnected) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // Apps and devices: who and what writes in the memory, each with a dot that breathes like the network.
  function sectionBody(root, body, section) {
    root.appendChild(el("p", "panel-call", section.call));
    root.appendChild(el("p", "panel-note", section.note));
    var list = el("ul", "links");
    var items = section.items.map(function (item, i) {
      var li = el("li", "link in" + (item.stale ? " stale" : "")), dot = el("span", "link-dot"), main = el("div", "link-main");
      dot.setAttribute("aria-hidden", "true");
      dot.style.animationDuration = (3 + (i * 0.7) % 2).toFixed(1) + "s";
      dot.style.animationDelay = (-i * 0.9).toFixed(1) + "s";
      main.appendChild(el("span", "link-name", item.name));
      main.appendChild(el("span", "link-detail", item.detail));
      if (item.tools && item.tools.length) main.appendChild(el("span", "link-tools", WORDS.via + item.tools.join(" · ")));
      li.appendChild(dot); li.appendChild(main); li.appendChild(el("span", "link-when", item.when));
      list.appendChild(li);
      return li;
    });
    body.appendChild(list);
    if (section.footer) { var foot = el("p", "panel-foot in", section.footer); body.appendChild(foot); items.push(foot); }
    return items;
  }

  function toolBody(root, body, tool, info) {
    var fam = families[byTool[tool].fam];
    root.appendChild(el("p", "panel-call", info.signature));
    root.appendChild(el("p", "panel-note", WORDS.toolNote));
    var text = el("p", "sheet-text in", info.text);
    body.appendChild(text);
    return [text].concat(sheet(body, [[WORDS.access, DATA.access[info.access] || info.access], [WORDS.family, fam.name],
      [WORDS.reach, byTool[tool].adj.length + WORDS.points]]));
  }

  function sheet(body, pairs) {
    var list = el("dl", "sheet"), items = [];
    pairs.forEach(function (pair) {
      var row = el("div", "sheet-row in");
      row.appendChild(el("dt", null, pair[0])); row.appendChild(el("dd", null, pair[1]));
      list.appendChild(row); items.push(row);
    });
    body.appendChild(list);
    return items;
  }

  // A real item of the portal: its whole text, what it is, and a way to it in the portal. Text only, never HTML.
  function itemBody(root, body, item) {
    if (item.s) root.appendChild(el("p", "panel-note", item.s));
    var text = el("p", "sheet-text item-text in", item.t), items = [text];
    body.appendChild(text);
    items = items.concat(sheet(body, item.rows || []));
    var go = item.href && anchor(item.href, item.go || WORDS.open);
    if (go) { var foot = el("p", "panel-foot in"); foot.appendChild(go); body.appendChild(foot); items.push(foot); }
    return items;
  }

  // The only links the script makes: to the person's own portal, never elsewhere.
  function anchor(href, text) {
    if (!/^\/memory(\?|$)/.test(String(href))) return null;
    var a = el("a", "panel-link", text);
    a.href = href;
    return a;
  }

  function closePanel(rec) {
    var i = panels.indexOf(rec);
    if (i < 0) return;
    panels.splice(i, 1);
    rec.node.open = false;
    rec.el.classList.add("leaving");
    var done = function () { rec.el.remove(); };
    if (!rec.el.animate) done();
    else rec.el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, easing: "ease", fill: "forwards" }).onfinish = done;
    layout();
    syncBar();
  }

  function focusPanel(rec) { rec.el.style.zIndex = String(++zTop); }

  // Newest in front; each older one 30 px further out so its border shows. On a phone they stack downwards.
  function layout(fresh) {
    var narrow = W < 700;
    panels.forEach(function (rec, i) {
      var fromNewest = panels.length - 1 - i;
      if (rec === fresh) rec.el.style.transition = "none";
      if (narrow) {
        rec.el.style.removeProperty("right");
        var top = 16 + i * 30;
        rec.el.style.top = top + "px";
        rec.el.style.setProperty("--top", top + "px");
      } else {
        rec.el.style.removeProperty("top");
        rec.el.style.right = 32 + fromNewest * 30 + "px";
      }
      if (rec === fresh) { void rec.el.offsetWidth; rec.el.style.removeProperty("transition"); }
    });
  }

  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape") return;
    if (bar.classList.contains("menu")) { toggleMenu(false); return; }
    var top = panels.slice().sort(function (a, b) { return Number(b.el.style.zIndex) - Number(a.el.style.zIndex); })[0];
    if (top) closePanel(top);
  });

  /* ---------- the bar: tool names, nothing else; a menu on phones ---------- */

  var bar = document.querySelector(".bar"), list = document.querySelector(".bar-tools");
  var toggle = document.querySelector(".bar-toggle"), barWords = [];

  var sections = DATA.barSections || [];
  DATA.bar.concat(sections.length ? ["|"] : [], sections).forEach(function (tool) {
    if (tool === "|") { var sep = el("li", "bar-sep"); sep.setAttribute("aria-hidden", "true"); list.appendChild(sep); return; }
    if (!DATA.tools[tool] && !SECTIONS[tool]) return;
    var cls = SECTIONS[tool] ? "section " + tool : DATA.tools[tool].panel || "tool";
    var li = el("li", (DATA.barMinor || []).indexOf(tool) >= 0 ? "minor" : null);   // hidden when the bar is short of room
    var b = el("button", "tool-word " + cls, SECTIONS[tool] ? SECTIONS[tool].title : tool);
    b.type = "button";
    b.dataset.tool = tool;
    b.addEventListener("click", function () {
      openPanel(tool);
      if (W < 700) { toggleMenu(false); b.blur(); setHover(null); }   // a tap focuses the word: no tooltip left behind
    });
    b.addEventListener("pointerenter", function (ev) { if (ev.pointerType === "mouse") hoverFromBar(tool); });
    b.addEventListener("pointerleave", function () { setHover(null); });
    b.addEventListener("focus", function () { hoverFromBar(tool); });
    b.addEventListener("blur", function () { setHover(null); });
    li.appendChild(b); list.appendChild(li); barWords.push(b);
  });

  function hoverFromBar(tool) {
    var section = SECTIONS[tool];
    var node = section ? section.items[0] && byTool[section.items[0].name] : byTool[tool];
    if (!node) return;
    if (section) setHover(section.items.map(function (item) { return byTool[item.name]; }).filter(Boolean), "s:" + tool);
    else setHover(node);
    var p = toScreen(node);
    placeTip(clamp(p.x, 8, W - 8), clamp(p.y, 8, H - BAR - 8));
  }

  function syncBar() {
    barWords.forEach(function (w) { w.classList.toggle("open", panels.some(function (p) { return p.tool === w.dataset.tool; })); });
  }

  function toggleMenu(on) {
    bar.classList.toggle("menu", on);
    toggle.setAttribute("aria-expanded", on ? "true" : "false");
  }
  toggle.addEventListener("click", function () { toggleMenu(!bar.classList.contains("menu")); });

  /* ---------- start ---------- */

  measure();
  build();
  refit();
  cam.x = world.cx; cam.y = world.cy;
  window.addEventListener("resize", function () { measure(); refit(); layout(); });
  requestAnimationFrame(function (now) { last = now; frame(now); });

  // ?recall, ?overview, ?apps, ?dispositivos…: open that panel on arrival.
  var ask = decodeURIComponent(location.search.slice(1)).split("&")[0];
  if (DATA.tools[ask] || SECTIONS[ask]) setTimeout(function () { openPanel(ask); }, 700);
})();
