// A Day in Chang’an. Stop the film anywhere and walk in from that exact camera position; go back to the film from the nearest frame.
import { walker } from './walk.js';
import { SIGN } from './sign.js';
// Chinese by default; English with ?lang=en, or when it was the last choice
let EN =
  (
    new URLSearchParams(location.search).get('lang') ||
    (() => {
      try {
        return localStorage.lang;
      } catch (e) {}
    })() ||
    'zh'
  ).slice(0, 2) === 'en';
const $ = (s) => document.querySelector(s),
  B = document.body.classList,
  Q = new URLSearchParams(location.search),
  L = (z, e) => (EN ? e : z),
  now = () => performance.now(),
  { PI, sin, cos, tan, atan, atan2, asin, abs, min, max, hypot, sqrt, exp } = Math,
  cl = (x, a = 0, b = 1) => min(b, max(a, x)),
  mix = (a, b, k) => a + (b - a) * k,
  sm = (x) => ((x = cl(x)), x * x * (3 - 2 * x)),
  wrap = (a) => a - 2 * PI * Math.round(a / 2 / PI);
const again = async (u, k = 0) => {
    try {
      const r = await fetch(u);
      if (!r.ok) throw Error(u + ' ' + r.status);
      return r;
    } catch (e) {
      if (k > 2) throw e;
      await new Promise((r) => setTimeout(r, 400 * 3 ** k));
      return again(u, k + 1);
    }
  },
  D = await again('data.json').then((r) => r.json()),
  V = $('#v'),
  C = $('#c'),
  touch = matchMedia('(pointer:coarse)').matches,
  W = walker(C, 'n/');
const T = {
  sub: [
    '公元 750 年前后。一镜到底，随时停下，走进去。',
    'Around AD 750, in one unbroken shot. Stop anywhere and walk in.',
  ],
  play: ['看影片', 'Watch the film'],
  into: ['直接走进西市', 'Walk into the West Market'],
  tip0: ['有声音', 'Sound on'],
  pic: ['存图', 'Save image'],
  lnk: ['复制链接', 'Copy link'],
  line: ['造出你的宇宙，在画布中流动', 'Make your universe. Let it flow on a canvas.'],
  again: ['从头再看', 'Watch again'],
  make: ['做同款', 'Make yours'],
  repo: ['开源', 'Source'],
  hang: ['挂招牌', 'Hang a sign'],
  tongue: ['English', '中文'],
  gift: ['免费领 Claude Code', 'Free Claude Code'],
  giftL: ['免费领 Claude Code，造你自己的城', 'Free Claude Code. Build your own city.'],
};
$('#ttl').innerHTML = await again('title.svg').then((r) => r.text());
const links = ['make', 'repo']
  .filter((k) => D.links[k])
  .map((k) => `<a href="${D.links[k]}" target="_blank" rel="noopener" data-t="${k}"></a>`)
  .join('');
$('#links').innerHTML = links + '<a href="#" id="hang" data-t="hang"></a><a href="#" id="tongue" data-t="tongue"></a>';
$('#links2').innerHTML = `<a href="https://flowith.io" target="_blank" rel="noopener">flowith.io</a>` + links;
// optional giveaway link (links.gift in data.json): large on the opening and closing screens, always at the top right while walking
if (D.links.gift) {
  document.querySelectorAll('.gift').forEach((e) => (e.href = D.links.gift));
  B.add('gifts');
}
const say = () => {
  document.documentElement.lang = EN ? 'en' : 'zh-CN';
  document.title = L('长安的一天', 'A Day in Tang Chang’an');
  document.querySelectorAll('[data-t]').forEach((e) => (e.textContent = L(...T[e.dataset.t])));
  $('#nm').placeholder = L('写上你的店名', 'Name your shop');
};
say();
$('#tongue').onclick = (e) => {
  e.preventDefault();
  poke();
  EN = !EN;
  try {
    localStorage.lang = EN ? 'en' : 'zh';
  } catch (_) {}
  const u = new URL(location.href);
  EN ? u.searchParams.set('lang', 'en') : u.searchParams.delete('lang');
  history.replaceState(null, '', u);
  say();
  hint('');
  ui();
  place = null;
  $('#cap').classList.remove('on');
  caption();
};
const I = {
  play: '<svg viewBox="0 0 18 18"><path d="M4 2l12 7-12 7z"/></svg>',
  pause: '<svg viewBox="0 0 18 18"><path d="M4 2h3.4v14H4zM10.6 2H14v14h-3.4z"/></svg>',
  on: '<svg viewBox="0 0 18 18"><path d="M2 6.5h3L9 3v12l-4-3.500H2zM11.500 6a4 4 0 010 6M13.500 3.800a7 7 0 010 10.400" fill-rule="evenodd"/></svg>',
  off: '<svg viewBox="0 0 18 18"><path d="M2 6.500h3L9 3v12l-4-3.500H2z"/></svg>',
};
// ---- graph of viewpoints ----
const N = D.nodes,
  ids = Object.keys(N),
  nb = {};
for (const i of ids) nb[i] = [];
for (const [a, b] of D.edges) {
  nb[a].push(b);
  nb[b].push(a);
}
W.nodes = N;
const street = (i) => N[i].h < 6,
  dist3 = (a, b) => hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
// ---- the film camera ----
const R = D.route,
  RN = R.p.length / 3,
  pose = (f) => {
    const x = cl(f / R.step, 0, RN - 1.001),
      i = x | 0,
      k = x - i,
      g = (A, m, c) => mix(A[i * m + c], A[i * m + m + c], k);
    return { p: [0, 1, 2].map((c) => g(R.p, 3, c)), yaw: g(R.a, 3, 0), pit: g(R.a, 3, 1), fov: g(R.a, 3, 2) };
  },
  F0 = D.f0,
  FPS = 30,
  LAST = D.last,
  fr = () => V.currentTime * FPS - F0,
  tm = (f) => (f + F0 + 0.5) / FPS;
const rect = () => {
    const w = innerWidth,
      h = innerHeight,
      k = min(w / 16, h / 9);
    return { w: k * 16, h: k * 9 };
  },
  wide = (f) => 2 * atan((tan(f / 2) * innerWidth) / rect().w); // field of view of the film to that of the whole window
// Field of view when standing: about 78 degrees in landscape; portrait is set by height
const rest = () => {
  const a = innerWidth / innerHeight;
  return a > 1 ? 2 * atan(min(tan(0.7), tan(0.52) * a)) : 2 * atan(tan(0.6) * a * 1.02);
};
let mode = 'intro',
  at = null,
  edge = null,
  queue = [],
  k = 0,
  vel = 0,
  eye = [0, 0, 0],
  yaw = 0,
  pit = 0,
  fov = 1.2,
  zoom = 1,
  vy = 0,
  vp = 0,
  glide = null,
  fade = 1,
  seen = 0,
  cam = 0,
  place = null,
  frame0 = 0,
  idle = now(),
  hang = false;
// ---- finding a viewpoint ----
const near = (p, f) => {
  let b,
    c = 1e9;
  for (const i of ids) {
    const n = N[i],
      h = max(3, min(n.h, p[1])),
      d = dist3(n.p, p) / h + (n.side ? 0.6 : 0) + (f == null || street(i) ? 0 : abs(n.t - f) / 900);
    if (d < c) ((c = d), (b = i));
  }
  return b;
};
const stopAt = (f) => {
  let b,
    c = 1e9;
  for (const i of ids) {
    const n = N[i];
    if (n.side) continue;
    const q = pose(f).p,
      d = dist3(n.p, q) / max(3, q[1]) + abs(n.t - f) / 2000;
    if (d < c) ((c = d), (b = i));
  }
  return b;
};
function path(a, b) {
  const S = new Map([[a, 0]]),
    P = {},
    H = [a];
  while (H.length) {
    H.sort((x, y) => S.get(x) - S.get(y));
    const c = H.shift();
    if (c === b) break;
    for (const n of nb[c]) {
      const d = S.get(c) + dist3(N[c].p, N[n].p) / max(3, min(N[c].h, N[n].h));
      if (!(S.get(n) <= d)) (S.set(n, d), (P[n] = c), H.includes(n) || H.push(n));
    }
  }
  const o = [];
  for (let c = b; c !== a; c = P[c]) {
    if (c == null) return null;
    o.unshift(c);
  }
  return o;
}
// ---- loading: large faces for this viewpoint, small ones for its neighbours ----
let busy = 0;
const want = new Set();
function pump() {
  while (busy < 3 && want.size) {
    const i = want.values().next().value;
    want.delete(i);
    if (W.ok(i)) continue;
    busy++;
    W.load(i)
      .catch(() => 0)
      .finally(() => {
        busy--;
        pump();
      });
  }
}
const ahead = (i) => {
  want.clear();
  const f = [sin(yaw), -cos(yaw)],
    s = (n) => {
      const d = [N[n].p[0] - N[i].p[0], N[n].p[2] - N[i].p[2]];
      return (d[0] * f[0] + d[1] * f[1]) / (hypot(...d) || 1);
    };
  nb[i]
    .slice()
    .sort((a, b) => s(b) - s(a))
    .slice(0, W.small ? 4 : 8)
    .forEach((n) => want.add(n));
  pump();
};
const settle = async (i) => {
  ahead(i);
  clearTimeout(settle.t);
  settle.t = setTimeout(() => at === i && !edge && W.sharp(i).catch(() => 0), 160);
};
// ---- stopping and walking in ----
let slow = 0;
async function halt(f, want0) {
  if (mode !== 'film' && mode !== 'intro') return;
  const from = mode;
  mode = 'stopping';
  hint('');
  const i = want0 || stopAt(f);
  const got = W.load(i);
  if (from === 'film') {
    const t0 = now(),
      r0 = V.playbackRate;
    await new Promise((r) => {
      const go = () => {
        const x = (now() - t0) / 420;
        if (x >= 1) return r();
        V.playbackRate = max(0.07, r0 * (1 - x) ** 1.5);
        sound.slow(x);
        requestAnimationFrame(go);
      };
      go();
    });
    V.pause();
    V.playbackRate = 1;
  }
  try {
    await got;
  } catch (e) {
    console.error(e);
    mode = 'film';
    B.remove('intro');
    V.play();
    return hint(L('网络断了一下，再点一次', 'Lost the connection. Try again.'), 3e3);
  }
  if (from === 'film') {
    frame0 = fr();
    const q = pose(frame0);
    eye = q.p.slice();
    yaw = q.yaw;
    pit = q.pit;
    fov = wide(q.fov);
  } else {
    eye = N[i].p.slice();
    yaw = N[i].y ?? pose(N[i].t).yaw;
    pit = 0;
    fov = rest();
    frame0 = N[i].t;
  }
  enter(i, from === 'film');
}
function enter(i, ease) {
  at = i;
  edge = null;
  queue = [];
  k = vel = 0;
  zoom = 1;
  mode = 'walk';
  B.remove('intro', 'end', 'quiet');
  B.add('walk');
  ui();
  glide = ease ? { t: now(), eye: eye.slice(), pit, fov, d: dist3(eye, N[i].p) > 0.01 ? 1500 : 1100 } : null;
  settle(i);
  loop();
  caption();
  sound.walk();
  if (street(i) && !signOn)
    S.write(nm.value)
      .then((v) => (signOn = v))
      .catch((e) => console.error(e));
  if (!seen++)
    hint(
      touch
        ? L('拖动看四周，点地面走过去，按住一直走', 'Drag to look. Tap the ground to go there. Hold to keep walking.')
        : L(
            '拖动看四周，点地面走过去，按住一直走；键盘 W A S D 也行',
            'Drag to look. Click the ground to go there. Hold, or use W A S D, to keep walking.',
          ),
      7e3,
    );
}
async function resume(f) {
  if (mode !== 'walk') return;
  mode = 'leaving';
  place = null;
  hang = false;
  signUI();
  $('#ring').classList.remove('on');
  if (edge && k > 0.5 && W.ok(edge)) at = edge;
  f = f ?? back();
  V.currentTime = tm(f);
  await new Promise((r) => {
    const t = setTimeout(r, 2500);
    V.addEventListener(
      'seeked',
      () => {
        clearTimeout(t);
        r();
      },
      { once: true },
    );
  });
  const q = pose(f),
    a = { eye: eye.slice(), yaw, pit, fov },
    t0 = now(),
    yw = yaw + wrap(q.yaw - yaw),
    d = min(1, dist3(eye, q.p) / max(3, q.p[1])),
    D0 = 700 + 500 * d;
  edge = null;
  queue = [];
  const ok = d < 1.2;
  await new Promise((r) => {
    const go = () => {
      const x = sm((now() - t0) / D0);
      if (ok) eye = a.eye.map((v, i) => mix(v, q.p[i], x));
      yaw = mix(a.yaw, yw, x);
      pit = mix(a.pit, q.pit, x);
      fov = mix(a.fov, wide(q.fov), x);
      W.draw({ eye, yaw, pit, fov, a: at, m: 0, near: clip(), sign: signOn });
      x < 1 ? requestAnimationFrame(go) : r();
    };
    go();
  });
  B.remove('walk');
  mode = 'film';
  ui();
  caption();
  sound.film();
  V.playbackRate = 1;
  V.play().catch(() => 0);
  poke();
}
// Back to the film: the moment on the camera path nearest to where you stand
const back = () => {
  const n = N[at];
  if (at && !street(at)) return n.t;
  let b = n.t,
    c = 1e9;
  for (let f = 1660; f < 3090; f += 6) {
    const q = pose(f).p,
      d = hypot(q[0] - eye[0], q[2] - eye[2]) + abs(f - frame0) * 0.0005;
    if (d < c) ((c = d), (b = f));
  }
  return b;
};
async function jump(i) {
  if (mode === 'leaving' || mode === 'stopping') return;
  const off = () => {
    if (hang && i !== D.sign.i) {
      hang = false;
      signUI();
    }
  };
  if (mode !== 'walk') {
    if (mode === 'film') V.pause();
    mode = 'intro';
    return halt(0, i);
  }
  if (i === at) return;
  const p = path(at, i);
  if (p && p.length <= 9) {
    off();
    return go(p);
  }
  mode = 'stopping';
  const t = setTimeout(() => hint(L('正在过去', 'On the way'), 9e3), 700);
  await W.load(i).catch(() => 0);
  clearTimeout(t);
  hint('');
  if (!W.ok(i)) {
    mode = 'walk';
    loop();
    return;
  }
  ghost();
  off();
  eye = N[i].p.slice();
  yaw = N[i].y ?? pose(N[i].t).yaw;
  pit = 0;
  frame0 = N[i].t;
  enter(i);
}
// Between two distant viewpoints: keep the current view as a still and dissolve straight into the next one, without the film showing through
function ghost() {
  W.draw({ eye, yaw, pit, fov, a: at, m: 0, near: clip(), sign: signOn });
  const h = document.createElement('canvas');
  h.className = 'was';
  h.width = C.width;
  h.height = C.height;
  h.getContext('2d').drawImage(C, 0, 0);
  C.after(h);
  requestAnimationFrame(() => requestAnimationFrame(() => h.classList.add('off')));
  setTimeout(() => h.remove(), 1100);
}
const go = (p) => {
  queue = p.slice();
  p.slice(0, 5).forEach((i) => W.load(i).catch(() => 0));
};
// ---- which way to go: the edge that best matches the direction ----
function step(dir, wideOK) {
  const i = edge || at,
    f = [sin(dir), -cos(dir)];
  let b,
    c = wideOK ? 0.3 : 0.62;
  for (const n of nb[i]) {
    const d = [N[n].p[0] - N[i].p[0], N[n].p[2] - N[i].p[2]],
      l = hypot(...d),
      s = l < 0.01 ? 0 : (d[0] * f[0] + d[1] * f[1]) / l - (N[n].t === N[i].t ? 0 : 0.01);
    if (s > c) ((c = s), (b = n));
  }
  return b;
}
const ray = (x, y) => {
  const M = W.basis(yaw, pit),
    t = tan(fov / 2),
    a = ((x / innerWidth) * 2 - 1) * t,
    b = ((1 - (y / innerHeight) * 2) * t * innerHeight) / innerWidth,
    d = [0, 1, 2].map((i) => M.f[i] + M.r[i] * a + M.u[i] * b),
    l = hypot(...d);
  return d.map((v) => v / l);
};
const proj = (p) => {
  const M = W.basis(yaw, pit),
    d = p.map((v, i) => v - eye[i]),
    z = d[0] * M.f[0] + d[1] * M.f[1] + d[2] * M.f[2],
    t = tan(fov / 2);
  if (z < 0.1) return null;
  const x = (d[0] * M.r[0] + d[1] * M.r[1] + d[2] * M.r[2]) / z / t,
    y = (d[0] * M.u[0] + d[1] * M.u[1] + d[2] * M.u[2]) / z / t;
  return [((x + 1) / 2) * innerWidth, innerHeight / 2 - (y * innerWidth) / 2, z];
};
const foot = (i) => {
  const n = N[i];
  return street(i) ? [n.p[0], n.p[1] - n.h + 0.02, n.p[2]] : [n.p[0], n.p[1] - n.h * 0.12, n.p[2]];
};
// Walk to the viewpoint nearest to the click; nothing behind a wall can be picked
function pick(x, y) {
  if (!at) return null;
  const d = ray(x, y),
    i0 = at,
    h = max(1.2, eye[1] - (N[i0].p[1] - N[i0].h)),
    S = street(i0);
  let b,
    c = 1e9;
  if (S) {
    let r = d[1] < -0.012 ? h / -d[1] : 26;
    const z = W.depth(i0, d);
    r = min(r, z ? max(2.5, z * 1.05) : r, 30);
    const q = [eye[0] + d[0] * r, 0, eye[2] + d[2] * r];
    for (const i of ids) {
      if (i === i0) continue;
      const p = N[i].p,
        a = p[0] - eye[0],
        e = p[2] - eye[2],
        l = hypot(a, e);
      if (l > 34) continue;
      const s = (a * d[0] + e * d[2]) / (l * hypot(d[0], d[2]) + 1e-6);
      if (s < 0.8) continue;
      const m = hypot(p[0] - q[0], p[2] - q[2]);
      if (m < c && m < max(4.5, r * 0.5)) ((c = m), (b = i));
    }
  } else
    for (const i of ids) {
      if (i === i0) continue;
      const p = foot(i),
        v = p.map((q, j) => q - eye[j]),
        l = hypot(...v);
      if (l > N[i0].h * 3.2) continue;
      const s = (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / l,
        m = Math.acos(cl(s, -1, 1)) + (l / N[i0].h) * 0.02;
      if (m < c && m < 0.5) ((c = m), (b = i));
    }
  if (!b) return null;
  const p = path(i0, b);
  return p && p.length <= 10 ? { i: b, p } : null;
}
// ---- input ----
let down = null,
  hov = null,
  held = null;
const keys = new Set();
const poke = () => {
  idle = now();
  B.remove('quiet');
};
C.addEventListener('pointerdown', (e) => {
  if (mode !== 'walk') return;
  poke();
  try {
    C.setPointerCapture(e.pointerId);
  } catch (_) {}
  if (down) {
    down.two = [e.clientX, e.clientY, e.pointerId];
    clearTimeout(held);
    return;
  }
  down = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t: now(), id: e.pointerId, mv: 0 };
  vy = vp = 0;
  held = setTimeout(() => {
    if (down && down.mv < 8) down.walk = true;
  }, 380);
});
C.addEventListener('pointermove', (e) => {
  if (mode !== 'walk') return;
  if (!down) {
    if (!touch) hov = [e.clientX, e.clientY];
    return;
  }
  if (down.two && e.pointerId === down.two[2]) {
    const a = hypot(down.two[0] - down.x, down.two[1] - down.y),
      b = hypot(e.clientX - down.x, e.clientY - down.y);
    if (a > 20) zoom = cl((zoom * a) / b, 0.5, 1.2);
    down.two[0] = e.clientX;
    down.two[1] = e.clientY;
    return;
  }
  if (e.pointerId !== down.id) return;
  const dx = e.clientX - down.x,
    dy = e.clientY - down.y,
    g = ((2 * tan(fov / 2)) / innerWidth) * 1.08;
  down.x = e.clientX;
  down.y = e.clientY;
  down.mv += abs(dx) + abs(dy);
  if (down.mv > 6) {
    B.add('drag');
    hov = null;
    if (!down.walk) clearTimeout(held);
    yaw -= dx * g;
    pit = cl(pit + dy * g, -1.45, 1.45);
    const t = max(1, now() - (down.last || now())) / 1000;
    down.last = now();
    vy = mix(vy, (-dx * g) / max(t, 0.008), 0.35);
    vp = mix(vp, (dy * g) / max(t, 0.008), 0.35);
  }
});
const up = (e) => {
  if (down?.two && e.pointerId === down.two[2]) {
    down.two = null;
    return;
  }
  if (!down || e.pointerId !== down.id) return;
  clearTimeout(held);
  const s = down;
  down = null;
  B.remove('drag');
  if (now() - (s.last || 0) > 70) vy = vp = 0;
  if (s.walk) return;
  if (s.mv <= 8 && now() - s.t < 420 && e.type === 'pointerup') {
    if (document.activeElement === $('#nm')) return $('#nm').blur();
    const h = pick(e.clientX, e.clientY);
    if (h) go(h.p);
  }
};
C.addEventListener('pointerup', up);
C.addEventListener('pointercancel', up);
C.addEventListener('pointerleave', () => (hov = null));
C.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    zoom = cl(zoom * exp(e.deltaY * 0.0012), 0.5, 1.2);
  },
  { passive: false },
);
let warm = 0;
V.addEventListener('pointermove', () => {
  poke();
  if (mode === 'film' && now() - warm > 1600) {
    warm = now();
    const f = fr() + 12;
    f < LAST && W.load(stopAt(f)).catch(() => 0);
  }
});
V.addEventListener('click', () => {
  poke();
  if (mode === 'film') {
    const f = fr();
    if (f >= -8 && f <= LAST + 4) halt(cl(f, 0, LAST));
    else V.paused ? V.play() : V.pause();
  }
});
addEventListener('pointerdown', poke);
addEventListener('pointermove', poke, { passive: true });
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') {
    if (e.key === 'Enter') e.target.blur();
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  poke();
  const c = e.code;
  if (c === 'Space' || c === 'Escape') {
    e.preventDefault();
    return mode === 'film' ? V.click() : mode === 'walk' ? resume() : mode === 'intro' && $('#play').click();
  }
  if (/^(Key[WASDQE]|Arrow)/.test(c) && mode === 'walk') {
    e.preventDefault();
    keys.add(c);
    hov = null;
  }
  if (c === 'KeyM') $('#snd').click();
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());
const clip = () => (at && !street(at) ? max(0.5, N[at].h * 0.03) : 0.08);
// ---- every frame ----
let run = false,
  last = 0,
  prev = 0,
  lag = 16,
  cnt = 0,
  was = [0, 0, 0];
function loop() {
  if (run) return;
  run = true;
  last = prev = now();
  was = eye.slice();
  requestAnimationFrame(tick);
}
function tick() {
  if (mode !== 'walk') {
    run = false;
    return;
  }
  requestAnimationFrame(tick);
  const t = now(),
    dt = min(0.09, (t - last) / 1000);
  last = t;
  const has = (...a) => a.some((c) => keys.has(c));
  if (has('ArrowLeft', 'KeyQ')) vy = mix(vy, -1.1, 0.15);
  else if (has('ArrowRight', 'KeyE')) vy = mix(vy, 1.1, 0.15);
  if (!down || has('ArrowLeft', 'ArrowRight', 'KeyQ', 'KeyE')) {
    yaw += vy * dt;
    pit = cl(pit + vp * dt, -1.45, 1.45);
    const q = exp(-dt * 4.2);
    vy *= q;
    vp *= q;
  }
  let g = null;
  if (glide) {
    const x = (t - glide.t) / glide.d,
      s = 1 - (1 - cl(x)) ** 3;
    g = s;
    if (x >= 1) glide = null;
  }
  const goal = rest() * zoom;
  fov = glide ? mix(glide.fov, goal, sm((t - glide.t) / glide.d)) : fov + (goal - fov) * (1 - exp(-dt * 10));
  // Keep walking while a finger, button or key is held
  const d =
    has('KeyW', 'ArrowUp') || down?.walk
      ? 0
      : has('KeyS', 'ArrowDown')
        ? PI
        : has('KeyA')
          ? -PI / 2
          : has('KeyD')
            ? PI / 2
            : null;
  if (d != null && !queue.length && (!edge || k > 0.35)) {
    const n = step(yaw + d, !d);
    if (n && n !== at) {
      queue = [n];
      W.load(n).catch(() => 0);
      const m = nb[n].filter((x) => x !== at);
      m.length < 4 && m.forEach((x) => W.load(x).catch(() => 0));
    }
  }
  if (!edge && queue.length) {
    const n = queue[0];
    if (W.ok(n)) {
      if (nb[at].includes(n)) {
        edge = n;
        queue.shift();
        k = 0;
      } else queue = [];
    } else {
      queue.wait = 1;
      W.load(n).catch(() => {
        queue = [];
      });
    }
  }
  if (edge) {
    const S = street(at) && street(edge),
      top = S ? 2.8 / dist3(N[at].p, N[edge].p) : 0.85,
      vm = cl(top, 0.5, 2.2) * (queue.length > 3 ? 1.7 : 1),
      nx = queue[0],
      rem = 1 - k + (nx && W.ok(nx) ? queue.length : 0),
      hold = d != null;
    vel += cl(min(vm, sqrt(2 * 1.5 * rem) + 0.04) - vel, -4 * dt, (hold || queue.length ? 2.6 : 2.2) * dt);
    k += vel * dt;
    if (k >= 1) {
      const c = k - 1;
      at = edge;
      edge = null;
      k = 0;
      frame0 = N[at].t;
      if (queue.length && W.ok(queue[0]) && nb[at].includes(queue[0])) {
        edge = queue.shift();
        k = min(0.5, c);
        queue.slice(0, 4).forEach((i) => W.load(i).catch(() => 0));
      } else {
        vel = 0;
        settle(at);
      }
      caption();
    }
  }
  const a = N[at].p,
    b = edge && N[edge].p,
    tgt = b ? a.map((v, i) => mix(v, b[i], k)) : a;
  if (g != null) eye = tgt.map((v, i) => mix(glide?.eye[i] ?? v, v, g));
  else {
    const q = 1 - exp(-dt * 14);
    eye = eye.map((v, i) => v + (tgt[i] - v) * q);
    if (!b && dist3(eye, a) < max(0.004, N[at].h * 0.0006)) eye = a.slice();
  }
  const sp = eye.map((v, i) => ((v - was[i]) / dt) * 0.03);
  was = eye.slice();
  W.draw({
    eye,
    yaw,
    pit,
    fov,
    a: at,
    b: edge,
    m: edge ? sm((k - 0.12) / 0.76) : 0,
    near: clip(),
    sign: signOn,
    vel: sp,
  });
  // Use a coarser mesh when the frame rate drops
  if (edge) {
    lag = mix(lag, t - prev || 16, 0.08);
    if (++cnt > 30 && lag > 27) {
      W.coarse();
      cnt = 0;
      lag = 16;
    }
  }
  prev = t;
  // landing point
  const r = $('#ring');
  let h = null;
  if (hov && !edge && !down) {
    if (!hov.t || t - hov.t > 60) {
      hov.t = t;
      hov.h = pick(...hov);
    }
    h = hov.h;
  }
  const tgtI = h?.i || (queue.length ? queue.at(-1) : null),
    s = tgtI && proj(foot(tgtI));
  if (s) {
    const e = foot(tgtI),
      dy = eye[1] - e[1],
      fl = cl(dy / hypot(...e.map((v, i) => v - eye[i])), 0.12, 1),
      z = (((street(tgtI) ? 0.42 : N[tgtI].h * 0.07) / s[2] / tan(fov / 2)) * innerWidth) / 80;
    r.style.transform = `translate(${s[0]}px,${s[1]}px) scale(${cl(z, 0.14, 1.6)},${cl(z, 0.14, 1.6) * (street(tgtI) ? fl : 0.8)})`;
  }
  r.classList.toggle('on', !!s);
  r.classList.toggle('wait', !!queue.wait && !edge && queue.length > 0);
  C.style.cursor = h ? 'pointer' : '';
  map();
  if (t - idle > 9e3 && !hang) {
    B.add('quiet');
  }
}
// ---- text ----
let ht;
function hint(s, ms) {
  const e = $('#hint');
  clearTimeout(ht);
  if (s) e.textContent = s;
  e.classList.toggle('on', !!s);
  if (s && ms) ht = setTimeout(() => e.classList.remove('on'), ms);
}
function caption() {
  let s = null;
  if (mode === 'walk') {
    let c = 1e9;
    for (const q of D.stops) {
      const d = dist3(N[q.i].p, N[at].p) / (street(at) ? 13 : N[at].h * 0.9);
      if (street(at) === street(q.i) && d < c) ((c = d), (s = q));
    }
    if (c > 1.6) s = null;
  }
  if (s === place) return;
  place = s;
  const e = $('#cap');
  e.classList.remove('on');
  if (s && !hang)
    setTimeout(() => {
      if (place !== s) return;
      e.children[0].textContent = L(s.zh, s.en);
      e.children[1].textContent = L(s.z, s.e);
      e.classList.add('on');
    }, 420);
}
function ui() {
  const f = mode === 'film' || mode === 'stopping';
  $('#pp').innerHTML = mode === 'walk' ? L('继续看片', 'Back to the film') : V.paused ? I.play : I.pause;
  $('#pp').setAttribute(
    'aria-label',
    mode === 'walk' ? L('继续看片', 'Back to the film') : V.paused ? L('播放', 'Play') : L('暂停', 'Pause'),
  );
}
// ---- timeline ----
const tl = $('#tl'),
  dur = () => D.dur;
D.stops.forEach((s, j) => {
  const e = document.createElement('em');
  e.style.left = (tm(s.f) / dur()) * 100 + '%';
  e.onpointerenter = () => tip(s, e);
  e.onpointerleave = () => $('#tip').classList.remove('on');
  e.onclick = (v) => {
    v.stopPropagation();
    poke();
    if (mode === 'walk') jump(s.i);
    else {
      V.currentTime = tm(s.f);
      mode === 'film' && V.play().catch(() => 0);
    }
  };
  e.onpointerdown = (v) => {
    if (mode === 'film') hit = s;
    else v.stopPropagation();
  };
  s.el = e;
  tl.append(e);
});
const tip = (s, e) => {
  const t = $('#tip');
  t.textContent = L(s.zh, s.en);
  t.style.left = e.style.left;
  t.classList.add('on');
};
let scrub = false,
  hit = null,
  sx = 0;
const seek = (e) => {
  const r = tl.getBoundingClientRect(),
    x = cl((e.clientX - r.left) / r.width);
  V.currentTime = x * dur();
  $('#pos').style.width = x * 100 + '%';
};
tl.addEventListener('pointerdown', (e) => {
  if (mode === 'walk') {
    const r = tl.getBoundingClientRect(),
      f = cl((e.clientX - r.left) / r.width) * dur() * FPS - F0;
    return jump(stopAt(cl(f, 0, LAST)));
  }
  if (mode !== 'film') return;
  scrub = true;
  sx = e.clientX;
  B.remove('end');
  tl.setPointerCapture(e.pointerId);
  seek(e);
});
tl.addEventListener('pointermove', (e) => scrub && seek(e));
tl.addEventListener('pointerup', (e) => {
  if (scrub) {
    if (hit && abs(e.clientX - sx) < 5) V.currentTime = tm(hit.f);
    V.play().catch(() => 0);
  }
  scrub = false;
  hit = null;
});
V.addEventListener('timeupdate', () => {
  if (!scrub) $('#pos').style.width = (V.currentTime / dur()) * 100 + '%';
  const b = V.buffered;
  if (b.length) $('#buf').style.width = (b.end(b.length - 1) / dur()) * 100 + '%';
  const f = fr();
  if (mode === 'film') {
    if (!seen && f > 45 && f < 400)
      hint(
        touch
          ? L('随时点一下画面，停在那里，走进去', 'Tap at any moment to stop there and walk in')
          : L('随时点一下画面，停在那里，走进去', 'Click at any moment to stop there and walk in'),
      );
    else if (!seen && f >= 400) hint('');
  }
});
for (const e of ['play', 'pause']) V.addEventListener(e, ui);
setInterval(() => {
  if (mode === 'film' && !V.paused && now() - idle > 3200) B.add('quiet');
}, 400);
V.addEventListener('ended', () => {
  B.add('end');
  B.remove('quiet');
  idle = 1e15;
});
$('#pp').onclick = () => {
  poke();
  if (mode === 'walk') return resume();
  if (mode === 'film') {
    B.remove('end');
    V.paused ? V.play() : V.pause();
  }
};
$('#again').onclick = () => {
  B.remove('end');
  poke();
  V.currentTime = 0;
  V.play();
};
// ---- the film, streamed in segments where possible ----
let film = null;
const reel = () =>
  (film ||= (async () => {
    const u = 'film/m.m3u8';
    if (D.film) {
      V.src = D.film;
      return;
    }
    if (V.canPlayType('application/vnd.apple.mpegurl') && !/Chrome|Android/.test(navigator.userAgent)) {
      V.src = u;
      return;
    }
    const { default: Hls } = await import('./hls.js');
    const h = new Hls({ capLevelToPlayerSize: true, maxBufferLength: 24, maxMaxBufferLength: 40, startLevel: -1 });
    h.loadSource(u);
    h.attachMedia(V);
    h.on(Hls.Events.ERROR, (_, d) => {
      if (d.fatal) d.type === 'networkError' ? h.startLoad() : h.recoverMediaError();
    });
  })());
reel();
$('#play').onclick = async () => {
  await reel();
  sound.start();
  mode = 'film';
  B.remove('intro');
  poke();
  V.play().catch(() => 0);
  ui();
};
$('#into').onclick = async () => {
  sound.start();
  await reel();
  halt(0, D.into);
};
// ---- sound: the film has its own track; walking fades to the ambience of that area ----
const sound = (() => {
  let ac,
    g = {},
    on = true,
    bus,
    cur = '';
  const mk = async (n) => {
    if (g[n]) return g[n];
    const G = ac.createGain();
    G.gain.value = 0;
    G.connect(bus);
    const o = (g[n] = { G });
    try {
      const b = await again(`s/${n}.m4a`)
          .then((r) => r.arrayBuffer())
          .then((b) => ac.decodeAudioData(b)),
        s = ac.createBufferSource();
      s.buffer = b;
      s.loop = true;
      s.loopStart = 0.06;
      s.loopEnd = b.duration - 0.06;
      s.connect(G);
      s.start(0, Math.random() * b.duration * 0.8);
    } catch (e) {}
    return o;
  };
  const to = (n, v, t = 1.2) => {
    const x = g[n];
    x && (x.G.gain.cancelScheduledValues(ac.currentTime), x.G.gain.setTargetAtTime(v, ac.currentTime, t / 3));
  };
  return {
    start() {
      if (!ac) {
        ac = new (window.AudioContext || webkitAudioContext)();
        bus = ac.createGain();
        bus.connect(ac.destination);
        bus.gain.value = on ? 1 : 0;
      }
      ac.resume?.();
    },
    slow(x) {
      V.volume = on ? cl(1 - x * 0.9) : 0;
    },
    async walk() {
      if (!ac || !at) return;
      const n = N[at].s;
      if (n === cur) return;
      cur = n;
      for (const o in g) o !== n && to(o, 0, 1.6);
      await mk(n);
      cur === n && to(n, 1, 1.8);
    },
    film() {
      cur = '';
      for (const o in g) to(o, 0, 0.7);
      const t0 = now(),
        go = () => {
          const x = cl((now() - t0) / 900);
          V.volume = on ? x : 0;
          x < 1 && mode === 'film' && requestAnimationFrame(go);
        };
      go();
    },
    toggle() {
      on = !on;
      V.muted = !on;
      V.volume = on ? 1 : 0;
      bus && bus.gain.setTargetAtTime(on ? 1 : 0, ac.currentTime, 0.12);
      $('#snd').innerHTML = on ? I.on : I.off;
    },
  };
})();
$('#snd').innerHTML = I.on;
$('#snd').onclick = () => {
  poke();
  sound.toggle();
};
setInterval(() => mode === 'walk' && sound.walk(), 700);
document.addEventListener('visibilitychange', () => {
  document.hidden && mode === 'film' && V.pause();
});
// ---- city map ----
const M = $('#map'),
  MB = D.map,
  near2 = MB.near;
M.innerHTML =
  `<defs><radialGradient id="cg" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1700"><stop offset="0" stop-color="#fff" stop-opacity=".75"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs><path class="o" d="${MB.outer}"/><path class="w" d="${MB.wards}"/><path class="m" d="${MB.market}"/><path class="r" d="${MB.route}"/><g class="st"><rect class="g" x="${near2.box[0]}" y="${near2.box[1]}" width="${near2.box[2]}" height="${near2.box[3]}"/><path class="h" d="${near2.house}"/>` +
  ids
    .filter(street)
    .map((i) => `<circle class="d" r="1.7" cx="${N[i].p[0].toFixed(1)}" cy="${N[i].p[2].toFixed(1)}"/>`)
    .join('') +
  '</g>' +
  D.stops
    .map((s) => `<circle class="s" r="105" cx="${N[s.i].p[0].toFixed(1)}" cy="${N[s.i].p[2].toFixed(1)}"/>`)
    .join('') +
  '<g id="me"><path class="cone" d="M0 0L-900 -1450A1700 1700 0 01900 -1450Z"/><circle class="me" r="150"/></g>';
// In the street the map zooms to the block; back in the air it opens out to the whole city
const me = $('#me'),
  dots = [...M.querySelectorAll('.s')];
let mk = '',
  mz = -1,
  box = MB.box,
  whole = '';
const fz = $('#far');
fz.onclick = (e) => {
  e.preventDefault();
  poke();
  whole = whole ? '' : at;
};
function map() {
  const st = at && street(at);
  if (whole !== at) whole = '';
  const g = st && !whole ? 1 : 0,
    w0 = whole ? L('回到街上', 'The street') : L('看全城', 'Whole city');
  fz.classList.toggle('on', !!st);
  if (fz.textContent !== w0) fz.textContent = w0;
  if (mz < 0) mz = g;
  if (box === MB.box || mz !== g) {
    mz = abs(g - mz) < 0.004 ? g : mix(mz, g, 0.11);
    const a = MB.box,
      b = near2.box,
      w = a[2] * (b[2] / a[2]) ** mz,
      u = (a[2] - w) / (a[2] - b[2]);
    box = a.map((v, i) => mix(v, b[i], u));
    M.setAttribute('viewBox', box.map((v) => v.toFixed(1)).join(' '));
    dots.forEach((e) => e.setAttribute('r', ((105 * w) / a[2]).toFixed(2)));
    M.classList.toggle('in', mz > 0.5);
    M.style.overflow = mz > 0.02 ? 'hidden' : '';
  }
  const s = `translate(${eye[0].toFixed(1)} ${eye[2].toFixed(1)}) rotate(${((yaw * 180) / PI).toFixed(1)}) scale(${(box[2] / MB.box[2]).toFixed(4)})`;
  if (s !== mk) me.setAttribute('transform', (mk = s));
}
M.addEventListener('click', (e) => {
  poke();
  const r = M.getBoundingClientRect(),
    x = box[0] + ((e.clientX - r.left) / r.width) * box[2],
    y = box[1] + ((e.clientY - r.top) / r.height) * box[3];
  let b,
    c = 1e9;
  for (const i of mz > 0.5 ? ids.filter(street) : D.stops.map((s) => s.i)) {
    const p = N[i].p,
      d = hypot(p[0] - x, p[2] - y);
    if (d < c) ((c = d), (b = i));
  }
  jump(b);
});
// ---- shop sign ----
let signOn = false;
const S = SIGN(W, D.sign),
  signUI = () => {
    $('#sign').classList.toggle('on', hang);
    $('#sign').classList.toggle('y', !!$('#nm').value.trim());
    $('#cap').classList.toggle('on', !!place && !hang);
  };
const write = async (s) => {
  signOn = await S.write(s);
  const u = new URL(location.href);
  s.trim() ? u.searchParams.set('n', s.trim()) : u.searchParams.delete('n');
  history.replaceState(null, '', u);
  signUI();
};
const nm = $('#nm');
nm.addEventListener('input', (e) => e.isComposing || write(nm.value));
nm.addEventListener('compositionend', () => write(nm.value));
async function hangUp() {
  hang = true;
  hint('');
  signUI();
  sound.start();
  if (at !== D.sign.i || mode !== 'walk') {
    await reel();
    await jump(D.sign.i);
  }
  const y0 = yaw,
    y1 = yaw + wrap(D.sign.y - (innerWidth < innerHeight ? 0.135 : 0) - yaw),
    p0 = pit,
    t0 = now();
  const turn = () => {
    const x = sm((now() - t0) / 900);
    if (down || mode !== 'walk') return;
    yaw = mix(y0, y1, x);
    pit = mix(p0, D.sign.p, x);
    x < 1 && requestAnimationFrame(turn);
  };
  turn();
  touch || nm.focus();
  hang = true;
  signUI();
}
$('#hang').onclick = (e) => {
  e.preventDefault();
  poke();
  hangUp();
};
$('#lnk').onclick = async () => {
  const b = $('#lnk');
  try {
    await navigator.clipboard.writeText(location.href);
  } catch (e) {
    nm.value && prompt('', location.href);
  }
  b.textContent = L('已复制', 'Copied');
  setTimeout(() => (b.textContent = L(...T.lnk)), 1600);
};
$('#pic').onclick = () => {
  W.draw({ eye, yaw, pit, fov, a: at, m: 0, near: clip(), sign: signOn });
  const c = document.createElement('canvas'),
    g = c.getContext('2d'),
    u = max(12, min(C.width, C.height) * 0.021);
  c.width = C.width;
  c.height = C.height;
  g.drawImage(C, 0, 0);
  g.font = `500 ${u}px ${getComputedStyle(document.body).fontFamily}`;
  g.textAlign = 'right';
  g.textBaseline = 'alphabetic';
  g.fillStyle = '#f3ebdfd9';
  g.shadowColor = '#000a';
  g.shadowBlur = u * 0.5;
  g.fillText(L('长安的一天', 'A Day in Chang’an') + '  ·  ' + location.host, c.width - u * 1.5, c.height - u * 1.4);
  c.toBlob(
    async (b) => {
      const f = new File([b], (nm.value.trim() || 'changan') + '.jpg', { type: 'image/jpeg' });
      if (touch && navigator.canShare?.({ files: [f] })) {
        try {
          return await navigator.share({ files: [f] });
        } catch (e) {
          if (e.name === 'AbortError') return;
        }
      }
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b);
      a.download = f.name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 6e4);
    },
    'image/jpeg',
    0.92,
  );
};
if (Q.get('n')) {
  nm.value = Q.get('n').slice(0, 24);
  write(nm.value);
}
window.__w = {
  get s() {
    return { mode, at, edge, queue, eye, yaw, pit, fov, k, vel };
  },
  halt,
  jump,
  resume,
  look: (y, p) => {
    yaw = y;
    pit = p;
  },
  W,
  D,
  pick,
  go,
  N,
};
// The GPU dropped the context: come back in the same place with lighter settings
W.lost = () => {
  const n = +(sessionStorage.lost || 0);
  if (n > 3) return;
  sessionStorage.lost = n + 1;
  sessionStorage.lv = min(2, +(sessionStorage.lv || 0) + 1);
  const u = new URL(location.href);
  at && u.searchParams.set('at', at);
  u.searchParams.set('y', yaw.toFixed(2));
  location.replace(u);
};
if (Q.get('at') && N[Q.get('at')]) {
  B.remove('intro');
  halt(0, Q.get('at')).then(() => {
    if (Q.get('y')) yaw = +Q.get('y');
    const u = new URL(location.href);
    u.searchParams.delete('at');
    u.searchParams.delete('y');
    history.replaceState(null, '', u);
  });
} else if (Q.get('n'))
  $('#into').onclick = async () => {
    hangUp();
  };
