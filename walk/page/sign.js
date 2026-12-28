// The shop sign. The visitor's text follows the folds of the blank banner in the street, and people in front still cover it.
const V = `#version 300 es
precision highp float;in vec3 p;in vec2 t;uniform vec3 eye;uniform mat3 V;uniform vec4 pr;uniform vec2 zr;out vec3 w;out vec2 u;void main(){w=p;u=vec2(t.x/.54,t.y/1.7);vec3 e=V*(p-eye);gl_Position=vec4(e.x*pr.x,e.y*pr.y,(-e.z)*zr.x+zr.y,-e.z);}`;
const F = (d) => `#version 300 es
precision highp float;precision highp int;in vec3 w;in vec2 u;uniform sampler2D S;uniform samplerCube Z,Y;uniform vec3 pa,pb;uniform float ka,kb,m;out vec4 o;
${d}
float vis(samplerCube Q,vec3 q,float k){float a=length(q),b=dist(Q,q,k);return smoothstep(1.12,1.05,a/(b+.02));}
void main(){vec2 v=gl_FrontFacing?vec2(1.-u.x,u.y):u;float a=texture(S,v).a*mix(vis(Z,w-pa,ka),vis(Y,w-pb,kb),m);o=vec4(mix(vec3(1.),vec3(.115,.105,.095),a*.96),1.);}`;
export function SIGN(W, meta) {
  let g,
    pr,
    U = {},
    tex,
    n = 0,
    ready = null,
    conv = (s) => s,
    on = false;
  const PM = 720,
    cv = document.createElement('canvas');
  cv.width = 0.54 * PM;
  cv.height = 1.7 * PM;
  const x = cv.getContext('2d');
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
  };
  const boot = () =>
    (ready ||= (async () => {
      const [m] = await Promise.all([
        again('cloth.json').then((r) => r.json()),
        new Promise((r) => {
          const l = document.createElement('link');
          l.rel = 'stylesheet';
          l.href = 'f.css';
          l.onload = l.onerror = r;
          document.head.append(l);
        }),
        new Promise((r) => {
          const s = document.createElement('script');
          s.src = 't.js';
          s.onload = s.onerror = r;
          document.head.append(s);
        }),
      ]);
      if (window.S2T) {
        const M = {},
          a = [...S2T[0]],
          b = [...S2T[1]];
        a.forEach((c, i) => (M[c] = b[i]));
        conv = (s) => [...s].map((c) => M[c] || c).join('');
      }
      g = W.gl;
      const sh = (t, s) => {
        const o = g.createShader(t);
        g.shaderSource(o, s);
        g.compileShader(o);
        if (!g.getShaderParameter(o, g.COMPILE_STATUS)) throw Error(g.getShaderInfoLog(o));
        return o;
      };
      pr = g.createProgram();
      g.attachShader(pr, sh(g.VERTEX_SHADER, V));
      g.attachShader(pr, sh(g.FRAGMENT_SHADER, F(W.DIST)));
      g.linkProgram(pr);
      if (!g.getProgramParameter(pr, g.LINK_STATUS)) throw Error(g.getProgramInfoLog(pr));
      for (let i = 0; i < g.getProgramParameter(pr, g.ACTIVE_UNIFORMS); i++) {
        const a = g.getActiveUniform(pr, i).name;
        U[a] = g.getUniformLocation(pr, a);
      }
      const old = g.getParameter(g.VERTEX_ARRAY_BINDING),
        vao = g.createVertexArray();
      g.bindVertexArray(vao);
      for (const [k, d, c] of [
        ['p', m.p, 3],
        ['t', m.t, 2],
      ]) {
        const b = g.createBuffer(),
          l = g.getAttribLocation(pr, k);
        g.bindBuffer(g.ARRAY_BUFFER, b);
        g.bufferData(g.ARRAY_BUFFER, new Float32Array(d), g.STATIC_DRAW);
        g.enableVertexAttribArray(l);
        g.vertexAttribPointer(l, c, g.FLOAT, false, 0, 0);
      }
      g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer());
      g.bufferData(g.ELEMENT_ARRAY_BUFFER, new Uint16Array(m.i), g.STATIC_DRAW);
      n = m.i.length;
      g.bindVertexArray(old);
      tex = g.createTexture();
      W.after = (o) => {
        if (!on) return;
        const { a, b, B, pr: q, zr, eye, m } = o;
        g.useProgram(pr);
        g.bindVertexArray(vao);
        g.enable(g.BLEND);
        g.blendFunc(g.DST_COLOR, g.ZERO);
        [
          [tex, 'S', g.TEXTURE_2D],
          [a.z, 'Z', g.TEXTURE_CUBE_MAP],
          [(b || a).z, 'Y', g.TEXTURE_CUBE_MAP],
        ].forEach(([t, k, y], i) => {
          g.activeTexture(g.TEXTURE0 + i);
          g.bindTexture(y, t);
          g.uniform1i(U[k], i);
        });
        g.uniform3fv(U.pa, a.meta.p);
        g.uniform3fv(U.pb, (b || a).meta.p);
        g.uniform1f(U.ka, a.meta.k);
        g.uniform1f(U.kb, (b || a).meta.k);
        g.uniform1f(U.m, b ? m : 0);
        g.uniform3fv(U.eye, eye);
        g.uniformMatrix3fv(U.V, false, B.V);
        g.uniform4fv(U.pr, q);
        g.uniform2fv(U.zr, zr);
        g.drawElements(g.TRIANGLES, n, g.UNSIGNED_SHORT, 0);
        g.disable(g.BLEND);
        g.bindVertexArray(old);
      };
    })());
  const latin = (s) => !/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/.test(s);
  function paint(s) {
    x.clearRect(0, 0, cv.width, cv.height);
    x.fillStyle = '#fff';
    x.textAlign = 'center';
    x.textBaseline = 'middle';
    const w = cv.width,
      top = 0.15 * PM,
      len = 1.4 * PM;
    if (latin(s)) {
      let z = 0.4 * PM;
      x.font = `${z}px Ink,serif`;
      z *= Math.min(1, len / x.measureText(s).width);
      x.save();
      x.translate(w / 2, top + len / 2);
      x.rotate(Math.PI / 2);
      x.font = `${z}px Ink,serif`;
      x.fillText(s, 0, 0);
      x.restore();
      return;
    }
    const a = [...s].filter((c) => c !== ' ').slice(0, 14),
      two = a.length > 6,
      k = two ? Math.ceil(a.length / 2) : a.length,
      st = Math.min(len / k, (two ? 0.3 : 0.45) * PM),
      z = Math.min(st * 1.05, (two ? 0.25 : 0.43) * PM),
      y0 = top + (len - st * k) * 0.36 + st / 2;
    x.font = `${z}px Ink,serif`;
    a.forEach((c, i) => {
      const q = two ? Math.floor(i / k) : 0,
        X = two ? w / 2 + (q ? -0.128 : 0.128) * PM : w / 2,
        m = x.measureText(c),
        Y = y0 + (i % k) * st + (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2;
      x.fillText(c, X + (m.actualBoundingBoxLeft - m.actualBoundingBoxRight) / 2, Y);
    });
  }
  const own = () =>
    new Promise((r, j) => {
      const m = new Image();
      m.onload = () => {
        x.clearRect(0, 0, cv.width, cv.height);
        x.drawImage(m, 0, 0, cv.width, cv.height);
        r();
      };
      let k = 0;
      m.onerror = (e) => (k++ < 3 ? setTimeout(() => (m.src = 'zhan.png?' + k), 500 * k) : j(e));
      m.src = 'zhan.png';
    }); // No name yet: the banner keeps the lettering it has in the film
  let job = 0;
  return {
    async write(raw) {
      const j = ++job,
        s0 = raw.trim();
      if (!W.gl)
        await new Promise((r) => {
          const t = setInterval(() => W.gl && (clearInterval(t), r()), 100);
        });
      await boot();
      if (s0) {
        const s = conv(s0);
        try {
          await Promise.race([document.fonts.load('80px Ink', s), new Promise((r) => setTimeout(r, 5000))]);
        } catch (e) {}
        if (j !== job) return on;
        paint(s);
      } else {
        await own();
        if (j !== job) return on;
      }
      g.activeTexture(g.TEXTURE0);
      g.bindTexture(g.TEXTURE_2D, tex);
      g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, cv);
      g.generateMipmap(g.TEXTURE_2D);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
      return (on = true);
    },
  };
}
