// Walking. Every viewpoint is a six-sided panorama, lit and graded like the film, plus its depth. Standing still shows the panorama itself. While moving, the two nearest panoramas are placed back in space by their depth and blended.
// WebGL axes: x east, y up, z south.
const { PI, sin, cos, min, max, abs, hypot, atan2, exp, sqrt, floor } = Math,
  cl = (x, a = 0, b = 1) => min(b, max(a, x)),
  mix = (a, b, k) => a + (b - a) * k,
  sm = (x) => ((x = cl(x)), x * x * (3 - 2 * x));
const small = min(screen.width, screen.height) < 700,
  HI = small ? 1024 : 2048,
  LO = small ? 512 : 768;
const LV = +(sessionStorage.lv || 0);
let G = (small ? 256 : 512) >> LV,
  Gn = 0;
const DIRS = `vec3 cube(int f,vec2 q){float s=q.x,t=q.y;return f==0?vec3(1.,-t,-s):f==1?vec3(-1.,-t,s):f==2?vec3(s,1.,t):f==3?vec3(s,-1.,-t):f==4?vec3(s,-t,1.):vec3(-s,-t,-1.);}
float dist(samplerCube Z,vec3 d,float k){vec2 c=floor(textureLod(Z,d,0.).rg*255.+.5);float v=(c.r*256.+c.g)/8191.;return v<=.00006?6e4:k/v;}`;
const VM = `#version 300 es
precision highp float;precision highp int;uniform samplerCube Z;uniform vec3 rel;uniform mat3 V;uniform vec4 pr;uniform vec2 zr;uniform float k;uniform int n,face;out vec3 w;
${DIRS}
void main(){ivec2 g=ivec2(gl_VertexID%(n+2),gl_VertexID/(n+2));vec3 d=cube(face,clamp((vec2(g)-.5)/float(n),.0002,.9998)*2.-1.);w=normalize(d)*dist(Z,d,k);
 vec3 e=V*(w+rel);gl_Position=vec4(e.x*pr.x+pr.z*-e.z,e.y*pr.y+pr.w*-e.z,(-e.z)*zr.x+zr.y,-e.z);}`;
const FM = `#version 300 es
precision highp float;uniform samplerCube Z,C,H;uniform float k,hi;uniform vec3 rel;in vec3 w;layout(location=0)out vec4 o;
${DIRS}
void main(){float a=length(w),b=dist(Z,w,k),L=length(rel),r=abs(1./a-1./b)*L,q=smoothstep(.034,.011,r);vec3 d=w/a;
 if(q<.5){vec3 s=normalize(cross(d,abs(d.y)>.9?vec3(1.,0.,0.):vec3(0.,1.,0.))),t=cross(d,s),e=d;float m=0.;for(int i=0;i<10;i++){float g=float(i)*2.39996,R=.006+.0026*float(i);vec3 x=normalize(d+(s*cos(g)+t*sin(g))*R);float z=dist(Z,x,k);if(z>m)m=z,e=x;}d=e;}
 vec3 c=mix(texture(C,d).rgb,texture(H,d).rgb,hi);o=vec4(c,.02+.98*q);gl_FragDepth=min(gl_FragCoord.z+(1.-q)*.02,.99999);}`;
const VQ = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}`;
// Last pass: vignette and light grain, as in the film
const FIN = `float h(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
void fin(inout vec4 o,vec2 u){vec3 c=o.rgb;vec2 p=(u*2.-1.)*vec2(1.,S.y/S.x);c*=1.-vig*pow(clamp(dot(p,p)/1.32,0.,1.),1.2);c+=(h(vec3(gl_FragCoord.xy,t))+h(vec3(gl_FragCoord.xy+71.3,t+3.))-1.)*.022*(1.-.5*c.g);o=vec4(c,1.);}`;
// Standing: the panorama directly. Moving: both viewpoints are drawn, then combined here
const FQ = `#version 300 es
precision highp float;uniform sampler2D A0,A1,D0,D1;uniform samplerCube C,H,Cn;uniform mat3 V;uniform vec4 pr;uniform vec2 zr,S;uniform float hi,m,same,vig,t;uniform int mode;out vec4 o;
${FIN}
float lin(float z){return -zr.y/max(zr.x-(z*2.-1.),1e-7);}
void main(){float za=1.,zb=1.,qa=1.,qb=1.;vec2 u=gl_FragCoord.xy/S;vec3 c,d=transpose(V)*vec3((u.x*2.-1.-pr.z)/pr.x,(u.y*2.-1.-pr.w)/pr.y,-1.);
 if(mode==0){c=mix(texture(C,d).rgb,texture(H,d).rgb,hi);}
 else{vec4 a=texture(A0,u),b=texture(A1,u);za=lin(texture(D0,u).r);zb=lin(texture(D1,u).r);qa=a.a;qb=b.a;float wa=(1.-m)*qa,wb=m*qb;
  if(same>.5){float n=min(qa>.5?za:1e9,qb>.5?zb:1e9)*1.06+.06;wa*=mix(1.,.004,step(n,za));wb*=mix(1.,.004,step(n,zb));if(qa<.5&&qb<.5){wa=(za>zb?1.:.05)*step(.005,qa);wb=(za>zb?.05:1.)*step(.005,qb);}}
  c=qa+qb<.01?mix(texture(C,d).rgb,texture(Cn,d).rgb,m):(a.rgb*wa+b.rgb*wb)/max(wa+wb,1e-6);}
 o=vec4(c,1.);if(mode==1){float z=qa<.5&&qb<.5?max(za,zb):qa<.5?zb:qb<.5?za:min(za,zb);o.a=clamp(.25/max(z,.25),0.,1.);}else fin(o,u);}`;
// Motion blur by depth: near pixels smear more, distant ones hold still
const FB = `#version 300 es
precision highp float;uniform sampler2D A0;uniform vec4 pr;uniform vec3 mv;uniform vec2 S;uniform float vig,t;out vec4 o;
${FIN}
void main(){vec2 u=gl_FragCoord.xy/S;vec4 a=texture(A0,u);vec2 p=(u*2.-1.)/pr.xy,d=(-mv.xy+p*mv.z)*a.a*4.*pr.xy*.5;float l=length(d*S);d*=min(1.,.045*S.x/max(l,1.));float j=h(vec3(gl_FragCoord.xy,t+9.))-.5;vec3 c=a.rgb;float w=1.;if(l>1.5)for(int i=0;i<12;i++){vec4 b=texture(A0,u+d*((float(i)+.5+j)/12.-.5));c+=b.rgb;w+=1.;}o=vec4(c/w,1.);fin(o,u);}`;
export function walker(cv, root) {
  let gl,
    pm,
    pq,
    pb,
    fb = [],
    fw = 0,
    fh = 0;
  const nodes = new Map(),
    st = { p: [0, 0, 0], yaw: 0, pit: 0, fov: 0.75, at: null, to: null, k: 0, v: 0, hi: 0 };
  const comp = (a, b) => {
    const p = gl.createProgram();
    for (const [t, s] of [
      [gl.VERTEX_SHADER, a],
      [gl.FRAGMENT_SHADER, b],
    ]) {
      const x = gl.createShader(t);
      gl.shaderSource(x, s);
      gl.compileShader(x);
      if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(x));
      gl.attachShader(p, x);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const U = {};
    for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) {
      const a = gl.getActiveUniform(p, i);
      U[a.name] = gl.getUniformLocation(p, a.name);
    }
    return { p, U };
  };
  const raw = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' },
    tex = (size, near) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, t);
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA8, size, size);
      const f = near ? gl.NEAREST : gl.LINEAR;
      for (const [k, v] of [
        [gl.TEXTURE_MIN_FILTER, f],
        [gl.TEXTURE_MAG_FILTER, f],
        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
        [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
      ])
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, k, v);
      return t;
    };
  function grid(n) {
    G = n;
    const w = 12,
      m = n + 1,
      I = new Uint32Array(m * m * 6);
    let q = 0;
    for (let X = 0; X < m; X += w)
      for (let y = 0; y < m; y++)
        for (let x = X; x < min(m, X + w); x++) {
          const a = y * (n + 2) + x,
            b = a + n + 2;
          I[q++] = a;
          I[q++] = a + 1;
          I[q++] = b;
          I[q++] = b;
          I[q++] = a + 1;
          I[q++] = b + 1;
        }
    Gn = q;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
  }
  function boot() {
    gl = cv.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
    if (!gl) throw Error('webgl2');
    pm = comp(VM, FM);
    pq = comp(VQ, FQ);
    pb = comp(VQ, FB);
    gl.bindVertexArray(gl.createVertexArray());
    grid(G);
    cv.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      api.lost?.();
    });
  }
  const pause = () => new Promise((r) => setTimeout(r, 0)),
    blob = async (u, s) => {
      for (let k = 0; ; k++)
        try {
          const r = await fetch(root + u, { signal: s });
          if (!r.ok) throw Error(u + ' ' + r.status);
          return await r.blob();
        } catch (e) {
          if (s?.aborted || k > 2) throw e;
          await new Promise((r) => setTimeout(r, 400 * 3 ** k));
        }
    }; // if the connection drops, try again, up to three times
  async function strip(t, u, size, s) {
    const b = await createImageBitmap(await blob(u, s), raw);
    for (let i = 0; i < 6; i++) {
      const f = await createImageBitmap(b, 0, i * size, size, size, raw);
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, t);
      gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, f);
      f.close();
      await pause();
    }
    b.close();
  }
  const node = (id) => {
    let n = nodes.get(id);
    if (!n) nodes.set(id, (n = { id, meta: api.nodes[id], used: 0 }));
    n.used = performance.now();
    return n;
  };
  // Small faces and depth load before you arrive; large faces load once you stand still
  function load(id) {
    if (!gl) boot();
    const n = node(id);
    return (n.lo ||= (async () => {
      const c = tex(LO),
        z = tex(512, 1);
      await Promise.all([strip(c, `${id}/${small ? 's' : 'l'}.avif`, LO), strip(z, `${id}/z.webp`, 512)]);
      n.c = c;
      n.z = z;
      n.ok = true;
      trim();
      return n;
    })().catch((e) => {
      n.lo = null;
      throw e;
    }));
  }
  function sharp(id) {
    const n = node(id);
    if (n.hi) return n.hi;
    const a = new AbortController();
    n.stop = a;
    return (n.hi = (async () => {
      const h = tex(HI);
      let bad = false;
      try {
        await Promise.all(
          [0, 1, 2, 3, 4, 5].map(async (i) => {
            const b = await createImageBitmap(await blob(`${id}/${small ? 'm' : 'h'}${i}.avif`, a.signal), raw);
            if (a.signal.aborted || bad) return b.close();
            gl.bindTexture(gl.TEXTURE_CUBE_MAP, h);
            gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, b);
            b.close();
            await pause();
          }),
        );
        if (a.signal.aborted) throw Error('不要了');
        n.h = h;
        n.hk = 0;
        trim();
      } catch (e) {
        bad = true;
        gl.deleteTexture(h);
        n.hi = null;
        throw e;
      }
    })());
  }
  function trim() {
    const L = [...nodes.values()].filter((n) => n.id !== st.at && n.id !== st.to).sort((a, b) => a.used - b.used);
    let hs = L.filter((n) => n.h),
      ls = L.filter((n) => n.ok);
    while (hs.length > 1) {
      const n = hs.shift();
      gl.deleteTexture(n.h);
      n.h = n.hi = null;
    }
    while (ls.length > (small ? 6 : 14)) {
      const n = ls.shift();
      gl.deleteTexture(n.c);
      gl.deleteTexture(n.z);
      n.h && gl.deleteTexture(n.h);
      nodes.delete(n.id);
    }
  }
  function size() {
    const d = min(devicePixelRatio || 1, 2),
      q = sqrt(min(1, (small ? 1.6e6 : 3.7e6) / (innerWidth * innerHeight * d * d))),
      w = floor(innerWidth * d * q),
      h = floor(innerHeight * d * q);
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
    }
  }
  function targets() {
    const w = cv.width,
      h = cv.height;
    if (fw === w && fh === h) return;
    fw = w;
    fh = h;
    for (const f of fb) {
      gl.deleteFramebuffer(f.f);
      gl.deleteTexture(f.c);
      gl.deleteTexture(f.d);
    }
    fb = [0, 1, 2].map(() => {
      const c = gl.createTexture(),
        d = gl.createTexture(),
        f = gl.createFramebuffer();
      for (const [t, i] of [
        [c, gl.RGBA8],
        [d, gl.DEPTH_COMPONENT24],
      ]) {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, i, w, h);
        for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, c, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, d, 0);
      return { f, c, d };
    });
  }
  const bind = (U, n, t, i, k = gl.TEXTURE_CUBE_MAP) => {
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(k, t);
    gl.uniform1i(U[n], i);
  };
  // Heading and field of view to a matrix. Yaw 0 is north, clockwise is positive, like a compass
  const basis = (y, p) => {
    const f = [sin(y) * cos(p), sin(p), -cos(y) * cos(p)],
      r = [cos(y), 0, sin(y)],
      u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    return { f, r, u, V: new Float32Array([r[0], u[0], -f[0], r[1], u[1], -f[1], r[2], u[2], -f[2]]) };
  };
  function mesh(n, eye, B, pr, zr, T) {
    const { U } = pm,
      P = n.meta.p,
      rel = [P[0] - eye[0], P[1] - eye[1], P[2] - eye[2]];
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.f);
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(pm.p);
    bind(U, 'Z', n.z, 0);
    bind(U, 'C', n.c, 1);
    bind(U, 'H', n.h || n.c, 2);
    gl.uniform1f(U.hi, n.h ? n.hk : 0);
    gl.uniform1f(U.k, n.meta.k);
    gl.uniform3fv(U.rel, rel);
    gl.uniformMatrix3fv(U.V, false, B.V);
    gl.uniform4fv(U.pr, pr);
    gl.uniform2fv(U.zr, zr);
    gl.uniform1i(U.n, G);
    for (let i = 0; i < 6; i++) {
      gl.uniform1i(U.face, i);
      gl.drawElements(gl.TRIANGLES, Gn, gl.UNSIGNED_INT, 0);
    }
  }
  let N = 0;
  function draw(o) {
    if (!gl) boot();
    size();
    targets();
    N++;
    const w = cv.width,
      h = cv.height,
      asp = w / h,
      f = 1 / Math.tan(o.fov / 2),
      pr = [f, f * asp, 0, 0];
    /* fov is horizontal */ const near = o.near || 0.12,
      zr = [1, -2 * near],
      B = basis(o.yaw, o.pit),
      a = nodes.get(o.a),
      b = o.b && nodes.get(o.b);
    if (!a?.ok) return false;
    const { U } = pq;
    const off = hypot(o.eye[0] - a.meta.p[0], o.eye[1] - a.meta.p[1], o.eye[2] - a.meta.p[2]) > 1e-4,
      mv = off || (b?.ok && o.m > 0);
    gl.disable(gl.BLEND);
    if (mv) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      mesh(a, o.eye, B, pr, zr, fb[0]);
      if (b?.ok) mesh(b, o.eye, B, pr, zr, fb[1]);
    }
    gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, mv ? fb[2].f : null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(pq.p);
    gl.uniform1i(U.mode, mv ? 1 : 0);
    bind(U, 'A0', fb[0].c, 0, gl.TEXTURE_2D);
    bind(U, 'A1', fb[b?.ok ? 1 : 0].c, 1, gl.TEXTURE_2D);
    bind(U, 'D0', fb[0].d, 2, gl.TEXTURE_2D);
    bind(U, 'D1', fb[b?.ok ? 1 : 0].d, 3, gl.TEXTURE_2D);
    bind(U, 'C', a.c, 4);
    bind(U, 'H', a.h || a.c, 5);
    bind(U, 'Cn', (b?.ok ? b : a).c, 6);
    gl.uniform1f(U.hi, a.h ? a.hk : 0);
    gl.uniformMatrix3fv(U.V, false, B.V);
    gl.uniform4fv(U.pr, pr);
    gl.uniform2fv(U.zr, zr);
    gl.uniform2f(U.S, w, h);
    gl.uniform1f(U.m, b?.ok ? o.m : 0);
    gl.uniform1f(U.same, !b || a.meta.t === b.meta.t ? 1 : 0);
    gl.uniform1f(U.vig, 0.22);
    gl.uniform1f(U.t, N % 997);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (mv) {
      const { U } = pb,
        v = o.vel || [0, 0, 0],
        q = (x) => x[0] * v[0] + x[1] * v[1] + x[2] * v[2];
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.useProgram(pb.p);
      bind(U, 'A0', fb[2].c, 0, gl.TEXTURE_2D);
      gl.uniform4fv(U.pr, pr);
      gl.uniform3f(U.mv, q(B.r), q(B.u), q(B.f));
      gl.uniform2f(U.S, w, h);
      gl.uniform1f(U.vig, 0.22);
      gl.uniform1f(U.t, N % 997);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    for (const n of [a, b]) if (n?.h) n.hk = min(1, n.hk + 0.06);
    if (o.sign && api.after) api.after({ a, b: b?.ok ? b : null, B, pr, zr, eye: o.eye, m: o.m });
    return true;
  }
  let rf,
    rb = new Uint8Array(4);
  function depth(id, d) {
    const n = nodes.get(id);
    if (!n?.ok) return 0;
    const a = d.map(abs),
      i = a[0] >= a[1] && a[0] >= a[2] ? (d[0] > 0 ? 0 : 1) : a[1] >= a[2] ? (d[1] > 0 ? 2 : 3) : d[2] > 0 ? 4 : 5,
      M = max(...a),
      [s, t] = [
        [-d[2], -d[1]],
        [d[2], -d[1]],
        [d[0], d[2]],
        [d[0], -d[2]],
        [d[0], -d[1]],
        [-d[0], -d[1]],
      ][i].map((v) => (v / M + 1) / 2);
    rf ||= gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, rf);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, n.z, 0);
    gl.readPixels(min(511, (s * 512) | 0), min(511, (t * 512) | 0), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, rb);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const v = (rb[0] * 256 + rb[1]) / 8191;
    return v < 0.00006 ? 6e4 : n.meta.k / v;
  }
  const api = {
    nodes: {},
    coarse() {
      if (G > 128) {
        grid(G / 2);
        sessionStorage.lv = +(sessionStorage.lv || 0) + 1;
      }
      return G;
    },
    depth,
    DIST: DIRS,
    load,
    sharp,
    draw,
    basis,
    ok: (id) => !!nodes.get(id)?.ok,
    near: (id) => nodes.get(id),
    get gl() {
      return gl;
    },
    small,
  };
  return api;
}
