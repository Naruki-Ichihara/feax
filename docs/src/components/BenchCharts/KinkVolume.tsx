import {useEffect, useRef, useState} from 'react';
import * as THREE from 'three';
import {createRenderer, NoWebGL} from '../GLSafe';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';

/**
 * The kink band of a compressed fiber/resin cell as an animated volume: the resin's equivalent
 * shear strain of every load step (docs/tools/kink_volume.py -> static/data/kink.*), ray
 * marched through a 3D texture with the jet color map, the fibers transparent. The cell is
 * drawn in its deformed shape: every sample is pulled back through the step's displacement
 * (magnified by `warp`), and the steps are blended in time. A small load path beside it marks
 * the current step. Drag turns it. Fetched only near the viewport, paused off screen; with
 * reduced motion it shows the last step still.
 */

type Meta = {
  frames: number; dims: [number, number, number]; disp_dims: [number, number, number];
  size_mm: [number, number, number]; gamma_max: number; u_max_mm: number;
  strain: number[]; stress_MPa: number[];
  long: {rows: number; cols: number; warp: number; x_mm: [number, number]; z_mm: [number, number]};
  cross: {n: number; z_mm: number};
};

// the colors of a section code: 0 empty, 1 fiber, 2..255 the resin's gamma_eq on jet
const LUT = (() => {
  const t = new Uint8ClampedArray(256 * 4);
  for (let v = 1; v < 256; v++) {
    if (v === 1) { t.set([88, 91, 100, 255], 4); continue; }
    const s = (v - 2) / 253;
    const c = (o: number) => Math.max(0, Math.min(1, 1.5 - Math.abs(4 * s - o)));
    t.set([c(3) * 255, c(2) * 255, c(1) * 255, 255], 4 * v);
  }
  return t;
})();

/** One canvas per step of a section (rows bottom-up), for drawing with a cross-fade. */
function sectionFrames(bytes: Uint8Array, offset: number, frames: number, rows: number, cols: number) {
  return Array.from({length: frames}, (_, f) => {
    const cv = document.createElement('canvas');
    cv.width = cols;
    cv.height = rows;
    const img = new ImageData(cols, rows);
    const src = bytes.subarray(offset + f * rows * cols, offset + (f + 1) * rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = src[r * cols + c];
        img.data.set(LUT.subarray(4 * v, 4 * v + 4), ((rows - 1 - r) * cols + c) * 4);
      }
    }
    cv.getContext('2d')!.putImageData(img, 0, 0);
    return cv;
  });
}

const VERT = `
out vec3 vLocal;
void main() {
  vLocal = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

// local coordinates: x along the cell's z (the fibers), y along its x, z along its y.
const FRAG = `
precision highp float;
precision highp sampler3D;
in vec3 vLocal;
out vec4 outColor;
uniform sampler3D uVolA, uVolB, uDispA, uDispB;
uniform float uMix, uWarp, uStep, uOpacity;
uniform vec3 uHalf;        // half the cell, local units
uniform vec3 uBoxMin, uBoxMax;
uniform vec3 uCamLocal;
uniform vec3 uMmToLocal;   // mm of (cell x, cell y, cell z) -> local units

vec3 jet(float t) {
  t = clamp(t, 0.0, 1.0);
  return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}
vec3 toTex(vec3 p) {      // local -> texture coordinates of the cell (x, y, z)
  return vec3(p.y, p.z, p.x) / (2.0 * uHalf.yzx) + 0.5;
}
vec3 dispLocal(vec3 q) {  // displacement at texture coords q, in local units (x, y, z local)
  vec3 u = mix(texture(uDispA, q).xyz, texture(uDispB, q).xyz, uMix);
  vec3 l = u * uMmToLocal;            // cell (x, y, z)
  return vec3(l.z, l.x, l.y);
}
void main() {
  vec3 dir = normalize(vLocal - uCamLocal);
  vec3 inv = 1.0 / dir;
  vec3 t0 = (uBoxMin - uCamLocal) * inv, t1 = (uBoxMax - uCamLocal) * inv;
  vec3 tn = min(t0, t1), tf = max(t0, t1);
  float tin = max(max(tn.x, tn.y), max(tn.z, 0.0));
  float tout = min(min(tf.x, tf.y), tf.z);
  if (tout <= tin) discard;
  vec4 acc = vec4(0.0);
  float t = tin + uStep * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  for (int i = 0; i < 512; i++) {
    if (t > tout || acc.a > 0.97) break;
    vec3 p = uCamLocal + dir * t;
    // pull the sample back to the reference cell: X = x - w u(X), two fixed-point passes
    vec3 X = p - uWarp * dispLocal(toTex(p));
    X = p - uWarp * dispLocal(toTex(X));
    vec3 q = toTex(X);
    if (all(greaterThan(q, vec3(0.0))) && all(lessThan(q, vec3(1.0)))) {
      float v = mix(texture(uVolA, q).r, texture(uVolB, q).r, uMix);
      float s = clamp((v * 255.0 - 1.0) / 254.0, 0.0, 1.0);
      if (v > 0.5 / 255.0) {
        float a = (0.045 + 0.9 * pow(s, 1.3)) * uOpacity;
        vec3 c = jet(s);
        acc.rgb += (1.0 - acc.a) * a * c;
        acc.a += (1.0 - acc.a) * a;
      }
    }
    t += uStep;
  }
  if (acc.a < 0.003) discard;
  outColor = vec4(acc.rgb, acc.a);
}`;

async function fetchBytes(url: string) {
  const res = await fetch(url);
  const buf = new Uint8Array(await res.arrayBuffer());
  if (buf[0] !== 0x1f || buf[1] !== 0x8b) return buf;          // already decoded by the server
  const ds = new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip')));
  return new Uint8Array(await ds.arrayBuffer());
}

export default function KinkVolume({base, className, stageClassName, warp = 3}:
  {base: string; className?: string; stageClassName?: string; warp?: number}) {
  const [noGL, setNoGL] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const dot = useRef<SVGCircleElement>(null);
  const stepLabel = useRef<HTMLSpanElement>(null);
  const crossCv = useRef<HTMLCanvasElement>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [state, setState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');

  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    let disposed = false;
    let cleanup = () => {};

    const start = async () => {
      setState('loading');
      let m: Meta, bytes: Uint8Array, sl: Uint8Array;
      try {
        m = await (await fetch(`${base}.json`)).json();
        [bytes, sl] = await Promise.all([fetchBytes(`${base}.bin.gz`), fetchBytes(`${base}_slices.bin.gz`)]);
      } catch {
        if (!disposed) setState('error');
        return;
      }
      if (disposed) return;
      setMeta(m);
      const L = m.long;
      const crossF = sectionFrames(sl, m.frames * L.rows * L.cols, m.frames, m.cross.n, m.cross.n);
      const drawSection = (cv: HTMLCanvasElement | null, fr: HTMLCanvasElement[], a: number, b: number, w: number) => {
        if (!cv) return;
        if (cv.width !== fr[0].width) { cv.width = fr[0].width; cv.height = fr[0].height; }
        const g = cv.getContext('2d')!;
        g.clearRect(0, 0, cv.width, cv.height);
        g.globalAlpha = 1;
        g.drawImage(fr[a], 0, 0);
        if (w > 0.01) { g.globalAlpha = w; g.drawImage(fr[b], 0, 0); }
      };

      const renderer = createRenderer({antialias: false, alpha: true});
      if (!renderer) { setNoGL(true); return; }
      renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio || 1));
      el.appendChild(renderer.domElement);
      const scene = new THREE.Scene();

      const [nx, ny, nz] = m.dims, nv = nx * ny * nz;
      const [mx, my, mz] = m.disp_dims, nd = mx * my * mz;
      const vols: THREE.Data3DTexture[] = [], disps: THREE.Data3DTexture[] = [];
      const h16 = new Uint16Array(bytes.buffer, bytes.byteOffset + m.frames * nv, m.frames * nd * 3);
      for (let f = 0; f < m.frames; f++) {
        const v = new THREE.Data3DTexture(bytes.subarray(f * nv, (f + 1) * nv), nx, ny, nz);
        v.format = THREE.RedFormat;
        v.type = THREE.UnsignedByteType;
        v.minFilter = v.magFilter = THREE.LinearFilter;
        v.unpackAlignment = 1;
        v.needsUpdate = true;
        vols.push(v);
        const rgba = new Uint16Array(nd * 4);
        for (let i = 0; i < nd; i++) {
          rgba[4 * i] = h16[(f * nd + i) * 3];
          rgba[4 * i + 1] = h16[(f * nd + i) * 3 + 1];
          rgba[4 * i + 2] = h16[(f * nd + i) * 3 + 2];
        }
        const d = new THREE.Data3DTexture(rgba, mx, my, mz);
        d.format = THREE.RGBAFormat;
        d.type = THREE.HalfFloatType;
        d.minFilter = d.magFilter = THREE.LinearFilter;
        d.needsUpdate = true;
        disps.push(d);
      }

      // the cell's long side (its z, the fibers) spans 1 along local x
      const [sx, sy, sz] = m.size_mm;
      const k = 1 / sz;
      const half = new THREE.Vector3(sz * k / 2, sx * k / 2, sy * k / 2);
      const pad = warp * m.u_max_mm * k * 1.1 + 0.01;
      const boxMin = half.clone().negate().subScalar(pad), boxMax = half.clone().addScalar(pad);
      const material = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {
          uVolA: {value: vols[0]}, uVolB: {value: vols[0]},
          uDispA: {value: disps[0]}, uDispB: {value: disps[0]},
          uMix: {value: 0}, uWarp: {value: warp}, uStep: {value: 0.9 / nz}, uOpacity: {value: 1},
          uHalf: {value: half}, uBoxMin: {value: boxMin}, uBoxMax: {value: boxMax},
          uCamLocal: {value: new THREE.Vector3()}, uMmToLocal: {value: new THREE.Vector3(k, k, k)},
        },
        side: THREE.BackSide, transparent: true, depthWrite: false, premultipliedAlpha: true,
      });
      const size = boxMax.clone().sub(boxMin);
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(size.x, size.y, size.z), material);
      scene.add(mesh);

      const camera = new THREE.PerspectiveCamera(18, 1, 0.01, 20);
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.enableZoom = false;
      controls.enablePan = false;
      const frame = () => {
        // fit the cell's length to the width, from a little above and in front
        const hHalf = Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect);
        const dist = Math.max(0.5 / Math.tan(hHalf), 0.22 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
        camera.position.set(0, 0.32, 0.95).setLength(dist);
        controls.target.set(0, 0, 0);
        controls.update();
      };
      const resize = () => {
        const w = el.clientWidth, h = el.clientHeight;
        renderer.setSize(w, h, false);
        renderer.domElement.style.width = '100%';
        renderer.domElement.style.height = '100%';
        camera.aspect = w / Math.max(1, h);
        camera.updateProjectionMatrix();
        if (!touched) frame();
      };
      let touched = false;
      controls.addEventListener('start', () => { touched = true; });
      resize();
      const ro = new ResizeObserver(resize);
      ro.observe(el);

      const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const last = m.frames - 1;
      const FWD = 7, HOLD = 1.6, BACK = 1.4, REST = 0.6, CYCLE = FWD + HOLD + BACK + REST;
      const phase = (time: number) => {   // the step, fractional, along the loop
        if (reduce) return last;
        const c = Math.max(0, time) % CYCLE;
        if (c < FWD) return (c / FWD) * last;
        if (c < FWD + HOLD) return last;
        if (c < FWD + HOLD + BACK) {
          const u = (c - FWD - HOLD) / BACK;
          return last * (1 - u * u * (3 - 2 * u));
        }
        return 0;
      };
      const invModel = new THREE.Matrix4();
      const setStep = (sf: number) => {
        const a = Math.min(last, Math.floor(sf)), b = Math.min(last, a + 1), w = sf - a;
        const u = material.uniforms;
        u.uVolA.value = vols[a]; u.uVolB.value = vols[b];
        u.uDispA.value = disps[a]; u.uDispB.value = disps[b];
        u.uMix.value = w;
        const e = m.strain[a] + (m.strain[b] - m.strain[a]) * w;
        const s = m.stress_MPa[a] + (m.stress_MPa[b] - m.stress_MPa[a]) * w;
        const emax = Math.max(...m.strain), smax = Math.max(...m.stress_MPa);
        if (dot.current) {
          dot.current.setAttribute('cx', String(8 + (e / emax) * 164));
          dot.current.setAttribute('cy', String(92 - (s / smax) * 80));
        }
        drawSection(crossCv.current, crossF, a, b, w);
        if (stepLabel.current) stepLabel.current.textContent = `${(e * 100).toFixed(2)}% · ${Math.round(s)} MPa`;
      };

      let raf = 0, onScreen = true, t0 = performance.now();
      const loop = (now: number) => {
        controls.update();
        setStep(phase((now - t0) / 1000));
        mesh.updateMatrixWorld();
        invModel.copy(mesh.matrixWorld).invert();
        material.uniforms.uCamLocal.value.copy(camera.position).applyMatrix4(invModel);
        renderer.render(scene, camera);
        raf = onScreen ? requestAnimationFrame(loop) : 0;
      };
      raf = requestAnimationFrame(loop);
      const vis = new IntersectionObserver(([e]) => {
        onScreen = e.isIntersecting;
        if (onScreen && !raf) raf = requestAnimationFrame(loop);
      });
      vis.observe(el);
      setState('ready');

      cleanup = () => {
        cancelAnimationFrame(raf);
        vis.disconnect();
        ro.disconnect();
        controls.dispose();
        vols.forEach(v => v.dispose());
        disps.forEach(d => d.dispose());
        mesh.geometry.dispose();
        material.dispose();
        renderer.dispose();
        renderer.domElement.remove();
      };
      t0 = performance.now();
    };

    const near = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) {
        near.disconnect();
        start();
      }
    }, {rootMargin: '100% 0px'});
    near.observe(el);
    return () => {
      disposed = true;
      near.disconnect();
      cleanup();
    };
  }, [base, warp]);

  // the load path: nominal stress over applied strain, the current step marked
  const path = meta ? (() => {
    const emax = Math.max(...meta.strain), smax = Math.max(...meta.stress_MPa);
    return meta.strain.map((e, i) =>
      `${i ? 'L' : 'M'}${(8 + (e / emax) * 164).toFixed(1)},${(92 - (meta.stress_MPa[i] / smax) * 80).toFixed(1)}`).join(' ');
  })() : '';

  if (noGL) throw new NoWebGL();
  return (
    <div className={className}>
      <div className="kv-left">
        <figure className="kv-cross">
          <div className="kv-frame"><canvas ref={crossCv} /></div>
          <figcaption>
            Cross-section where the kink band forms: the fibers (grey) and the resin between them.
          </figcaption>
        </figure>
        <div className="kv-row">
          <figure className="kv-curve">
            <svg viewBox="0 0 180 112" aria-hidden="true">
              <path d="M8,10 V92 H172" fill="none" className="kv-axis" />
              <path d={path} fill="none" className="kv-path" />
              <circle ref={dot} r="4" cx="8" cy="92" className="kv-dot" />
              <text x="172" y="106" textAnchor="end" className="kv-tick">strain</text>
              <text x="12" y="10" className="kv-tick">stress</text>
            </svg>
            <span ref={stepLabel} className="kv-read" />
            {meta && <span className="kv-bar"><i />γ<sub>eq</sub> 0 – {meta.gamma_max}</span>}
          </figure>
        </div>
      </div>
      <div ref={box} className={stageClassName} data-state={state}
           role="img" aria-label="A compressed fiber and resin cell, its resin's shear strain localizing into a kink band; drag to turn it">
        {state !== 'ready' && <span className="kv-msg">{state === 'error' ? 'The volume could not be loaded.' : 'Loading the volume…'}</span>}
      </div>
    </div>
  );
}
