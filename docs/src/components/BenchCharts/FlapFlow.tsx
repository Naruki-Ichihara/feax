import {useEffect, useRef, useState} from 'react';
import * as THREE from 'three';
import {createRenderer, NoWebGL} from '../GLSafe';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';

/* The one-way XLB -> FEAX example (examples/coupling/xlb_feax_flap): tracers carried by the
   time-averaged 3D channel flow, and the flap the flow's force bends, magnified. Data from
   docs/tools/flap_web_data.py; lattice cells (1 mm) with y up. */

type Data = {
  nx: number; ny: number; nz: number; lines: number; samples: number;
  dtSample: number; uRef: number; deflMm: number;
  count: Uint16Array; path: Uint16Array; speed: Uint8Array;
  nodes: Float32Array; disp: Float32Array; quads: Uint32Array; sens: Float32Array;
};

async function load(url: string): Promise<Data> {
  const res = await fetch(url);
  let buf = new Uint8Array(await res.arrayBuffer());
  if (buf[0] === 0x1f && buf[1] === 0x8b) {
    const ds = new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip')));
    buf = new Uint8Array(await ds.arrayBuffer());
  }
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const dv = new DataView(ab);
  if (String.fromCharCode(...buf.subarray(0, 4)) !== 'FXF1') throw new Error('flap: bad magic');
  const u = (i: number) => dv.getUint32(4 + 4 * i, true);
  const [nx, ny, nz, lines, samples, nNodes, nQuads] = [0, 1, 2, 3, 4, 5, 6].map(u);
  const f = (i: number) => dv.getFloat32(32 + 4 * i, true);
  let o = 44;
  const take = <T,>(make: (b: ArrayBuffer, o: number, n: number) => T, n: number, bytes: number) => {
    // copy so every typed array starts on its own alignment
    const t = make(ab.slice(o, o + n * bytes), 0, n); o += n * bytes; return t;
  };
  const count = take((b, s, n) => new Uint16Array(b, s, n), lines, 2);
  const path = take((b, s, n) => new Uint16Array(b, s, n), lines * samples * 3, 2);
  const speed = take((b, s, n) => new Uint8Array(b, s, n), lines * samples, 1);
  const nodes = take((b, s, n) => new Float32Array(b, s, n), nNodes * 3, 4);
  const disp = take((b, s, n) => new Float32Array(b, s, n), nNodes * 3, 4);
  const quads = take((b, s, n) => new Uint32Array(b, s, n), nQuads * 4, 4);
  const h = new DataView(ab, o, nQuads * 2);
  const sens = new Float32Array(nQuads);
  for (let i = 0; i < nQuads; i++) sens[i] = half(h.getUint16(2 * i, true));
  return {nx, ny, nz, lines, samples, dtSample: f(0), uRef: f(1), deflMm: f(2),
    count, path, speed, nodes, disp, quads, sens};
}

function half(h: number) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}

const GAP = 40, RATE = 38, PULSE = 22;   // samples: dark gap between pulses, speed (per s), pulse length

// streamlines: every path drawn faintly, colored by speed, with a pulse of light that runs
// along it at the flow's own speed (one sample per 1/RATE s)
const VERT = /* glsl */`
attribute float aSpeed;
attribute float aS;
attribute vec2 aLine;     // valid samples, phase in [0, 1)
varying float vSpeed;
varying float vS;
varying vec2 vLine;
void main() {
  vSpeed = aSpeed; vS = aS; vLine = aLine;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const FRAG = /* glsl */`
uniform float uTime;
uniform float uPulse;
varying float vSpeed;
varying float vS;
varying vec2 vLine;
void main() {
  float period = vLine.x + ${GAP}.0;
  float head = mod(uTime * ${RATE}.0 + vLine.y * period, period);
  float d = head - vS;                       // samples behind the pulse head
  float pulse = d >= 0.0 ? exp(-d / ${PULSE}.0) : 0.0;
  float edge = clamp(min(vS, vLine.x - 1.0 - vS) / 8.0, 0.0, 1.0);
  vec3 a = vec3(0.10, 0.22, 0.55), b = vec3(0.25, 0.62, 0.95), c = vec3(0.92, 0.97, 1.0);
  float s = clamp(vSpeed, 0.0, 1.0);
  vec3 col = s < 0.6 ? mix(a, b, s / 0.6) : mix(b, c, (s - 0.6) / 0.4);
  float k = edge * (uPulse > 0.0 ? 0.16 + 1.1 * pulse : 0.45);
  gl_FragColor = vec4(col * k, 1.0);
}`;

function flapColour(t: number, out: THREE.Color) {
  // |u| ramp: graphite -> accent orange -> pale
  const a = new THREE.Color('#33363d'), b = new THREE.Color('#f07420'), c = new THREE.Color('#ffe0c2');
  return t < 0.65 ? out.copy(a).lerp(b, t / 0.65) : out.copy(b).lerp(c, (t - 0.65) / 0.35);
}

export default function FlapFlow({src, className, mag = 20}: {src: string; className?: string; mag?: number}) {
  const [noGL, setNoGL] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [meta, setMeta] = useState<{uRef: number; deflMm: number} | null>(null);

  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    let disposed = false;
    let cleanup = () => {};
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const start = () => {
      setState('loading');
      load(src).then(d => {
        if (disposed) return;
        const renderer = createRenderer({antialias: true, alpha: true});
        if (!renderer) { setNoGL(true); return; }
        renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
        el.appendChild(renderer.domElement);
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(28, 1, 1, 2000);
        const center = new THREE.Vector3(d.nx / 2, d.ny / 2 - 4, d.nz / 2);
        const dir = new THREE.Vector3(-0.55, 0.5, 1).normalize();
        const controls = new OrbitControls(camera, renderer.domElement);
        controls.target.copy(center);
        controls.enableDamping = true;
        controls.enableZoom = false;
        controls.enablePan = false;

        // channel: box edges and a faint floor grid
        const ink = new THREE.Color('#ececee');
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(d.nx, d.ny, d.nz)),
          new THREE.LineBasicMaterial({color: ink, transparent: true, opacity: 0.28}));
        edges.position.set(d.nx / 2, d.ny / 2, d.nz / 2);
        scene.add(edges);
        const g: number[] = [];
        for (let x = 0; x <= d.nx; x += 16) g.push(x, 0, 0, x, 0, d.nz);
        for (let z = 0; z <= d.nz; z += 16) g.push(0, 0, z, d.nx, 0, z);
        const gridGeo = new THREE.BufferGeometry();
        gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(g, 3));
        const grid = new THREE.LineSegments(gridGeo,
          new THREE.LineBasicMaterial({color: ink, transparent: true, opacity: 0.07}));
        scene.add(grid);
        // inlet face, lightly filled
        const inlet = new THREE.Mesh(new THREE.PlaneGeometry(d.nz, d.ny),
          new THREE.MeshBasicMaterial({color: '#4fa3e0', transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false}));
        inlet.rotation.y = Math.PI / 2;
        inlet.position.set(0, d.ny / 2, d.nz / 2);
        scene.add(inlet);

        // the lattice: every node of the mid-plane z = nz/2
        const lat: number[] = [];
        for (let x = 0; x < d.nx; x++) for (let y = 0; y < d.ny; y++) lat.push(x + 0.5, y + 0.5, d.nz / 2);
        const latGeo = new THREE.BufferGeometry();
        latGeo.setAttribute('position', new THREE.Float32BufferAttribute(lat, 3));
        scene.add(new THREE.Points(latGeo, new THREE.PointsMaterial({
          color: ink, size: 1.6, sizeAttenuation: false, transparent: true, opacity: 0.32, depthWrite: false})));

        // flap: the voxel surface, displaced, flat-shaded and colored by |u|
        const nQ = d.quads.length / 4;
        const nN = d.nodes.length / 3;
        const umag = new Float32Array(nN);
        for (let i = 0; i < nN; i++)
          umag[i] = Math.hypot(d.disp[3 * i], d.disp[3 * i + 1], d.disp[3 * i + 2]);
        const pos = new Float32Array(nQ * 6 * 3), col = new Float32Array(nQ * 6 * 3);
        const corner = [0, 1, 2, 0, 2, 3];
        const c = new THREE.Color();
        for (let q = 0; q < nQ; q++) for (let k = 0; k < 6; k++) {
          const n = d.quads[4 * q + corner[k]];
          flapColour(umag[n], c);
          col.set([c.r, c.g, c.b], (6 * q + k) * 3);
        }
        const flapGeo = new THREE.BufferGeometry();
        flapGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        flapGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
        const flap = new THREE.Mesh(flapGeo, new THREE.MeshStandardMaterial({
          vertexColors: true, flatShading: true, roughness: 0.55, metalness: 0.05, side: THREE.DoubleSide}));
        scene.add(flap);
        const wirePos = new Float32Array(nQ * 8 * 3);
        const wireGeo = new THREE.BufferGeometry();
        wireGeo.setAttribute('position', new THREE.BufferAttribute(wirePos, 3));
        const wire = new THREE.LineSegments(wireGeo,
          new THREE.LineBasicMaterial({color: '#0b0c0e', transparent: true, opacity: 0.45}));
        scene.add(wire);
        const setMag = (m: number) => {
          const p = (n: number, out: Float32Array, at: number) => {
            out[at] = d.nodes[3 * n] + m * d.deflMm * d.disp[3 * n];
            out[at + 1] = d.nodes[3 * n + 1] + m * d.deflMm * d.disp[3 * n + 1];
            out[at + 2] = d.nodes[3 * n + 2] + m * d.deflMm * d.disp[3 * n + 2];
          };
          for (let q = 0; q < nQ; q++) {
            for (let k = 0; k < 6; k++) p(d.quads[4 * q + corner[k]], pos, (6 * q + k) * 3);
            for (let e = 0; e < 4; e++) {
              p(d.quads[4 * q + e], wirePos, (8 * q + 2 * e) * 3);
              p(d.quads[4 * q + ((e + 1) % 4)], wirePos, (8 * q + 2 * e + 1) * 3);
            }
          }
          flapGeo.attributes.position.needsUpdate = true;
          wireGeo.attributes.position.needsUpdate = true;
          flapGeo.computeVertexNormals();
          flapGeo.computeBoundingSphere();
        };
        // undeformed outline
        let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < nN; i++) for (let a = 0; a < 3; a++) {
          lo[a] = Math.min(lo[a], d.nodes[3 * i + a]); hi[a] = Math.max(hi[a], d.nodes[3 * i + a]);
        }
        const ghost = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])),
          new THREE.LineDashedMaterial({color: ink, transparent: true, opacity: 0.45, dashSize: 1.2, gapSize: 1.2}));
        ghost.position.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
        ghost.computeLineDistances();
        scene.add(ghost);

        scene.add(new THREE.HemisphereLight('#dfe8ff', '#202226', 1.6));
        const sun = new THREE.DirectionalLight('#ffffff', 2.2);
        sun.position.set(-60, 120, 140);
        scene.add(sun);

        // streamlines
        const L = Math.max(d.nx, d.ny, d.nz) / 65535, S = d.samples;
        let nSeg = 0;
        for (let l = 0; l < d.lines; l++) nSeg += Math.max(0, d.count[l] - 1);
        const lp = new Float32Array(nSeg * 6), lsp = new Float32Array(nSeg * 2),
          lss = new Float32Array(nSeg * 2), lln = new Float32Array(nSeg * 4);
        let v = 0;
        for (let l = 0; l < d.lines; l++) {
          const cnt = d.count[l], base = l * S, ph = ((l * 2654435761) % 1000) / 1000;
          for (let k = 0; k < cnt - 1; k++) for (const j of [k, k + 1]) {
            const q = (base + j) * 3;
            lp[3 * v] = d.path[q] * L; lp[3 * v + 1] = d.path[q + 1] * L; lp[3 * v + 2] = d.path[q + 2] * L;
            lsp[v] = d.speed[base + j] / 255; lss[v] = j;
            lln[2 * v] = cnt; lln[2 * v + 1] = ph;
            v++;
          }
        }
        const sGeo = new THREE.BufferGeometry();
        sGeo.setAttribute('position', new THREE.BufferAttribute(lp, 3));
        sGeo.setAttribute('aSpeed', new THREE.BufferAttribute(lsp, 1));
        sGeo.setAttribute('aS', new THREE.BufferAttribute(lss, 1));
        sGeo.setAttribute('aLine', new THREE.BufferAttribute(lln, 2));
        const tMat = new THREE.ShaderMaterial({vertexShader: VERT, fragmentShader: FRAG,
          uniforms: {uTime: {value: 0}, uPulse: {value: still ? 0 : 1}},
          transparent: true, depthWrite: false, blending: THREE.AdditiveBlending});
        scene.add(new THREE.LineSegments(sGeo, tMat));

        const resize = () => {
          const w = el.clientWidth, h = el.clientHeight;
          renderer.setSize(w, h, false);
          renderer.domElement.style.width = '100%';
          renderer.domElement.style.height = '100%';
          camera.aspect = w / Math.max(1, h);
          camera.updateProjectionMatrix();
          const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
          const dist = Math.max(d.nx * 0.5 / (t * camera.aspect), d.ny * 0.95 / t);
          camera.position.copy(center).addScaledVector(dir, dist);
        };
        const ro = new ResizeObserver(resize);
        ro.observe(el);
        resize();
        setMeta({uRef: d.uRef, deflMm: d.deflMm});
        setState('ready');

        let raf = 0, onScreen = true, t0 = -1, shown = -1;
        const loop = (now: number) => {
          if (t0 < 0) t0 = now;
          const time = still ? 2.5 : (now - t0) / 1000;
          // the flap bends as the flow arrives, then holds
          const ramp = still ? 1 : THREE.MathUtils.smootherstep(time, 0.6, 2.6);
          if (ramp !== shown) { setMag(mag * ramp); shown = ramp; }
          tMat.uniforms.uTime.value = time;
          controls.update();
          renderer.render(scene, camera);
          raf = onScreen && !still ? requestAnimationFrame(loop) : 0;
        };
        raf = requestAnimationFrame(loop);
        if (still) controls.addEventListener('change', () => renderer.render(scene, camera));
        const vis = new IntersectionObserver(([e]) => {
          onScreen = e.isIntersecting;
          if (onScreen && !raf && !still) raf = requestAnimationFrame(loop);
        });
        vis.observe(el);

        cleanup = () => {
          cancelAnimationFrame(raf);
          vis.disconnect();
          ro.disconnect();
          controls.dispose();
          scene.traverse(o => {
            const m = o as THREE.Mesh;
            if (m.geometry) m.geometry.dispose();
            if (m.material) (m.material as THREE.Material).dispose();
          });
          renderer.dispose();
          renderer.domElement.remove();
        };
      }).catch(() => !disposed && setState('error'));
    };

    const near = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { near.disconnect(); start(); }
    }, {rootMargin: '100% 0px'});
    near.observe(el);
    return () => { disposed = true; near.disconnect(); cleanup(); };
  }, [src, mag]);

  const uPhys = meta ? meta.uRef * 2 : 0;   // lattice 0.05 <-> 0.1 m/s
  if (noGL) throw new NoWebGL();
  return (
    <div ref={box} className={className}>
      {state !== 'ready' && <span>{state === 'error' ? 'Could not load the flow.' : 'Loading…'}</span>}
      {meta && (
        <div className="ff-legend" aria-hidden="true">
          <div><i className="ff-flow" /><span>flow speed, 0 – {uPhys.toFixed(2)} m/s</span></div>
          <div><i className="ff-flap" /><span>flap |u|, 0 – {meta.deflMm.toFixed(2)} mm, shown ×{mag}</span></div>
        </div>
      )}
    </div>
  );
}
