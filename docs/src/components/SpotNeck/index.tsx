import {useEffect, useRef, useState} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import * as THREE from 'three';
import {createRenderer, NoWebGL} from '../GLSafe';

/**
 * "Move the neck": Spot's head follows the visitor's pointer.
 *
 * Spot (Keenan Crane's CC0 cow) was filled with TET4 elements and solved with FEAX for a unit
 * traction on the head along x, y and z, hooves clamped: three linear-elastic solutions,
 * exported by docs/tools/spot_neck_data.py into static/data/spot_neck.bin ("FXS1"). Linear
 * elasticity superposes exactly, so the response to a pull of the head in any direction with
 * any magnitude is a weighted sum of those three fields, formed here on the GPU every frame.
 */

type SpotData = {
  nodes: number;
  fields: number;
  head: THREE.Vector3;
  position: Float32Array;
  index: Uint32Array;
  data: Uint16Array;        // float16 [fields, nodes, 3]
  stress: Uint16Array;      // float16 [fields, nodes, 6]: xx, yy, zz, xy, yz, zx
};

export type Pull = {dir: [number, number, number]; amount: number; live: boolean};
export type Mode = 'displacement' | 'stress';

function parse(buffer: ArrayBuffer): SpotData {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== 'FXS2') throw new Error('spot_neck.bin: bad magic');
  const header = new Uint32Array(buffer, 4, 3);
  const nodes = header[0], tris = header[1], fields = header[2];
  let off = 16;
  const h = new Float32Array(buffer, off, 3); off += 12;
  const head = new THREE.Vector3(h[0], h[1], h[2]);
  const position = new Float32Array(buffer, off, nodes * 3); off += nodes * 12;
  const index = new Uint32Array(buffer, off, tris * 3); off += tris * 12;
  const data = new Uint16Array(buffer, off, fields * nodes * 3); off += fields * nodes * 6;
  const stress = new Uint16Array(buffer, off, fields * nodes * 6);
  return {nodes, fields, head, position, index, data, stress};
}

// The displacement fields as one half-float texture: texel (node, field) = (ux, uy, uz, 0).
function fieldTexture(d: SpotData): THREE.DataTexture {
  const out = new Uint16Array(d.nodes * d.fields * 4);
  for (let j = 0; j < d.fields; j++) {
    for (let i = 0; i < d.nodes; i++) {
      const src = (j * d.nodes + i) * 3, dst = (j * d.nodes + i) * 4;
      out[dst] = d.data[src]; out[dst + 1] = d.data[src + 1]; out[dst + 2] = d.data[src + 2];
    }
  }
  const tex = new THREE.DataTexture(out, d.nodes, d.fields, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.needsUpdate = true;
  return tex;
}

// The stress tensors as a second texture, two texels per (node, field):
// row 2j = (xx, yy, zz, xy), row 2j + 1 = (yz, zx, 0, 0).
function stressTexture(d: SpotData): THREE.DataTexture {
  const out = new Uint16Array(d.nodes * d.fields * 2 * 4);
  for (let j = 0; j < d.fields; j++) {
    for (let i = 0; i < d.nodes; i++) {
      const src = (j * d.nodes + i) * 6;
      const a = ((2 * j) * d.nodes + i) * 4, b = ((2 * j + 1) * d.nodes + i) * 4;
      out[a] = d.stress[src]; out[a + 1] = d.stress[src + 1]; out[a + 2] = d.stress[src + 2]; out[a + 3] = d.stress[src + 3];
      out[b] = d.stress[src + 4]; out[b + 1] = d.stress[src + 5];
    }
  }
  const tex = new THREE.DataTexture(out, d.nodes, 2 * d.fields, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.needsUpdate = true;
  return tex;
}

function triEdges(index: Uint32Array): Uint32Array {
  const seen = new Set<number>();
  const out: number[] = [];
  const push = (a: number, b: number) => {
    const key = a < b ? a * 1e6 + b : b * 1e6 + a;
    if (seen.has(key)) return;
    seen.add(key);
    out.push(a, b);
  };
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i], b = index[i + 1], c = index[i + 2];
    push(a, b); push(b, c); push(c, a);
  }
  return new Uint32Array(out);
}

const RAMP = [
  [132, 132, 130], [160, 158, 154], [192, 186, 176],
  [228, 196, 160], [250, 186, 128], [255, 178, 107],
];

function rampTexture(): THREE.DataTexture {
  const n = 256;
  const data = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * (RAMP.length - 1);
    const k = Math.min(Math.floor(t), RAMP.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) data[4 * i + c] = Math.round(RAMP[k][c] * (1 - f) + RAMP[k + 1][c] * f);
    data[4 * i + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, n, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

const MAXW = 4;

const VERT = /* glsl */ `
  precision highp float;
  precision highp sampler2D;
  in float vid;
  uniform sampler2D uFields;
  uniform sampler2D uStress;
  uniform float uW[${MAXW}];
  uniform int uNW;
  uniform float uAmp;
  out float vMag;
  out float vVm;
  out vec3 vWorld;
  void main() {
    vec3 d = vec3(0.0);
    vec4 sa = vec4(0.0);   // xx, yy, zz, xy
    vec2 sb = vec2(0.0);   // yz, zx
    for (int j = 0; j < ${MAXW}; j++) {
      if (j >= uNW) break;
      if (uW[j] != 0.0) {
        d += uW[j] * texelFetch(uFields, ivec2(int(vid), j), 0).xyz;
        sa += uW[j] * texelFetch(uStress, ivec2(int(vid), 2 * j), 0);
        sb += uW[j] * texelFetch(uStress, ivec2(int(vid), 2 * j + 1), 0).xy;
      }
    }
    vMag = length(d);
    // von Mises of the summed tensor: stress is linear in the load, its norm is not.
    vec3 dd = vec3(sa.x - sa.y, sa.y - sa.z, sa.z - sa.x);
    vVm = sqrt(0.5 * dot(dd, dd) + 3.0 * (sa.w * sa.w + dot(sb, sb)));
    vec3 p = position + uAmp * d;
    vec4 world = modelMatrix * vec4(p, 1.0);
    vWorld = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const FRAG_FACE = /* glsl */ `
  precision highp float;
  uniform sampler2D uRamp;
  uniform float uMagMax;
  uniform float uMix;
  uniform vec3 uLight;
  in float vMag;
  in float vVm;
  in vec3 vWorld;
  out vec4 outColor;
  void main() {
    vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
    float lambert = 0.55 + 0.45 * abs(dot(n, normalize(uLight)));
    // uMix 0: color by displacement magnitude; 1: by von Mises stress. The stress is
    // concentrated at the neck and the hooves, so its ramp is compressed (gamma 0.6) to keep
    // the gradient over the body readable.
    float su = clamp(vMag / uMagMax, 0.0, 1.0);
    float ss = pow(clamp(vVm / uMagMax, 0.0, 1.0), 0.6);
    vec3 c = texture(uRamp, vec2(mix(su, ss, uMix), 0.5)).rgb;
    outColor = vec4(c * lambert, 1.0);
  }
`;

const FRAG_EDGE = /* glsl */ `
  precision highp float;
  uniform float uOpacity;
  in float vMag;
  in float vVm;
  in vec3 vWorld;
  out vec4 outColor;
  void main() { outColor = vec4(0.12, 0.12, 0.13, uOpacity); }
`;

// How far the head moves, in model units (height 100), for a pull of magnitude 1.
const AMP = 16;

export default function SpotNeck({className, mode = 'displacement', onLoad}:
    {className?: string; mode?: Mode; onLoad?: (p: Pull) => void}) {
  const [noGL, setNoGL] = useState(false);
  const mount = useRef<HTMLDivElement>(null);
  const dataUrl = useBaseUrl('/data/spot_neck.bin');
  const onLoadRef = useRef(onLoad);
  onLoadRef.current = onLoad;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const el = mount.current;
    if (!el) return;
    let disposed = false;
    let raf = 0;
    let visible = true;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const renderer = createRenderer({antialias: true, alpha: true, powerPreference: 'high-performance'});
    if (!renderer) { setNoGL(true); return; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, 1, 1, 2000);

    // The ground: a disc under the hooves.
    const ground = new THREE.Mesh(
      new THREE.CircleGeometry(60, 64),
      new THREE.MeshBasicMaterial({color: 0xb5b2ac, side: THREE.DoubleSide, transparent: true, opacity: 0.5}));
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(0, -50.3, 10);
    scene.add(ground);

    const uniforms = {
      uFields: {value: null as THREE.DataTexture | null},
      uStress: {value: null as THREE.DataTexture | null},
      uW: {value: new Float32Array(MAXW)}, uNW: {value: 0}, uAmp: {value: AMP},
      uMagMax: {value: 1.0}, uMix: {value: 0.0}, uRamp: {value: rampTexture()},
      uLight: {value: new THREE.Vector3(-0.4, 0.9, -0.6)},
    };

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    // Camera: three-quarter view from the head's side (the head looks towards -z).
    const az = -2.35, elv = 0.22, r = 300;
    const look = new THREE.Vector3(0, -4, 0);
    camera.position.set(look.x + r * Math.cos(elv) * Math.sin(az), look.y + r * Math.sin(elv),
                        look.z + r * Math.cos(elv) * Math.cos(az));
    camera.lookAt(look);
    camera.updateMatrixWorld();
    // The camera's screen axes in world space: a pointer offset maps to a world pull direction.
    const right = new THREE.Vector3(), up = new THREE.Vector3();
    camera.matrixWorld.extractBasis(right, up, new THREE.Vector3());

    // --- the pull: where the pointer drags the head --------------------------------------
    let head: THREE.Vector3 | null = null;
    let nFields = 0;
    const pointer = {x: 0, y: 0, inside: false, last: -1e9};
    const cur = {x: 0, y: 0, z: -1, m: 0};          // smoothed pull direction and magnitude
    const goal = {x: 0, y: 0, z: -1, m: 0};

    const toScreen = (v: THREE.Vector3) => {
      const p = v.clone().project(camera);
      return {x: (p.x + 1) / 2 * el.clientWidth, y: (1 - p.y) / 2 * el.clientHeight};
    };

    const onMove = (e: PointerEvent) => {
      const rct = el.getBoundingClientRect();
      pointer.x = e.clientX - rct.left;
      pointer.y = e.clientY - rct.top;
      pointer.inside = pointer.x >= 0 && pointer.y >= 0 && pointer.x <= rct.width && pointer.y <= rct.height;
      if (pointer.inside) pointer.last = performance.now();
    };
    const onLeave = () => { pointer.inside = false; };
    el.addEventListener('pointermove', onMove, {passive: true});
    el.addEventListener('pointerdown', onMove, {passive: true});
    el.addEventListener('pointerleave', onLeave);

    const aimFromPointer = () => {
      if (!head) return;
      // The head is pulled towards the pointer, in the camera's screen plane.
      const c = toScreen(head);
      const ox = pointer.x - c.x, oy = pointer.y - c.y;
      const dist = Math.hypot(ox, oy);
      const reach = 0.3 * Math.min(el.clientWidth, el.clientHeight);
      if (dist < 1e-6) return;
      const d = right.clone().multiplyScalar(ox / dist).addScaledVector(up, -oy / dist);
      goal.x = d.x; goal.y = d.y; goal.z = d.z;
      goal.m = THREE.MathUtils.clamp(dist / reach, 0.0, 1.0);     // further = harder
    };

    const idle = (t: number) => {
      // Nobody pulling: Spot looks around.
      const v = new THREE.Vector3(Math.sin(0.7 * t), 0.45 * Math.sin(1.1 * t + 1), 0.5 * Math.cos(0.7 * t)).normalize();
      goal.x = v.x; goal.y = v.y; goal.z = v.z;
      goal.m = 0.55 + 0.2 * Math.sin(0.9 * t);
    };

    const io = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; });
    io.observe(el);
    const onVis = () => { visible = !document.hidden; };
    document.addEventListener('visibilitychange', onVis);

    let geometry: THREE.BufferGeometry | null = null;
    let edges: THREE.BufferGeometry | null = null;

    fetch(dataUrl).then(r => r.arrayBuffer()).then(buf => {
      if (disposed) return;
      const d = parse(buf);
      head = d.head;
      nFields = d.fields;
      uniforms.uFields.value = fieldTexture(d);
      uniforms.uStress.value = stressTexture(d);
      uniforms.uNW.value = d.fields;
      const vid = new Float32Array(d.nodes);
      for (let i = 0; i < d.nodes; i++) vid[i] = i;
      geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(d.position, 3));
      geometry.setAttribute('vid', new THREE.BufferAttribute(vid, 1));
      geometry.setIndex(new THREE.BufferAttribute(d.index, 1));
      const faceMat = new THREE.ShaderMaterial({
        uniforms, vertexShader: VERT, fragmentShader: FRAG_FACE, side: THREE.DoubleSide,
        glslVersion: THREE.GLSL3, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
      const faces = new THREE.Mesh(geometry, faceMat);
      edges = new THREE.BufferGeometry();
      edges.setAttribute('position', geometry.getAttribute('position'));
      edges.setAttribute('vid', geometry.getAttribute('vid'));
      edges.setIndex(new THREE.BufferAttribute(triEdges(d.index), 1));
      const lines = new THREE.LineSegments(edges, new THREE.ShaderMaterial({
        uniforms: {...uniforms, uOpacity: {value: 0.16}},
        vertexShader: VERT, fragmentShader: FRAG_EDGE, transparent: true, depthWrite: false,
        glslVersion: THREE.GLSL3,
      }));
      scene.add(faces, lines);
      setReady(true);
    }).catch(err => console.error(err));

    const start = performance.now();
    let lastReport = 0;
    const frame = () => {
      raf = requestAnimationFrame(frame);
      if (!visible || nFields === 0) return;
      const now = performance.now();
      const t = (now - start) / 1000;
      const live = pointer.inside || now - pointer.last < 2500;
      if (reduced) { goal.x = 0.6; goal.y = 0.3; goal.z = -0.74; goal.m = 0.8; }
      else if (live && pointer.inside) aimFromPointer();
      else if (!live) idle(t);
      // Ease towards the goal: the neck responds, it does not snap.
      const k = live ? 0.16 : 0.05;
      cur.x += (goal.x - cur.x) * k;
      cur.y += (goal.y - cur.y) * k;
      cur.z += (goal.z - cur.z) * k;
      cur.m += (goal.m - cur.m) * k;
      // Weights: the pull vector, one component per unit-load field (x, y, z).
      const w = uniforms.uW.value;
      w.fill(0);
      w[0] = cur.x * cur.m; w[1] = cur.y * cur.m; w[2] = cur.z * cur.m;
      uniforms.uMagMax.value = Math.max(0.35, cur.m);
      // The coloring switches with a short fade rather than a cut.
      const mixGoal = modeRef.current === 'stress' ? 1 : 0;
      uniforms.uMix.value += (mixGoal - uniforms.uMix.value) * 0.15;
      renderer.render(scene, camera);
      if (now - lastReport > 80 && onLoadRef.current) {
        lastReport = now;
        onLoadRef.current({dir: [cur.x, cur.y, cur.z], amount: cur.m, live});
      }
      if (reduced) cancelAnimationFrame(raf);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect(); io.disconnect();
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerdown', onMove);
      el.removeEventListener('pointerleave', onLeave);
      document.removeEventListener('visibilitychange', onVis);
      geometry?.dispose(); edges?.dispose();
      uniforms.uRamp.value.dispose(); uniforms.uFields.value?.dispose(); uniforms.uStress.value?.dispose();
      ground.geometry.dispose(); (ground.material as THREE.Material).dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [dataUrl]);

  if (noGL) throw new NoWebGL();
  return <div ref={mount} className={className} data-ready={ready ? '1' : '0'} role="img"
              aria-label="Spot the cow, whose head follows the pointer as its neck bends" />;
}
