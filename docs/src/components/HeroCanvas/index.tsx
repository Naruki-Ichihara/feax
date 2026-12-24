import {useEffect, useRef, useState} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import * as THREE from 'three';
import {createRenderer, NoWebGL} from '../GLSafe';

/**
 * The landing hero: the GE jet engine bracket, topology-optimized by FEAX on a
 * narrow-band voxel grid, seen as an X-ray while its resolution rises. The
 * density field of every level of the multiresolution run (2.4, 1.2, 0.6 and
 * 0.3 mm cells) is a 3D texture, ray-marched with nearest sampling so the
 * voxels are drawn as they are; one level dissolves into the next by
 * interpolating the two fields. Once the finest level is in, the X-ray
 * dissolves into a line drawing of the finished part: the silhouettes of the
 * smoothed density isosurface, which then stays while the camera orbits. The
 * thin straight lines are the edges of the original bracket's CAD model, the
 * design domain the optimizer started from. Data: static/data/ge_bracket_*,
 * written by docs/tools/ge_bracket_hero_data.py.
 */

export type Stage = {
  level: number;     // 0 = coarsest … n-1 = finest
  h: number;         // cell size, mm
  cells: number;     // design cells on the narrow band
  dims: [number, number, number];
  solid: boolean;    // true once the X-ray is giving way to the finished surface
  settled: boolean;  // true once the finished surface has landed
};

type Volume = {
  kind: number;      // 0 occupancy, 1 domain, 2 design level
  h: number;
  dims: [number, number, number];
  cells: number;
  data: Uint8Array; // one byte per voxel, 0..255, x fastest
};

type Container = {origin: number[]; size: number[]; volumes: Volume[]};

async function fetchBuffer(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  // The files are gzip on disk. Some servers decode them in transit; the magic says which.
  if (head[0] === 0x1f && head[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') throw new Error(`${url}: no DecompressionStream`);
    const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer();
  }
  return buf;
}

// Expand packed voxels (bits per voxel, most significant first) to one byte each, 0..255.
function unpack(src: Uint8Array, bits: number, count: number): Uint8Array {
  if (bits === 8) return src.slice(0, count);
  const out = new Uint8Array(count);
  const per = 8 / bits;
  const mask = (1 << bits) - 1;
  const gain = 255 / mask;
  for (let i = 0; i < count; i++) {
    const byte = src[(i / per) | 0];
    const shift = 8 - bits * ((i % per) + 1);
    out[i] = ((byte >> shift) & mask) * gain;
  }
  return out;
}

// "FXV1" (docs/tools/ge_bracket_hero_data.py): n_volumes, box origin and size; per volume kind,
// h, dims, cells, bits, n_bytes, packed data.
function parse(buffer: ArrayBuffer): Container {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== 'FXV1') throw new Error('ge_bracket .fxv: bad magic');
  const dv = new DataView(buffer);
  const n = dv.getUint32(4, true);
  const f = (o: number) => dv.getFloat32(o, true);
  const origin = [f(8), f(12), f(16)];
  const size = [f(20), f(24), f(28)];
  let off = 32;
  const volumes: Volume[] = [];
  for (let m = 0; m < n; m++) {
    const kind = dv.getUint32(off, true);
    const h = f(off + 4);
    const dims: [number, number, number] = [
      dv.getUint32(off + 8, true), dv.getUint32(off + 12, true), dv.getUint32(off + 16, true)];
    const cells = dv.getUint32(off + 20, true);
    const bits = dv.getUint32(off + 24, true);
    const nbytes = dv.getUint32(off + 28, true);
    off += 32;
    const packed = new Uint8Array(buffer, off, nbytes);
    off += (nbytes + 3) & ~3;
    volumes.push({kind, h, dims, cells, data: unpack(packed, bits, dims[0] * dims[1] * dims[2])});
  }
  return {origin, size, volumes};
}

// "FXE1": n_segments, float32 xyz of both ends of every segment (mm, absolute).
function parseEdges(buffer: ArrayBuffer): Float32Array {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== 'FXE1') throw new Error('ge_bracket_edges.fxe: bad magic');
  const n = new DataView(buffer).getUint32(4, true);
  return new Float32Array(buffer.slice(8, 8 + n * 24));
}

// "FXS1": n_verts, n_tris, bbox; uint16 positions over the bbox; uint32 triangles.
function parseSurface(buffer: ArrayBuffer): {position: Float32Array; index: Uint32Array} {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== 'FXS1') throw new Error('ge_bracket_final.fxs: bad magic');
  const dv = new DataView(buffer);
  const nv = dv.getUint32(4, true), nt = dv.getUint32(8, true);
  const bmin = [dv.getFloat32(12, true), dv.getFloat32(16, true), dv.getFloat32(20, true)];
  const bmax = [dv.getFloat32(24, true), dv.getFloat32(28, true), dv.getFloat32(32, true)];
  let off = 36;
  const q = new Uint16Array(buffer, off, nv * 3); off += (nv * 6 + 3) & ~3;
  const index = new Uint32Array(buffer.slice(off, off + nt * 12));
  const position = new Float32Array(nv * 3);
  for (let k = 0; k < 3; k++) {
    const scale = (bmax[k] - bmin[k]) / 65535;
    for (let i = 0; i < nv; i++) position[3 * i + k] = bmin[k] + q[3 * i + k] * scale;
  }
  return {position, index};
}

// Our shaders write straight to the canvas with no color-space conversion, so
// colors are passed as the sRGB values they are meant to show as.
const raw = (hex: number) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);
const INK = raw(0xd95f0e);         // the X-ray where the material is thick
const WARM = raw(0xffb07a);        // where it is thin
const KAPPA = 0.11;                // absorption of solid material, per mm

function texture3d(v: Volume): THREE.Data3DTexture {
  const tex = new THREE.Data3DTexture(v.data, v.dims[0], v.dims[1], v.dims[2]);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

const VERT = /* glsl */ `
  out vec3 vLocal;
  void main() {
    vLocal = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// X-ray through the density: optical depth accumulates along the ray through
// the grid's box, in the box's own (mm) frame. Empty space is skipped with a
// coarse occupancy mask. Output is premultiplied so it composites on the page.
const FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler3D;
  uniform sampler3D uVolA;
  uniform sampler3D uVolB;
  uniform sampler3D uOcc;
  uniform sampler3D uDom;
  uniform float uMix;        // 0: level A, 1: level B
  uniform float uKappa;      // absorption of solid material, per mm
  uniform float uKappaDom;   // absorption of the design domain, per mm
  uniform float uStep;       // march step, mm
  uniform float uOccStep;    // step through empty occupancy cells, mm
  uniform float uFade;       // 0..1, whole picture
  uniform vec3 uCam;         // camera in the box frame
  uniform vec3 uHalf;        // box half size
  uniform vec3 uInk;
  uniform vec3 uWarm;        // the ink where the material is thin
  uniform vec3 uHaze;        // the design domain's color
  in vec3 vLocal;
  out vec4 outColor;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
  void main() {
    vec3 ro = uCam;
    vec3 rd = normalize(vLocal - ro);
    vec3 inv = 1.0 / rd;
    vec3 t0 = (-uHalf - ro) * inv, t1 = (uHalf - ro) * inv;
    vec3 tmin = min(t0, t1), tmax = max(t0, t1);
    float tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    float tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tf <= tn) discard;
    float t = tn + uStep * hash(gl_FragCoord.xy);
    float tau = 0.0, tauDom = 0.0;
    for (int i = 0; i < 600; i++) {
      if (t >= tf) break;
      vec3 tc = (ro + rd * t + uHalf) / (2.0 * uHalf);
      if (texture(uOcc, tc).r < 0.5) { t += uOccStep; continue; }
      tau += mix(texture(uVolA, tc).r, texture(uVolB, tc).r, uMix) * uStep;
      tauDom += texture(uDom, tc).r * uStep;
      t += uStep;
    }
    tau *= uKappa * uFade;
    tauDom *= uKappaDom * uFade;
    float total = tau + tauDom;
    float a = 1.0 - exp(-total);
    vec3 ink = mix(uWarm, uInk, smoothstep(0.0, 1.2, tau));
    vec3 c = (ink * tau + uHaze * tauDom) / max(total, 1e-4);
    outColor = vec4(c * a, a);
  }
`;

// The finished part as a line drawing. Its surface is rendered on its own to
// an offscreen target (view-space normals, plus depth), and a full-screen pass
// draws a one-pixel line wherever depth or normal jumps between neighboring
// pixels: silhouettes, holes and creases, in the same hand as the CAD edges.
const OUTLINE_VERT = /* glsl */ `
  out vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;
const OUTLINE_FRAG = /* glsl */ `
  precision highp float;
  uniform sampler2D tNormal;
  uniform sampler2D tDepth;
  uniform vec2 uTexel;       // one pixel, in uv
  uniform float uNear;
  uniform float uFar;
  uniform float uAlpha;
  uniform vec3 uInk;
  in vec2 vUv;
  out vec4 outColor;
  float viewZ(vec2 uv) {
    float d = texture(tDepth, uv).r;
    if (d >= 1.0) return -1e9;
    return (uNear * uFar) / ((uFar - uNear) * d - uFar);
  }
  void main() {
    vec2 o[4] = vec2[4](vec2(uTexel.x, 0.0), vec2(-uTexel.x, 0.0), vec2(0.0, uTexel.y), vec2(0.0, -uTexel.y));
    float z0 = viewZ(vUv);
    vec3 n0 = normalize(texture(tNormal, vUv).xyz * 2.0 - 1.0);
    float edge = 0.0;
    for (int i = 0; i < 4; i++) {
      float zi = viewZ(vUv + o[i]);
      bool bg0 = z0 < -1e8, bgi = zi < -1e8;
      if (bg0 && bgi) continue;
      if (bg0 != bgi) { edge = 1.0; break; }           // silhouette against the background
      edge = max(edge, smoothstep(1.5, 4.0, abs(z0 - zi)));   // a step in depth, mm
      vec3 ni = normalize(texture(tNormal, vUv + o[i]).xyz * 2.0 - 1.0);
      edge = max(edge, smoothstep(0.35, 0.7, 1.0 - dot(n0, ni)));   // a crease
    }
    float alpha = uAlpha * 0.85 * edge;
    outColor = vec4(uInk * alpha, alpha);
  }
`;

// Choreography, seconds after the first data arrives. A level cannot start
// before its own file is in; the schedule then waits for it.
const T_START = 0.2;     // the coarsest level fades in
const T_STAGE = 0.95;    // one level per this many seconds
const T_FADE = 0.9;      // a level dissolves into the next over this time
const T_SOLID = 0.0;     // pause after the finest level before the surface comes in
const T_SOLID_FADE = 1.6; // the X-ray gives way to the surface over this time

export default function HeroCanvas({className, onStage}: {className?: string; onStage?: (s: Stage | null) => void}) {
  const [noGL, setNoGL] = useState(false);
  const mount = useRef<HTMLDivElement>(null);
  const baseUrl = useBaseUrl('/data/');
  const stageCb = useRef(onStage);
  stageCb.current = onStage;

  useEffect(() => {
    const el = mount.current;
    if (!el) return;
    let disposed = false;
    let raf = 0;
    let visible = true;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // The finest level is a 63 MB texture; small screens stop one level earlier.
    const finest = window.innerWidth >= 900 ? 0 : 1;

    const renderer = createRenderer({antialias: false, alpha: true, powerPreference: 'high-performance'});
    if (!renderer) { setNoGL(true); return; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    renderer.setClearColor(0x000000, 0);
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 1, 3000);
    const pointer = {x: 0, y: 0};
    const target = {x: 0, y: 0};
    const group = new THREE.Group();
    // The grid has z up; three.js has y up.
    group.rotation.x = -Math.PI / 2;
    scene.add(group);

    type Level = {h: number; cells: number; dims: [number, number, number]; tex: THREE.Data3DTexture};
    const levels: Level[] = [];
    const textures: THREE.Texture[] = [];
    let material: THREE.ShaderMaterial | null = null;
    let box: THREE.Mesh | null = null;
    let edges: THREE.LineSegments | null = null;
    let solid: THREE.Mesh | null = null;
    let solidAt = -1;        // when the line drawing began to come in, seconds
    let lineAlpha = 0;
    const lineScene = new THREE.Scene();
    const lineGroup = new THREE.Group();
    lineGroup.rotation.x = -Math.PI / 2;
    lineScene.add(lineGroup);
    const lineRT = new THREE.WebGLRenderTarget(1, 1, {depthTexture: new THREE.DepthTexture(1, 1)});
    const outlineMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        tNormal: {value: lineRT.texture}, tDepth: {value: lineRT.depthTexture},
        uTexel: {value: new THREE.Vector2(1, 1)}, uNear: {value: 1}, uFar: {value: 3000},
        uAlpha: {value: 0}, uInk: {value: raw(0xff7a18)},
      },
      vertexShader: OUTLINE_VERT, fragmentShader: OUTLINE_FRAG,
      transparent: true, premultipliedAlpha: true, depthTest: false, depthWrite: false,
    });
    const outlineScene = new THREE.Scene();
    outlineScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), outlineMat));
    const outlineCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    let t0 = 0;
    let stage = -1;          // level now showing (or arriving)
    let stageAt = 0;         // when it began to arrive, seconds
    let lastKey = -2;
    let planned = 0;         // how many levels this page will show

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      const size = renderer.getDrawingBufferSize(new THREE.Vector2());
      lineRT.setSize(Math.max(size.x, 1), Math.max(size.y, 1));
      outlineMat.uniforms.uTexel.value.set(1 / Math.max(size.x, 1), 1 / Math.max(size.y, 1));
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    const onMove = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      target.x = ((e.clientX - r.left) / r.width - 0.5) * 2;
      target.y = ((e.clientY - r.top) / r.height - 0.5) * 2;
    };
    window.addEventListener('pointermove', onMove, {passive: true});

    // Replay the sequence when the hero comes back into view.
    const io = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting && !visible && material) { t0 = performance.now(); stage = -1; solidAt = -1; }
      visible = entry.isIntersecting;
    });
    io.observe(el);
    const onVis = () => { visible = !document.hidden; };
    document.addEventListener('visibilitychange', onVis);

    const addLevel = (v: Volume) => {
      const tex = texture3d(v);
      textures.push(tex);
      levels.push({h: v.h, cells: v.cells, dims: v.dims, tex});
    };

    const load = async () => {
      const base = parse(await fetchBuffer(baseUrl + 'ge_bracket_base.fxv'));
      if (disposed) return;
      const occ = base.volumes.find(v => v.kind === 0)!;
      const dom = base.volumes.find(v => v.kind === 1)!;
      const coarsest = base.volumes.find(v => v.kind === 2)!;
      const occTex = texture3d(occ), domTex = texture3d(dom);
      textures.push(occTex, domTex);
      addLevel(coarsest);
      const size = new THREE.Vector3().fromArray(base.size);
      material = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: {
          uVolA: {value: levels[0].tex}, uVolB: {value: levels[0].tex},
          uOcc: {value: occTex}, uDom: {value: domTex},
          uMix: {value: 0}, uKappa: {value: KAPPA}, uKappaDom: {value: 0},
          uStep: {value: levels[0].h}, uOccStep: {value: occ.h * 0.95}, uFade: {value: 0},
          uCam: {value: new THREE.Vector3()}, uHalf: {value: size.clone().multiplyScalar(0.5)},
          uInk: {value: INK}, uWarm: {value: WARM},
          uHaze: {value: raw(0x6f6c67)},
        },
        vertexShader: VERT, fragmentShader: FRAG,
        side: THREE.BackSide, transparent: true, depthWrite: false, premultipliedAlpha: true,
      });
      box = new THREE.Mesh(new THREE.BoxGeometry(size.x, size.y, size.z), material);
      box.frustumCulled = false;
      box.renderOrder = 1;
      group.add(box);
      t0 = performance.now();
      // The CAD edges, in the box frame (the box is centered on the group's origin).
      const pts = parseEdges(await fetchBuffer(baseUrl + 'ge_bracket_edges.fxe'));
      if (disposed) return;
      for (let i = 0; i < pts.length; i += 3) {
        pts[i] -= base.origin[0] + size.x / 2;
        pts[i + 1] -= base.origin[1] + size.y / 2;
        pts[i + 2] -= base.origin[2] + size.z / 2;
      }
      const eg = new THREE.BufferGeometry();
      eg.setAttribute('position', new THREE.BufferAttribute(pts, 3));
      edges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({
        color: '#2b2c30', transparent: true, opacity: 0, depthTest: false,
      }));
      edges.frustumCulled = false;
      group.add(edges);
      // The finer levels, coarse to fine; the schedule picks each up as it lands.
      const finer = [2, 1, 0].filter(k => k >= finest);
      planned = 1 + finer.length;
      for (const k of finer) {
        const c = parse(await fetchBuffer(baseUrl + `ge_bracket_L${k}.fxv`));
        if (disposed) return;
        addLevel(c.volumes[0]);
      }
      // The finished surface, in the box frame like the edges.
      const surf = parseSurface(await fetchBuffer(baseUrl + 'ge_bracket_final.fxs'));
      if (disposed) return;
      for (let i = 0; i < surf.position.length; i += 3) {
        surf.position[i] -= base.origin[0] + size.x / 2;
        surf.position[i + 1] -= base.origin[1] + size.y / 2;
        surf.position[i + 2] -= base.origin[2] + size.z / 2;
      }
      const sg = new THREE.BufferGeometry();
      sg.setAttribute('position', new THREE.BufferAttribute(surf.position, 3));
      sg.setIndex(new THREE.BufferAttribute(surf.index, 1));
      sg.computeVertexNormals();
      solid = new THREE.Mesh(sg, new THREE.MeshNormalMaterial());
      solid.frustumCulled = false;
      lineGroup.add(solid);
    };
    load().catch(err => console.error(err));

    const report = (s: number, isSolid: boolean, settled: boolean) => {
      if (!stageCb.current) return;
      if (s < 0) { stageCb.current(null); return; }
      const m = levels[s];
      stageCb.current({level: s, h: m.h, cells: m.cells, dims: m.dims, solid: isSolid, settled});
    };

    const frame = () => {
      raf = requestAnimationFrame(frame);
      if (!visible) return;
      const now = performance.now();
      const t = material ? (now - t0) / 1000 : 0;
      pointer.x += (target.x - pointer.x) * 0.04;
      pointer.y += (target.y - pointer.y) * 0.04;

      if (material && box) {
        // Advance to the next level when its time has come and its data is in.
        const next = stage + 1;
        if (next < levels.length && (reduced || t >= T_START + next * T_STAGE)) { stage = next; stageAt = t; }
        const u = reduced ? 1 : Math.min(Math.max((t - stageAt) / T_FADE, 0), 1);
        const mix = u * u * (3 - 2 * u);
        const un = material.uniforms;
        if (stage >= 0) {
          const cur = levels[stage], prev = levels[Math.max(stage - 1, 0)];
          un.uVolA.value = prev.tex;
          un.uVolB.value = cur.tex;
          un.uMix.value = stage === 0 ? 1 : mix;
          un.uFade.value = stage === 0 ? mix : 1;
          un.uStep.value = Math.max(cur.h, 0.6);
        }
        if (edges) (edges.material as THREE.LineBasicMaterial).opacity = 0.5 * Math.min(Math.max(t / 1.2, 0), 1);
        // Once the finest level has landed and the surface is in, the X-ray
        // gives way to the finished part.
        const landed = stage === planned - 1 && u >= 1;
        if (landed && solid && solidAt < 0 && (reduced || t >= stageAt + T_FADE + T_SOLID)) solidAt = t;
        let w = 0;
        if (solidAt >= 0 && solid) {
          const v = reduced ? 1 : Math.min(Math.max((t - solidAt) / T_SOLID_FADE, 0), 1);
          w = v * v * (3 - 2 * v);
          // A plain crossfade: both pictures are see-through, so the X-ray
          // simply thins out as the contours come up.
          un.uFade.value = 1 - w;
          box.visible = w < 0.999;
        } else {
          box.visible = true;
        }
        lineAlpha = w;
        const settled = w >= 1;
        const key = stage < 0 ? -1 : stage * 4 + (solidAt >= 0 ? 2 : 0) + (settled ? 1 : 0);
        if (key !== lastKey) { lastKey = key; report(stage, solidAt >= 0, settled); }
      }

      // Slow orbit around the part, nudged by the pointer; the part is long along
      // x, so it is viewed from a low angle off one corner.
      const orbit = reduced ? 0 : 0.07 * t;
      const az = -0.85 + 0.35 * Math.sin(orbit) + 0.14 * pointer.x;
      const elv = 0.5 + 0.08 * Math.cos(orbit * 0.6) - 0.1 * pointer.y;
      const r = 340 * Math.max(1, Math.min(1.8 / camera.aspect, 2.4));
      const look = new THREE.Vector3(0, -30, 0);
      camera.position.set(
        look.x + r * Math.cos(elv) * Math.sin(az),
        look.y + r * Math.sin(elv),
        look.z + r * Math.cos(elv) * Math.cos(az));
      camera.lookAt(look);
      if (camera.aspect > 1.2) {
        // On wide screens the part sits a little right of center.
        camera.updateMatrixWorld();
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
        const widthAtPart = 2 * r * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
        camera.position.addScaledVector(right, -0.09 * widthAtPart);
      }
      camera.updateMatrixWorld();
      if (box && material) {
        box.updateMatrixWorld();
        material.uniforms.uCam.value.copy(box.worldToLocal(camera.position.clone()));
      }
      renderer.render(scene, camera);
      if (lineAlpha > 0.001 && solid) {
        renderer.setRenderTarget(lineRT);
        renderer.clear();
        renderer.render(lineScene, camera);
        renderer.setRenderTarget(null);
        outlineMat.uniforms.uAlpha.value = lineAlpha;
        outlineMat.uniforms.uNear.value = camera.near;
        outlineMat.uniforms.uFar.value = camera.far;
        renderer.autoClear = false;
        renderer.render(outlineScene, outlineCam);
        renderer.autoClear = true;
      }
      if (reduced && material && solidAt >= 0) cancelAnimationFrame(raf);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect(); io.disconnect();
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('visibilitychange', onVis);
      box?.geometry.dispose();
      solid?.geometry.dispose();
      (solid?.material as THREE.Material | undefined)?.dispose();
      lineRT.dispose();
      outlineMat.dispose();
      edges?.geometry.dispose();
      (edges?.material as THREE.Material | undefined)?.dispose();
      material?.dispose();
      textures.forEach(t => t.dispose());
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [baseUrl]);

  if (noGL) throw new NoWebGL();
  return <div ref={mount} className={className} aria-hidden="true" />;
}
