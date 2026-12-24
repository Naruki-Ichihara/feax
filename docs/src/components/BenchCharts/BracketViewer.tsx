import {useEffect, useRef, useState} from 'react';
import * as THREE from 'three';
import {createRenderer, NoWebGL} from '../GLSafe';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {RoomEnvironment} from 'three/examples/jsm/environments/RoomEnvironment.js';

/**
 * The optimized GE bracket as a point cloud to turn with the pointer: one point per design
 * voxel of a topology run (docs/tools/topopt_points.py -> static/models/*.pts), its color and
 * size by the voxel's density, so the solid shows as bright metal and the grey zone as a faint
 * ember haze. A switch at the top left shows instead the 0.5 density surface as a metal mesh
 * (`meshSrc`, docs/tools/topopt_glb.py -> *.glb, fetched on first use). Drag turns it; it turns slowly by itself until touched. The points are fetched
 * only when the viewer comes near the viewport, and rendering stops while it is off screen.
 * Zoom and pan are off, so the page scrolls normally over it.
 */

const VERT = `
attribute float density;
uniform float uScale;
varying float vD;
void main() {
  vD = density;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = max(1.0, uScale * (0.2 + 0.35 * density) / -mv.z);
}`;

const FRAG = `
varying float vD;
void main() {
  vec2 c = gl_PointCoord - 0.5;
  float r = dot(c, c);
  if (r > 0.25) discard;
  float t = smoothstep(0.15, 1.0, vD);
  vec3 ember = vec3(0.85, 0.22, 0.02);
  vec3 hot = vec3(1.0, 0.55, 0.16);
  vec3 white = vec3(0.98, 0.95, 0.9);
  vec3 col = t < 0.6 ? mix(ember, hot, t / 0.6) : mix(hot, white, (t - 0.6) / 0.4);
  float a = (0.25 + 0.75 * t) * (1.0 - 2.0 * r);
  gl_FragColor = vec4(col, a);
}`;

async function loadPoints(src: string) {
  const buf = await (await fetch(src)).arrayBuffer();
  const v = new DataView(buf);
  const n = v.getUint32(0, true), h = v.getFloat32(4, true);
  const dims = [v.getUint16(8, true), v.getUint16(10, true), v.getUint16(12, true)];
  const ijk = new Uint16Array(buf, 16, n * 3);
  const den = new Uint8Array(buf, 16 + n * 6, n);
  const pos = new Float32Array(n * 3), d = new Float32Array(n);
  const s = 1 / Math.max(...dims);                                 // the longest side spans 1
  let seed = 12345;                                                // fixed jitter, inside each voxel,
  const jit = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.6;  // against moire
  for (let i = 0; i < n; i++) {
    // data is z-up; three is y-up: (x, y, z) -> (x, z, -y)
    pos[3 * i] = (ijk[3 * i] + jit() - dims[0] / 2) * s;
    pos[3 * i + 1] = (ijk[3 * i + 2] + jit() - dims[2] / 2) * s;
    pos[3 * i + 2] = -(ijk[3 * i + 1] + jit() - dims[1] / 2) * s;
    d[i] = den[i] / 255;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('density', new THREE.BufferAttribute(d, 1));
  g.computeBoundingSphere();
  return {geometry: g, voxel: s, h};
}

type View = 'points' | 'mesh';

export default function BracketViewer({src, meshSrc, className}: {src: string; meshSrc?: string; className?: string}) {
  const [noGL, setNoGL] = useState(false);
  const [view, setView] = useState<View>('points');
  const [meshState, setMeshState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const show = useRef<(v: View) => void>(() => {});
  const viewRef = useRef<View>('points');
  const box = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const zoom = useRef<(f: number) => void>(() => {});

  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    let disposed = false;
    let cleanup = () => {};

    const start = () => {
      setState('loading');
      const renderer = createRenderer({antialias: false, alpha: true});
      if (!renderer) { setNoGL(true); return; }
      renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      el.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
      const material = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {uScale: {value: 1}},
        transparent: true, depthWrite: true,
      });
      let voxel = 0.004;
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.enableZoom = true;
      controls.zoomToCursor = true;
      controls.enablePan = false;
      controls.autoRotate = true;
      controls.autoRotateSpeed = 0.8;
      controls.addEventListener('start', () => { controls.autoRotate = false; });
      // a plain wheel scrolls the page; Ctrl/Cmd + wheel (and a trackpad pinch, which the
      // browser sends as Ctrl + wheel) zooms. Stopping it here keeps it from OrbitControls.
      const wheel = (e: WheelEvent) => {
        if (!e.ctrlKey && !e.metaKey) e.stopImmediatePropagation();
        else controls.autoRotate = false;
      };
      renderer.domElement.addEventListener('wheel', wheel, {capture: true});
      zoom.current = (f: number) => {
        controls.autoRotate = false;
        const off = camera.position.clone().sub(controls.target);
        const d = THREE.MathUtils.clamp(off.length() * f, controls.minDistance, controls.maxDistance);
        camera.position.copy(controls.target).add(off.setLength(d));
      };

      const resize = () => {
        const w = el.clientWidth, h = el.clientHeight;
        renderer.setSize(w, h, false);
        renderer.domElement.style.width = '100%';
        renderer.domElement.style.height = '100%';
        camera.aspect = w / Math.max(1, h);
        camera.updateProjectionMatrix();
        // one voxel's width in device pixels at unit distance
        material.uniforms.uScale.value =
          voxel * h * renderer.getPixelRatio() / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
      };
      resize();
      const ro = new ResizeObserver(resize);
      ro.observe(el);

      let points: THREE.Points | null = null, mesh: THREE.Object3D | null = null, pmrem: THREE.PMREMGenerator | null = null;
      const fitMesh = (m: THREE.Object3D) => {
        // the surface onto the cloud: same orientation, its box centered and scaled onto the cloud's
        m.rotation.x = -Math.PI / 2;                                // the data is z-up, three is y-up
        m.updateMatrixWorld(true);
        const mb = new THREE.Box3().setFromObject(m), pb = points ? new THREE.Box3().setFromObject(points) : mb;
        const ms = mb.getSize(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
        const k = Math.max(ps.x, ps.y, ps.z) / Math.max(ms.x, ms.y, ms.z);
        m.scale.setScalar(k);
        m.updateMatrixWorld(true);
        const c = new THREE.Box3().setFromObject(m).getCenter(new THREE.Vector3());
        m.position.add(pb.getCenter(new THREE.Vector3()).sub(c));
      };
      show.current = (v: View) => {
        if (points) points.visible = v === 'points';
        if (mesh) { mesh.visible = v === 'mesh'; return; }
        if (v !== 'mesh' || !meshSrc) return;
        setMeshState('loading');
        pmrem = new THREE.PMREMGenerator(renderer);
        scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        const key = new THREE.DirectionalLight(0xfff1e6, 1.6);
        key.position.set(2, 3, 2);
        const rim = new THREE.DirectionalLight(0xff9a50, 1.1);      // a warm rim from behind
        rim.position.set(-3, 1, -2);
        scene.add(key, rim);
        new GLTFLoader().load(meshSrc, gltf => {
          if (disposed) return;
          mesh = gltf.scene;
          mesh.traverse(o => {
            const m = o as THREE.Mesh;
            if (m.isMesh) m.material = new THREE.MeshStandardMaterial({color: 0xd2d3d8, metalness: 0.6, roughness: 0.36});
          });
          fitMesh(mesh);
          scene.add(mesh);
          mesh.visible = viewRef.current === 'mesh';
          if (points) points.visible = viewRef.current === 'points';
          setMeshState('ready');
        }, undefined, () => !disposed && setMeshState('error'));
      };
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.05;

      loadPoints(src).then(({geometry, voxel: v}) => {
        if (disposed) { geometry.dispose(); return; }
        voxel = v;
        points = new THREE.Points(geometry, material);
        scene.add(points);
        const sphere = geometry.boundingSphere!;
        // fit the narrower of the two fields of view (a phone's stage is taller than wide)
        const vHalf = THREE.MathUtils.degToRad(camera.fov / 2);
        const half = Math.min(vHalf, Math.atan(Math.tan(vHalf) * camera.aspect));
        const dist = sphere.radius / Math.sin(half) * 0.82;
        controls.minDistance = dist * 0.2;
        controls.maxDistance = dist * 1.6;
        camera.position.set(dist * 0.55, dist * 0.42, dist * 0.72);
        camera.near = dist / 100;
        camera.far = dist * 10;
        controls.target.copy(sphere.center);
        controls.update();
        resize();
        setState('ready');
      }).catch(() => !disposed && setState('error'));

      let raf = 0, onScreen = true;
      const loop = () => {
        controls.update();
        renderer.render(scene, camera);
        raf = onScreen ? requestAnimationFrame(loop) : 0;
      };
      raf = requestAnimationFrame(loop);
      const vis = new IntersectionObserver(([e]) => {
        onScreen = e.isIntersecting;
        if (onScreen && !raf) raf = requestAnimationFrame(loop);
      });
      vis.observe(el);

      cleanup = () => {
        cancelAnimationFrame(raf);
        renderer.domElement.removeEventListener('wheel', wheel, {capture: true});
        zoom.current = () => {};
        vis.disconnect();
        ro.disconnect();
        controls.dispose();
        scene.traverse(o => { if ((o as THREE.Points).isPoints) (o as THREE.Points).geometry.dispose(); });
        material.dispose();
        pmrem?.dispose();
        mesh?.traverse(o => {
          const m = o as THREE.Mesh;
          if (m.isMesh) { m.geometry.dispose(); (m.material as THREE.Material).dispose(); }
        });
        renderer.dispose();
        renderer.domElement.remove();
      };
    };

    // fetch the model only when the viewer comes within a screen of the viewport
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
  }, [src, meshSrc]);

  if (noGL) throw new NoWebGL();
  return (
    <div ref={box} className={className} data-state={state}
         role="img" aria-label="The topology-optimized GE bracket, as a cloud of its design voxels or as its surface, which you can turn by dragging">
      {state === 'ready' && meshSrc && (
        <div className="bv-switch" role="group" aria-label="Show the result as">
          {(['points', 'mesh'] as View[]).map(v => (
            <button key={v} type="button" aria-pressed={view === v}
                    onClick={() => { viewRef.current = v; setView(v); show.current(v); }}>
              {v === 'points' ? 'Points' : 'Mesh'}
              {v === 'mesh' && meshState === 'loading' ? '…' : ''}
            </button>
          ))}
        </div>
      )}
      {state === 'ready' && (
        <div className="bv-zoom">
          <button type="button" aria-label="Zoom in" onClick={() => zoom.current(0.75)}>+</button>
          <button type="button" aria-label="Zoom out" onClick={() => zoom.current(1 / 0.75)}>&minus;</button>
        </div>
      )}
      {state !== 'ready' && <span>{state === 'error' ? 'The model could not be loaded.' : 'Loading the model…'}</span>}
    </div>
  );
}
