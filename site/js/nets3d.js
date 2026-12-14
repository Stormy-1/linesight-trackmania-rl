// Decorative 3D view of the network shown in the tabs below: one point per unit, layer by layer, lit by the same
// activations the 2D diagram draws (it listens for the "nets:step" event from nets.js). Same point look as the hero.
import * as THREE from "three";

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const GAP = 1.1, SIDE = 1.6;   // distance between layers, edge of a hidden-layer square (scene units)
const BASE_YAW = -0.75;        // three-quarter view, so the hidden-layer squares face the camera

function layerPositions(layers) {
  const pts = [], [n0, n1, n2, n3] = layers;
  const column = (n, x) => { for (let i = 0; i < n; i++) pts.push(x, SIDE * (0.5 - (i + 0.5) / n), 0); };
  const square = (n, x) => {
    const c = Math.ceil(Math.sqrt(n));
    for (let i = 0; i < n; i++) pts.push(x, SIDE * (0.5 - (Math.floor(i / c) + 0.5) / c), SIDE * ((i % c + 0.5) / c - 0.5));
  };
  column(n0, -1.5 * GAP); square(n1, -0.5 * GAP); square(n2, 0.5 * GAP); column(n3, 1.5 * GAP);
  return new Float32Array(pts);
}

export function mountNets3d(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
  camera.position.set(0.6, 1.2, 5.4); camera.lookAt(0, 0, 0);
  const group = new THREE.Group();
  scene.add(group);
  const state = { points: null, key: "", visible: false };

  function build(layers) {
    if (state.points) { group.remove(state.points); state.points.geometry.dispose(); state.points.material.dispose(); }
    const geo = new THREE.BufferGeometry();
    const pos = layerPositions(layers);
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(pos.length).fill(0.16), 3));
    state.points = new THREE.Points(geo, new THREE.PointsMaterial({ size: 3, sizeAttenuation: false, vertexColors: true,
      transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false }));
    group.add(state.points);
    group.rotation.y = BASE_YAW;
  }

  function light({ key, layers, x, h1, h2, y, scale }) {
    if (key !== state.key) { state.key = key; build(layers); }
    const col = state.points.geometry.attributes.color, put = (k, u, warm) => {
      const v = Math.min(Math.abs(u), 1);
      col.setXYZ(k, 0.16 + v * (warm ? 0.84 : 0.34), 0.16 + v * (warm ? 0.53 : 0.54), 0.16 + v * (warm ? -0.16 : 0.65));
    };
    let k = 0;
    for (const v of x) put(k++, v, v >= 0);
    for (const v of h1) put(k++, v / scale[0], true);
    for (const v of h2) put(k++, v / scale[1], true);
    for (const v of y) put(k++, v, true);
    col.needsUpdate = true;
    if (reduced) render();
  }

  function render() {
    const r = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(r.width * renderer.getPixelRatio())) {
      renderer.setSize(r.width, r.height, false);
      camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
    }
    renderer.render(scene, camera);
  }

  function tick(now) {
    if (state.visible && state.points) { group.rotation.y = BASE_YAW + Math.sin(now / 9000) * 0.25; render(); }
    if (!reduced) requestAnimationFrame(tick);
  }

  document.addEventListener("nets:step", (e) => light(e.detail));
  new IntersectionObserver(([e]) => { state.visible = e.isIntersecting; if (reduced && state.points) render(); }).observe(canvas);
  requestAnimationFrame(tick);
}
