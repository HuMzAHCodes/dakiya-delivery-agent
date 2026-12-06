(function () {
  "use strict";

  const payload = window.DAKIYA_PAYLOAD;
  const ns = window.Dakiya3D;
  const canvas = document.getElementById("dakiya-canvas");
  const root = document.getElementById("dakiya-root");

  const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf2f5fa);
  scene.fog = new THREE.FogExp2(0xf2f5fa, 0.0042);

  const N = payload.instance.grid_size;
  // Narrow 26-deg lens delivers soft architectural isometric framing while preserving smooth orbit/chase.
  const camera = new THREE.PerspectiveCamera(26, 16 / 9, 0.5, 400);
  camera.position.set(N * 1.15, N * 1.12, N * 1.15);

  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.46;
  controls.minDistance = 12;
  controls.maxDistance = N * 3.8;

  // Soft studio claymorphism lighting (sky dome + warm key sun + pastel sky bounce)
  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xdbe4f0, 1.15);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xfffaf0, 1.05);
  dirLight.position.set(N * 0.65, N * 1.25, N * 0.42);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;
  dirLight.shadow.bias = -0.0004;
  const half = N * 0.78;
  dirLight.shadow.camera.left = -half;
  dirLight.shadow.camera.right = half;
  dirLight.shadow.camera.top = half;
  dirLight.shadow.camera.bottom = -half;
  scene.add(dirLight);

  const fillLight = new THREE.DirectionalLight(0xe0f2fe, 0.48);
  fillLight.position.set(-N * 0.6, N * 0.7, -N * 0.5);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xffe4e6, 0.24);
  rimLight.position.set(N * 0.2, N * 0.45, -N * 0.85);
  scene.add(rimLight);

  const city = ns.buildCity(scene, payload);
  const entities = ns.createEntities(scene, payload);
  const effects = ns.createEffects(scene, payload);
  const timeline = ns.createTimeline(payload, city, entities, camera, controls);
  const hud = ns.initHUD(payload, timeline, city, camera, canvas);

  function handleResize() {
    const width = root.clientWidth || window.innerWidth;
    const height = root.clientHeight || window.innerHeight;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
  }
  handleResize();
  window.addEventListener("resize", handleResize);

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.1);
    const elapsed = clock.elapsedTime;

    effects.update(dt, elapsed);
    timeline.updateFrame(dt, elapsed, hud.update);
    controls.update();
    renderer.render(scene, camera);
  }

  animate();
})();
