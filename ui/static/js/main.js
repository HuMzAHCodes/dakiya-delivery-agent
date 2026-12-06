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
  renderer.toneMappingExposure = 1.04;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf1f5f9);
  scene.fog = new THREE.FogExp2(0xf1f5f9, 0.0075);

  const N = payload.instance.grid_size;
  const camera = new THREE.PerspectiveCamera(44, 16 / 9, 0.1, 260);
  camera.position.set(N * 0.66, N * 0.74, N * 0.68);

  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 8;
  controls.maxDistance = N * 2.2;

  // Daylight architectural studio lighting
  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.05);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xfffcf2, 1.2);
  dirLight.position.set(N * 0.58, N * 1.15, N * 0.46);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;
  dirLight.shadow.bias = -0.0005;
  const half = N * 0.75;
  dirLight.shadow.camera.left = -half;
  dirLight.shadow.camera.right = half;
  dirLight.shadow.camera.top = half;
  dirLight.shadow.camera.bottom = -half;
  scene.add(dirLight);

  const fillLight = new THREE.DirectionalLight(0xe0f2fe, 0.42);
  fillLight.position.set(-N * 0.55, N * 0.65, -N * 0.45);
  scene.add(fillLight);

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
