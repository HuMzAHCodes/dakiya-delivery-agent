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
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1120);
  scene.fog = new THREE.FogExp2(0x0b1120, 0.011);

  const N = payload.instance.grid_size;
  const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 250);
  camera.position.set(N * 0.65, N * 0.72, N * 0.68);

  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 8;
  controls.maxDistance = N * 2.2;

  // Twilight diorama lighting
  const hemiLight = new THREE.HemisphereLight(0xbae6fd, 0x1e293b, 0.85);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xfffbeb, 1.15);
  dirLight.position.set(N * 0.6, N * 1.1, N * 0.45);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;
  const half = N * 0.75;
  dirLight.shadow.camera.left = -half;
  dirLight.shadow.camera.right = half;
  dirLight.shadow.camera.top = half;
  dirLight.shadow.camera.bottom = -half;
  scene.add(dirLight);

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
