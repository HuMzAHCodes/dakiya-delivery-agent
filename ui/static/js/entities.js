window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.createEntities = function (scene, payload) {
    const N = payload.instance.grid_size;
    const totalStops = payload.instance.delivery_stops.length;

    // Dakiya Courier (sleek low-poly delivery vehicle + stacked parcel cubes)
    const courier = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(0.56, 0.28, 0.72),
      new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x0369a1,
        emissiveIntensity: 0.35,
        roughness: 0.25,
        metalness: 0.45,
      })
    );
    body.position.y = 0.28;
    body.castShadow = true;
    courier.add(body);

    const cab = new THREE.Mesh(
      new THREE.BoxGeometry(0.42, 0.22, 0.28),
      new THREE.MeshStandardMaterial({
        color: 0xe0f2fe,
        emissive: 0x38bdf8,
        emissiveIntensity: 0.25,
        roughness: 0.2,
      })
    );
    cab.position.set(0, 0.48, 0.16);
    cab.castShadow = true;
    courier.add(cab);

    const parcelStack = [];
    const stackMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      roughness: 0.4,
    });
    for (let i = 0; i < totalStops; i++) {
      const box = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.13, 0.24), stackMat);
      box.position.set(0, 0.48 + i * 0.14, -0.16);
      box.castShadow = true;
      courier.add(box);
      parcelStack.push(box);
    }

    const grid = payload.instance.grid;
    const sy0 = ns.getSurfaceY(grid, payload.instance.start[0], payload.instance.start[1]);
    const startPos = ns.gridToWorld(payload.instance.start[0], payload.instance.start[1], N, sy0);
    courier.position.copy(startPos);
    scene.add(courier);

    // Interceptor Rival (red hunter unit + pulsing threat ring)
    const rival = new THREE.Group();
    const rivalHull = new THREE.Mesh(
      new THREE.ConeGeometry(0.36, 0.62, 4),
      new THREE.MeshStandardMaterial({
        color: 0xef4444,
        emissive: 0x991b1b,
        emissiveIntensity: 0.45,
        roughness: 0.35,
        metalness: 0.4,
      })
    );
    rivalHull.rotation.y = Math.PI * 0.25;
    rivalHull.position.y = 0.42;
    rivalHull.castShadow = true;
    rival.add(rivalHull);

    const threatRing = new THREE.Mesh(
      new THREE.RingGeometry(0.42, 0.52, 24),
      new THREE.MeshBasicMaterial({
        color: 0xdc2626,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
      })
    );
    threatRing.rotation.x = -Math.PI * 0.5;
    threatRing.position.y = 0.08;
    rival.add(threatRing);

    const timeline = payload.simulation.timeline;
    const initRival = timeline.length ? timeline[0].rival : payload.instance.start;
    const rsy0 = ns.getSurfaceY(grid, initRival[0], initRival[1]);
    rival.position.copy(ns.gridToWorld(initRival[0], initRival[1], N, rsy0));
    scene.add(rival);

    return {
      courier,
      parcelStack,
      rival,
      threatRing,
      updateParcelCount: function (remaining) {
        parcelStack.forEach((box, idx) => {
          box.visible = idx < remaining;
        });
      },
    };
  };
})(window.Dakiya3D);
