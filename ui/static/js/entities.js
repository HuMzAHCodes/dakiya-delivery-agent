window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.createEntities = function (scene, payload) {
    const N = payload.instance.grid_size;
    const totalStops = payload.instance.delivery_stops.length;

    // Dakiya Courier (beveled clay courier pod + stacked clay parcel blocks)
    const courier = new THREE.Group();
    const hullGeo = ns.createClayBlockGeo
      ? ns.createClayBlockGeo(0.58, 0.28, 0.74, 0.14, 0.05)
      : new THREE.BoxGeometry(0.56, 0.28, 0.72);
    const body = new THREE.Mesh(
      hullGeo,
      new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        emissive: 0x0369a1,
        emissiveIntensity: 0.2,
        roughness: 0.45,
        metalness: 0.08,
      })
    );
    body.position.y = 0.28;
    body.castShadow = true;
    courier.add(body);

    const cabGeo = ns.createClayBlockGeo
      ? ns.createClayBlockGeo(0.42, 0.22, 0.30, 0.1, 0.04)
      : new THREE.BoxGeometry(0.42, 0.22, 0.28);
    const cab = new THREE.Mesh(
      cabGeo,
      new THREE.MeshStandardMaterial({
        color: 0xf8fafc,
        emissive: 0xbae6fd,
        emissiveIntensity: 0.18,
        roughness: 0.42,
      })
    );
    cab.position.set(0, 0.47, 0.16);
    cab.castShadow = true;
    courier.add(cab);

    const parcelStack = [];
    const stackGeo = ns.createClayBlockGeo
      ? ns.createClayBlockGeo(0.24, 0.13, 0.24, 0.05, 0.025)
      : new THREE.BoxGeometry(0.24, 0.13, 0.24);
    const stackMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      roughness: 0.5,
    });
    for (let i = 0; i < totalStops; i++) {
      const box = new THREE.Mesh(stackGeo, stackMat);
      box.position.set(0, 0.48 + i * 0.135, -0.16);
      box.castShadow = true;
      courier.add(box);
      parcelStack.push(box);
    }

    const startPos = ns.gridToWorld(payload.instance.start[0], payload.instance.start[1], N, 0.1);
    courier.position.copy(startPos);
    scene.add(courier);

    // Interceptor Rival (sculpted coral-crimson clay unit + soft threat ring)
    const rival = new THREE.Group();
    const rivalHull = new THREE.Mesh(
      new THREE.ConeGeometry(0.35, 0.62, 16),
      new THREE.MeshStandardMaterial({
        color: 0xef4444,
        emissive: 0xb91c1c,
        emissiveIntensity: 0.28,
        roughness: 0.48,
        metalness: 0.08,
      })
    );
    rivalHull.position.y = 0.43;
    rivalHull.castShadow = true;
    rival.add(rivalHull);

    const rivalCap = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 14, 10),
      new THREE.MeshStandardMaterial({
        color: 0xfecaca,
        roughness: 0.4,
      })
    );
    rivalCap.position.y = 0.66;
    rival.add(rivalCap);

    const threatRing = new THREE.Mesh(
      new THREE.RingGeometry(0.42, 0.54, 28),
      new THREE.MeshBasicMaterial({
        color: 0xef4444,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.55,
      })
    );
    threatRing.rotation.x = -Math.PI * 0.5;
    threatRing.position.y = 0.14;
    rival.add(threatRing);

    const timeline = payload.simulation.timeline;
    const initRival = timeline.length ? timeline[0].rival : payload.instance.start;
    rival.position.copy(ns.gridToWorld(initRival[0], initRival[1], N, 0.1));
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
