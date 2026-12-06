window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.createEffects = function (scene, payload) {
    const N = payload.instance.grid_size;
    const search = payload.search;
    const sim = payload.simulation;
    const twists = payload.twists;

    // 1. Hollow Search Frontier Frame (keeps terrain tile colors 100% crisp underneath)
    let waveMesh = null;
    const expanded = search.expanded_order || [];
    if (search.show_wave && expanded.length) {
      const outer = new THREE.Shape();
      outer.moveTo(-0.44, -0.44);
      outer.lineTo(0.44, -0.44);
      outer.lineTo(0.44, 0.44);
      outer.lineTo(-0.44, 0.44);
      outer.closePath();

      const hole = new THREE.Path();
      hole.moveTo(-0.32, -0.32);
      hole.lineTo(-0.32, 0.32);
      hole.lineTo(0.32, 0.32);
      hole.lineTo(0.32, -0.32);
      hole.closePath();
      outer.holes.push(hole);

      const geo = new THREE.ShapeGeometry(outer);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x0ea5e9,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
      });
      waveMesh = new THREE.InstancedMesh(geo, mat, expanded.length);
      const dummy = new THREE.Object3D();
      expanded.forEach(([r, c], idx) => {
        const p = ns.gridToWorld(r, c, N, 0.215);
        dummy.position.copy(p);
        dummy.rotation.x = -Math.PI * 0.5;
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        waveMesh.setMatrixAt(idx, dummy.matrix);
      });
      waveMesh.instanceMatrix.needsUpdate = true;
      waveMesh.count = 0;
      scene.add(waveMesh);
    }

    // 2. Planned Route 3D Ribbon (high-contrast bright orange-coral tube with subtle glow)
    let routeTube = null;
    const path = search.planned_path || [];
    if (path.length >= 2) {
      const points = path.map(([r, c]) => ns.gridToWorld(r, c, N, 0.30));
      const curve = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.18);
      const tubeGeo = new THREE.TubeGeometry(curve, Math.min(path.length * 4, 480), 0.125, 10, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xea580c,
        emissiveIntensity: 0.45,
        roughness: 0.32,
      });
      routeTube = new THREE.Mesh(tubeGeo, tubeMat);
      routeTube.castShadow = true;
      scene.add(routeTube);
    }

    // 3. Rival Lookahead Ghost Path
    let lookaheadLine = null;
    if (sim.show_rival_lookahead && sim.rival_lookahead && sim.rival_lookahead.length >= 2) {
      const pts = sim.rival_lookahead.map(([r, c]) => ns.gridToWorld(r, c, N, 0.32));
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineDashedMaterial({
        color: 0xdc2626,
        dashSize: 0.35,
        gapSize: 0.2,
      });
      lookaheadLine = new THREE.Line(geo, mat);
      lookaheadLine.computeLineDistances();
      scene.add(lookaheadLine);
    }

    // 4. Wind Drift Particles
    let windParticles = null;
    let windOffsets = [];
    const windDir = twists.wind_direction || [0, 0];
    if (twists.wind_enabled && (windDir[0] !== 0 || windDir[1] !== 0)) {
      const count = 90;
      const geo = new THREE.BoxGeometry(0.45, 0.045, 0.045);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x0284c7,
        transparent: true,
        opacity: 0.42,
      });
      windParticles = new THREE.InstancedMesh(geo, mat, count);
      for (let i = 0; i < count; i++) {
        windOffsets.push({
          x: (Math.random() - 0.5) * N,
          y: 0.9 + Math.random() * 1.4,
          z: (Math.random() - 0.5) * N,
          speed: 2.8 + Math.random() * 2.2,
        });
      }
      scene.add(windParticles);
    }

    const dummy = new THREE.Object3D();
    let waveElapsed = 0;

    return {
      update: function (dt, time) {
        if (waveMesh) {
          waveElapsed += dt;
          const targetCount = Math.min(expanded.length, Math.floor(waveElapsed * 220));
          waveMesh.count = targetCount;
        }
        if (windParticles) {
          const half = N * 0.5;
          const vx = windDir[1];
          const vz = windDir[0];
          const angle = Math.atan2(vz, vx);
          windOffsets.forEach((p, idx) => {
            p.x += vx * p.speed * dt;
            p.z += vz * p.speed * dt;
            if (p.x > half) p.x = -half;
            if (p.x < -half) p.x = half;
            if (p.z > half) p.z = -half;
            if (p.z < -half) p.z = half;
            dummy.position.set(p.x, p.y, p.z);
            dummy.rotation.set(0, -angle, 0);
            dummy.updateMatrix();
            windParticles.setMatrixAt(idx, dummy.matrix);
          });
          windParticles.instanceMatrix.needsUpdate = true;
        }
        if (routeTube) {
          routeTube.material.emissiveIntensity = 0.55 + 0.25 * Math.sin(time * 2.5);
        }
      },
    };
  };
})(window.Dakiya3D);
