window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.createEffects = function (scene, payload) {
    const N = payload.instance.grid_size;
    const search = payload.search;
    const sim = payload.simulation;
    const twists = payload.twists;

    // 1. Optional transient Search Frontier Pulse (single moving beacon, no per-cell borders)
    let wavePulse = null;
    const expanded = search.expanded_order || [];
    if (search.show_wave && expanded.length) {
      const geo = new THREE.RingGeometry(0.18, 0.28, 20);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x0284c7,
        transparent: true,
        opacity: 0.78,
        side: THREE.DoubleSide,
      });
      wavePulse = new THREE.Mesh(geo, mat);
      wavePulse.rotation.x = -Math.PI * 0.5;
      scene.add(wavePulse);
    }

    // 2. Planned Route 3D Ribbon (multi-vehicle in Control Tower Mode, or single-vehicle coral tube in OEL Mode)
    const vehicleRoutes =
      payload.project_mode &&
      payload.project_mode.enabled &&
      Array.isArray(payload.project_mode.vehicle_routes)
        ? payload.project_mode.vehicle_routes
        : [];
    let routeTube = null;
    if (vehicleRoutes.length > 0) {
      vehicleRoutes.forEach((vr) => {
        const vPath = vr.path || [];
        if (vPath.length < 2) return;
        const yOff = 0.27 + (Number(vr.vehicle_id) || 0) * 0.06;
        const points = vPath.map(([r, c]) => ns.gridToWorld(r, c, N, yOff));
        const curve = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.18);
        const tubeGeo = new THREE.TubeGeometry(curve, Math.min(vPath.length * 4, 480), 0.10, 8, false);
        const col = new THREE.Color(vr.color || "#f97316");
        const tubeMat = new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: 0.42,
          roughness: 0.32,
        });
        const mesh = new THREE.Mesh(tubeGeo, tubeMat);
        mesh.castShadow = true;
        scene.add(mesh);
        if (!routeTube) routeTube = mesh;
      });
    } else {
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
    }

    // 2.5. Project Mode Risk Heatmap Tiles & Baseline vs Risk-Aware Detour Comparison
    const riskOverlay =
      payload.project_mode && payload.project_mode.enabled && payload.project_mode.risk_overlay
        ? payload.project_mode.risk_overlay
        : null;
    if (riskOverlay) {
      const heatCells = Array.isArray(riskOverlay.heatmap_cells) ? riskOverlay.heatmap_cells : [];
      if (heatCells.length > 0) {
        const tileGeo = new THREE.PlaneGeometry(0.88, 0.88);
        const tileMat = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          transparent: true,
          opacity: 0.44,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const heatMesh = new THREE.InstancedMesh(tileGeo, tileMat, heatCells.length);
        const hDummy = new THREE.Object3D();
        const hColor = new THREE.Color();
        heatCells.forEach((cell, idx) => {
          const pos = ns.gridToWorld(cell.row, cell.col, N, 0.09);
          hDummy.position.set(pos.x, 0.09, pos.z);
          hDummy.rotation.set(-Math.PI * 0.5, 0, 0);
          hDummy.updateMatrix();
          heatMesh.setMatrixAt(idx, hDummy.matrix);
          const p = Math.max(0, Math.min(1, Number(cell.p_delay) || 0));
          // Interpolate amber (#f59e0b) -> crimson red (#ef4444)
          hColor.setRGB(0.96, Math.max(0.22, 0.68 - 0.46 * p), Math.max(0.08, 0.24 - 0.16 * p));
          heatMesh.setColorAt(idx, hColor);
        });
        heatMesh.instanceMatrix.needsUpdate = true;
        if (heatMesh.instanceColor) heatMesh.instanceColor.needsUpdate = true;
        scene.add(heatMesh);
      }

      const basePath = Array.isArray(riskOverlay.baseline_path) ? riskOverlay.baseline_path : [];
      if (basePath.length >= 2) {
        const bPts = basePath.map(([r, c]) => ns.gridToWorld(r, c, N, 0.24));
        const bGeo = new THREE.BufferGeometry().setFromPoints(bPts);
        const bMat = new THREE.LineDashedMaterial({
          color: 0x334155,
          dashSize: 0.35,
          gapSize: 0.2,
        });
        const bLine = new THREE.Line(bGeo, bMat);
        bLine.computeLineDistances();
        scene.add(bLine);
      }

      const riskPath = Array.isArray(riskOverlay.risk_aware_path) ? riskOverlay.risk_aware_path : [];
      if (riskPath.length >= 2) {
        const rPts = riskPath.map(([r, c]) => ns.gridToWorld(r, c, N, 0.34));
        const rCurve = new THREE.CatmullRomCurve3(rPts, false, "catmullrom", 0.18);
        const rGeo = new THREE.TubeGeometry(rCurve, Math.min(riskPath.length * 4, 480), 0.12, 10, false);
        const rMat = new THREE.MeshStandardMaterial({
          color: 0x06b6d4,
          emissive: 0x0891b2,
          emissiveIntensity: 0.55,
          roughness: 0.28,
        });
        const rMesh = new THREE.Mesh(rGeo, rMat);
        rMesh.castShadow = true;
        scene.add(rMesh);
      }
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

    // 5. Signal Jammer Zones (3rd custom twist: pulsing violet tower domes + rival aura)
    const jammerZones = [];
    let rivalJammer = null;
    const overlays = twists.custom_overlays || [];
    if (twists.third_twist_enabled && overlays.length) {
      const spireGeo = new THREE.CylinderGeometry(0.08, 0.14, 0.85, 14);
      const spireMat = new THREE.MeshStandardMaterial({
        color: 0x4c1d95,
        roughness: 0.45,
        metalness: 0.15,
      });
      const orbGeo = new THREE.SphereGeometry(0.16, 16, 12);
      const orbMat = new THREE.MeshStandardMaterial({
        color: 0xa78bfa,
        emissive: 0x7c3aed,
        emissiveIntensity: 0.75,
        roughness: 0.25,
      });

      const buildPulseDome = (radius, colorHex, baseOpacity) => {
        const group = new THREE.Group();
        const domeGeo = new THREE.SphereGeometry(
          radius + 0.35,
          28,
          16,
          0,
          Math.PI * 2,
          0,
          Math.PI * 0.5
        );
        const domeMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: baseOpacity,
          depthWrite: false,
          side: THREE.DoubleSide,
        });
        const dome = new THREE.Mesh(domeGeo, domeMat);
        dome.position.y = 0.08;
        group.add(dome);

        const ringGeo = new THREE.RingGeometry(radius + 0.16, radius + 0.34, 42);
        const ringMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: baseOpacity * 3.1,
          side: THREE.DoubleSide,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = -Math.PI * 0.5;
        ring.position.y = 0.14;
        group.add(ring);

        return { group, domeMat, ringMat, ring, baseOpacity };
      };

      overlays.forEach((ov, idx) => {
        if (ov.type === "jammer_tower") {
          const z = buildPulseDome(ov.radius || 2, 0x8b5cf6, 0.14);
          z.group.position.copy(ns.gridToWorld(ov.row, ov.col, N, 0.1));

          const spire = new THREE.Mesh(spireGeo, spireMat);
          spire.position.y = 0.44;
          spire.castShadow = true;
          z.group.add(spire);

          const orb = new THREE.Mesh(orbGeo, orbMat);
          orb.position.y = 0.94;
          z.group.add(orb);

          scene.add(z.group);
          jammerZones.push({ ...z, phase: idx * 0.8 });
        } else if (ov.type === "rival_jammer") {
          const rz = buildPulseDome(ov.radius || 3, 0xa855f7, 0.11);
          const frames = sim.timeline || [];
          if (frames.length && frames[0].rival) {
            rz.group.position.copy(
              ns.gridToWorld(frames[0].rival[0], frames[0].rival[1], N, 0.08)
            );
          }
          scene.add(rz.group);
          rivalJammer = rz;
        }
      });
    }

    const dummy = new THREE.Object3D();
    let waveElapsed = 0;

    // 6. Transient Replan Beacon Ring around Dakiya when dynamic replanning fires
    const replanGeo = new THREE.RingGeometry(0.45, 0.72, 28);
    const replanMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
    });
    const replanRing = new THREE.Mesh(replanGeo, replanMat);
    replanRing.rotation.x = -Math.PI * 0.5;
    replanRing.visible = false;
    scene.add(replanRing);

    return {
      update: function (dt, time, entities) {
        const frame = entities ? entities.currentFrame : null;
        if (frame && frame.replanned && entities.courier) {
          replanRing.visible = true;
          replanRing.position.set(entities.courier.position.x, 0.26, entities.courier.position.z);
          const pulse = 1 + 0.28 * Math.sin(time * 16);
          replanRing.scale.set(pulse, pulse, 1);
        } else {
          replanRing.visible = false;
        }
        if (wavePulse) {
          waveElapsed += dt;
          const idx = Math.floor(waveElapsed * 180);
          if (idx < expanded.length) {
            const [r, c] = expanded[idx];
            wavePulse.visible = true;
            wavePulse.position.copy(ns.gridToWorld(r, c, N, 0.24));
          } else {
            wavePulse.visible = false;
          }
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
        jammerZones.forEach((z) => {
          const pulse = 0.5 + 0.5 * Math.sin(time * 2.6 + z.phase);
          z.domeMat.opacity = z.baseOpacity * (0.72 + 0.55 * pulse);
          z.ringMat.opacity = z.baseOpacity * (2.4 + 1.4 * pulse);
          const s = 0.97 + 0.05 * pulse;
          z.ring.scale.set(s, s, 1);
        });
        if (rivalJammer) {
          if (entities && entities.rival) {
            rivalJammer.group.position.copy(entities.rival.position);
          }
          const pulse = 0.5 + 0.5 * Math.sin(time * 3.4);
          rivalJammer.domeMat.opacity = rivalJammer.baseOpacity * (0.75 + 0.55 * pulse);
          rivalJammer.ringMat.opacity = rivalJammer.baseOpacity * (2.5 + 1.5 * pulse);
          const s = 0.96 + 0.06 * pulse;
          rivalJammer.ring.scale.set(s, s, 1);
        }
      },
    };
  };
})(window.Dakiya3D);
