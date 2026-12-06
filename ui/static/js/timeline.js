window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.createTimeline = function (payload, city, entities, camera, controls) {
    const N = payload.instance.grid_size;
    const grid = payload.instance.grid;
    const frames = payload.simulation.timeline || [];
    const maxStep = Math.max(0, frames.length - 1);

    const state = {
      playing: true,
      speed: 1.0,
      progress: 0,
      cameraMode: "iso",
      maxStep: maxStep,
    };

    const totalStops = payload.instance.delivery_stops.length;

    function applyCameraPreset(mode) {
      state.cameraMode = mode;
      if (mode === "iso") {
        controls.target.set(0, 0, 0);
        camera.position.set(N * 0.65, N * 0.72, N * 0.68);
      } else if (mode === "top") {
        controls.target.set(0, 0, 0);
        camera.position.set(0, N * 1.15, 0.01);
      }
      controls.update();
    }

    function updateFrame(dt, elapsed, onFrameChange) {
      if (state.playing && maxStep > 0) {
        state.progress += dt * 3.2 * state.speed;
        if (state.progress >= maxStep) {
          state.progress = maxStep;
          state.playing = false;
        }
      }

      if (!frames.length) return;

      const idx0 = Math.min(maxStep, Math.floor(state.progress));
      const idx1 = Math.min(maxStep, idx0 + 1);
      const alpha = state.progress - idx0;

      const f0 = frames[idx0];
      const f1 = frames[idx1];

      const ay0 = ns.getSurfaceY(grid, f0.agent[0], f0.agent[1]);
      const ay1 = ns.getSurfaceY(grid, f1.agent[0], f1.agent[1]);
      const a0 = ns.gridToWorld(f0.agent[0], f0.agent[1], N, ay0);
      const a1 = ns.gridToWorld(f1.agent[0], f1.agent[1], N, ay1);
      entities.courier.position.lerpVectors(a0, a1, alpha);

      const dx = a1.x - a0.x;
      const dz = a1.z - a0.z;
      if (dx * dx + dz * dz > 1e-4) {
        entities.courier.rotation.y = Math.atan2(dx, dz);
      }
      entities.courier.rotation.z = f0.slipped ? Math.sin(elapsed * 22) * 0.22 : 0;

      const ry0 = ns.getSurfaceY(grid, f0.rival[0], f0.rival[1]);
      const ry1 = ns.getSurfaceY(grid, f1.rival[0], f1.rival[1]);
      const r0 = ns.gridToWorld(f0.rival[0], f0.rival[1], N, ry0);
      const r1 = ns.gridToWorld(f1.rival[0], f1.rival[1], N, ry1);
      entities.rival.position.lerpVectors(r0, r1, alpha);
      entities.threatRing.scale.setScalar(1 + 0.14 * Math.sin(elapsed * 4));

      const deliveredKeys = new Set((f0.delivered || []).map((d) => `${d[0]},${d[1]}`));
      entities.updateParcelCount(Math.max(0, totalStops - deliveredKeys.size));

      city.stopMarkers.forEach((m) => {
        const isDone = deliveredKeys.has(`${m.row},${m.col}`);
        m.parcel.visible = !isDone;
        m.pillar.material.color.setHex(isDone ? 0x10b981 : 0xf59e0b);
        m.pillar.material.opacity = isDone ? 0.18 : 0.42;
        if (!isDone) {
          m.parcel.rotation.y = elapsed * 1.6;
          m.parcel.position.y = 1.45 + 0.12 * Math.sin(elapsed * 2.5 + m.index);
        }
      });

      if (state.cameraMode === "chase") {
        controls.target.lerp(entities.courier.position, 0.12);
        const desired = entities.courier.position.clone().add(new THREE.Vector3(6, 7.5, 6));
        camera.position.lerp(desired, 0.08);
      } else if (state.cameraMode === "rival") {
        controls.target.lerp(entities.rival.position, 0.12);
        const desired = entities.rival.position.clone().add(new THREE.Vector3(6, 7.5, 6));
        camera.position.lerp(desired, 0.08);
      }

      if (onFrameChange) onFrameChange(idx0, maxStep, f0);
    }

    return {
      state,
      applyCameraPreset,
      updateFrame,
      stepTo: function (idx) {
        state.playing = false;
        state.progress = Math.max(0, Math.min(maxStep, idx));
      },
    };
  };
})(window.Dakiya3D);
