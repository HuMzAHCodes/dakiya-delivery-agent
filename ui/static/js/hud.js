window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.initHUD = function (payload, timeline, city, camera, domElement) {
    const algoLabel = document.getElementById("hud-algo-label");
    const previewBadge = document.getElementById("hud-preview-badge");
    const statsEl = document.getElementById("hud-stats");
    const stampEl = document.getElementById("hud-stamp");
    const scrubber = document.getElementById("timeline-scrubber");
    const playBtn = document.getElementById("btn-play-pause");
    const backBtn = document.getElementById("btn-step-back");
    const fwdBtn = document.getElementById("btn-step-fwd");
    const speedSelect = document.getElementById("speed-select");
    const inspector = document.getElementById("hud-inspector");
    const legendEl = document.getElementById("hud-legend");

    if (legendEl) {
      const tc = payload.instance.terrain_cost;
      const items = [
        { label: `Road (${tc.road})`, color: "#273244" },
        { label: `Grass (${tc.grass})`, color: "#2e8b57" },
        { label: `Mud · Slick (${tc.mud})`, color: "#7c2d12" },
        { label: `Ford · Wet (${tc.ford})`, color: "#0284c7" },
        { label: "Building", color: "#475569" },
      ];
      if (payload.twists.tolls_enabled && payload.twists.toll_gates && payload.twists.toll_gates.length) {
        items.push({ label: `Toll (Budget ${payload.twists.toll_budget})`, color: "#f59e0b" });
      }
      if (payload.twists.third_twist_enabled) {
        items.push({ label: "Jammer Zone", color: "#8b5cf6" });
      }
      legendEl.innerHTML = items
        .map(
          (item) =>
            `<span class="legend-item"><span class="legend-swatch" style="background:${item.color};"></span>${item.label}</span>`
        )
        .join("");
    }

    algoLabel.textContent = payload.search.algorithm;
    if (previewBadge) {
      if (payload.search.is_preview) {
        previewBadge.textContent = "PREVIEW";
        previewBadge.className = "badge-preview";
      } else {
        previewBadge.textContent = "LIVE";
        previewBadge.className = "badge-live";
      }
    }
    stampEl.textContent = payload.stamp;

    scrubber.max = String(timeline.state.maxStep);
    scrubber.value = "0";

    function syncPlayIcon() {
      playBtn.innerHTML = timeline.state.playing ? "&#10074;&#10074;" : "&#9654;";
    }

    playBtn.addEventListener("click", () => {
      if (!timeline.state.playing && timeline.state.progress >= timeline.state.maxStep) {
        timeline.state.progress = 0;
      }
      timeline.state.playing = !timeline.state.playing;
      syncPlayIcon();
    });

    backBtn.addEventListener("click", () => {
      timeline.stepTo(Math.floor(timeline.state.progress) - 1);
      syncPlayIcon();
    });

    fwdBtn.addEventListener("click", () => {
      timeline.stepTo(Math.floor(timeline.state.progress) + 1);
      syncPlayIcon();
    });

    scrubber.addEventListener("input", (e) => {
      timeline.stepTo(Number(e.target.value));
      syncPlayIcon();
    });

    speedSelect.addEventListener("change", (e) => {
      timeline.state.speed = Number(e.target.value);
    });

    document.querySelectorAll(".cam-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".cam-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        timeline.applyCameraPreset(btn.dataset.cam);
      });
    });

    const towerOverlays = (payload.twists.third_twist_enabled && payload.twists.custom_overlays)
      ? payload.twists.custom_overlays.filter((ov) => ov.type === "jammer_tower")
      : [];

    // Raycaster tile inspector
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    domElement.addEventListener("pointermove", (event) => {
      const rect = domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(city.pickables, false);
      if (hits.length && hits[0].instanceId !== undefined) {
        const hit = hits[0];
        const cell = hit.object.userData.cells[hit.instanceId];
        const meta = city.cellMeta.get(`${cell[0]},${cell[1]}`);
        if (meta) {
          const costText = meta.blocked ? "Blocked" : `Cost ${meta.cost}`;
          const tollText = meta.toll > 0 ? `<br/>Toll Fee: ${meta.toll}` : "";
          const inTowerZone = !meta.blocked && towerOverlays.some((ov) => {
            const dr = meta.row - ov.row;
            const dc = meta.col - ov.col;
            return dr * dr + dc * dc <= ov.radius * ov.radius;
          });
          const jammerCost = payload.twists.jammer_shield_cost || 2;
          const jammerText = inTowerZone
            ? `<br/><span class="meta-warn">Jammer Zone (+${jammerCost} cost, 2x slip)</span>`
            : "";
          const isSlick = meta.terrain === "mud" || meta.terrain === "ford";
          const riskLine = meta.blocked
            ? `<span class="meta-muted">Impassable Building</span>`
            : isSlick
              ? `<span class="meta-warn">High Resistance / Slick Surface (Slip ${payload.instance.slip_probability.toFixed(2)})</span>`
              : `<span class="meta-muted">Standard Traction (Slip ${payload.instance.slip_probability.toFixed(2)})</span>`;
          inspector.innerHTML =
            `<b>Cell (${meta.row}, ${meta.col})</b> &bull; ${meta.terrain.toUpperCase()} (${costText})<br/>` +
            `${riskLine}${tollText}${jammerText}`;
          inspector.style.left = `${event.clientX - rect.left}px`;
          inspector.style.top = `${event.clientY - rect.top}px`;
          inspector.classList.remove("hidden");
          return;
        }
      }
      inspector.classList.add("hidden");
    });

    domElement.addEventListener("pointerleave", () => {
      inspector.classList.add("hidden");
    });

    const totalStops = payload.instance.delivery_stops.length;
    const slip = payload.instance.slip_probability.toFixed(2);

    return {
      update: function (stepIdx, maxStep, frame) {
        scrubber.value = String(stepIdx);
        syncPlayIcon();
        const delivered = frame && frame.delivered ? frame.delivered.length : 0;
        const events = [];
        if (frame) {
          if (frame.slipped) events.push("SLIP");
          if (frame.wind_pushed) events.push("WIND");
          if (frame.replanned) events.push("REPLAN");
          if (frame.jammed) events.push("JAM");
          if (frame.toll_paid > 0) events.push(`TOLL ${frame.toll_paid}`);
        }
        const eventSuffix = events.length ? ` \u2022 [${events.join(", ")}]` : "";
        statsEl.textContent =
          `Step ${stepIdx} / ${maxStep} \u2022 Delivered ${delivered} / ${totalStops} \u2022 Slip ${slip}${eventSuffix}`;
      },
    };
  };
})(window.Dakiya3D);
