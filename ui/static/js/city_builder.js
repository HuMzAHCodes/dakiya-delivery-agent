window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  ns.gridToWorld = function (row, col, gridSize, y) {
    const offset = (gridSize - 1) * 0.5;
    return new THREE.Vector3(col - offset, y || 0, row - offset);
  };

  function hashCell(row, col) {
    const n = Math.sin(row * 127.1 + col * 311.7) * 43758.5453;
    return n - Math.floor(n);
  }

  function makeCanvasTexture(drawFn, size) {
    const canvas = document.createElement("canvas");
    canvas.width = size || 128;
    canvas.height = size || 128;
    const ctx = canvas.getContext("2d");
    drawFn(ctx, canvas.width, canvas.height);
    const tex = new THREE.CanvasTexture(canvas);
    tex.encoding = THREE.sRGBEncoding;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return tex;
  }

  function createRoadTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Crisp dark asphalt road
      ctx.fillStyle = "#2b3544";
      ctx.fillRect(0, 0, w, h);

      // Clean curb trim around tile edge
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 6;
      ctx.strokeRect(3, 3, w - 6, h - 6);

      // Bright dashed lane markings
      ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 12]);
      ctx.beginPath();
      ctx.moveTo(w * 0.5, 10);
      ctx.lineTo(w * 0.5, h - 10);
      ctx.moveTo(10, h * 0.5);
      ctx.lineTo(w - 10, h * 0.5);
      ctx.stroke();
    });
  }

  function createGrassTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Vivid rich emerald-meadow green
      ctx.fillStyle = "#16a34a";
      ctx.fillRect(0, 0, w, h);

      // Crisp natural turf variation
      for (let i = 0; i < 42; i++) {
        const x = ((i * 37) % (w - 18)) + 9;
        const y = ((i * 73) % (h - 18)) + 9;
        ctx.fillStyle = i % 2 === 0 ? "#22c55e" : "#15803d";
        ctx.fillRect(x, y, 10, 10);
      }

      ctx.strokeStyle = "#14532d";
      ctx.lineWidth = 4;
      ctx.strokeRect(2, 2, w - 4, h - 4);
    });
  }

  function createMudSlickTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Rich earthy mud base
      ctx.fillStyle = "#78350f";
      ctx.fillRect(0, 0, w, h);

      // Glossy wet mud puddle
      ctx.fillStyle = "#451a03";
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.5, 32, 20, 0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(253, 224, 71, 0.35)";
      ctx.beginPath();
      ctx.ellipse(w * 0.43, h * 0.44, 13, 6, 0.35, 0, Math.PI * 2);
      ctx.fill();

      // Bright amber warning chevrons signaling slick/high-cost mud
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(6, 28);
      ctx.lineTo(28, 6);
      ctx.moveTo(w - 28, h - 6);
      ctx.lineTo(w - 6, h - 28);
      ctx.moveTo(w - 28, 6);
      ctx.lineTo(w - 6, 28);
      ctx.moveTo(6, h - 28);
      ctx.lineTo(28, h - 6);
      ctx.stroke();

      ctx.strokeStyle = "#d97706";
      ctx.lineWidth = 4;
      ctx.strokeRect(2, 2, w - 4, h - 4);
    });
  }

  function createFordWaterTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Vivid bright sky-blue water crossing
      ctx.fillStyle = "#0284c7";
      ctx.fillRect(0, 0, w, h);

      // Crisp white ripple lines
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      [0.26, 0.5, 0.74].forEach((rowFrac, idx) => {
        const y = h * rowFrac;
        const shift = idx % 2 === 0 ? 0 : 12;
        ctx.beginPath();
        ctx.moveTo(14 + shift, y);
        ctx.quadraticCurveTo(w * 0.35, y - 9, w * 0.55, y);
        ctx.quadraticCurveTo(w * 0.75, y + 9, w - 14, y);
        ctx.stroke();
      });

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 4;
      ctx.strokeRect(2, 2, w - 4, h - 4);
    });
  }

  function createBuildingFacadeTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Exact #909090 architectural grey base
      ctx.fillStyle = "#909090";
      ctx.fillRect(0, 0, w, h);

      // Subtle window grid recessed into #909090 facade
      ctx.fillStyle = "#5c6470";
      for (let row = 16; row < h - 16; row += 24) {
        for (let col = 16; col < w - 16; col += 24) {
          ctx.fillRect(col, row, 14, 12);
        }
      }

      ctx.strokeStyle = "#787878";
      ctx.lineWidth = 6;
      ctx.strokeRect(3, 3, w - 6, h - 6);
    });
  }

  ns.buildCity = function (scene, payload) {
    const inst = payload.instance;
    const twists = payload.twists;
    const N = inst.grid_size;
    const grid = inst.grid;

    const cityGroup = new THREE.Group();
    scene.add(cityGroup);

    // Architectural studio base plinth & perimeter rim
    const plinthGeo = new THREE.BoxGeometry(N + 1.4, 0.85, N + 1.4);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.75,
      metalness: 0.05,
    });
    const plinth = new THREE.Mesh(plinthGeo, plinthMat);
    plinth.position.y = -0.52;
    plinth.receiveShadow = true;
    cityGroup.add(plinth);

    const rimGeo = new THREE.BoxGeometry(N + 1.75, 0.16, N + 1.75);
    const rimMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.6,
      metalness: 0.1,
    });
    const rim = new THREE.Mesh(rimGeo, rimMat);
    rim.position.y = -0.88;
    rim.receiveShadow = true;
    cityGroup.add(rim);

    // Bucket cells by terrain index (-1 blocked, 0 road, 1 grass, 2 mud, 3 ford)
    const buckets = { "-1": [], "0": [], "1": [], "2": [], "3": [] };
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const key = String(grid[r][c]);
        if (buckets[key]) buckets[key].push([r, c]);
      }
    }

    const terrainStyles = {
      "0": {
        map: createRoadTexture(),
        color: 0xffffff,
        height: 0.14,
        roughness: 0.78,
        metalness: 0.06,
      },
      "1": {
        map: createGrassTexture(),
        color: 0xffffff,
        height: 0.24,
        roughness: 0.88,
        metalness: 0.02,
      },
      "2": {
        map: createMudSlickTexture(),
        color: 0xffffff,
        height: 0.12,
        roughness: 0.26, // glossy slick mud surface
        metalness: 0.12,
      },
      "3": {
        map: createFordWaterTexture(),
        color: 0xffffff,
        height: 0.09,
        roughness: 0.14, // bright wet water specular
        metalness: 0.18,
        transparent: true,
        opacity: 0.92,
      },
    };

    const pickables = [];
    const cellMeta = new Map();
    const dummy = new THREE.Object3D();

    Object.entries(terrainStyles).forEach(([key, style]) => {
      const cells = buckets[key];
      if (!cells.length) return;

      const geo = new THREE.BoxGeometry(0.96, style.height, 0.96);
      const mat = new THREE.MeshStandardMaterial({
        map: style.map,
        color: style.color,
        roughness: style.roughness,
        metalness: style.metalness,
        transparent: Boolean(style.transparent),
        opacity: style.opacity || 1.0,
      });

      const mesh = new THREE.InstancedMesh(geo, mat, cells.length);
      mesh.receiveShadow = true;
      mesh.castShadow = false;
      mesh.userData = { terrainKey: Number(key), cells: cells };

      cells.forEach(([r, c], idx) => {
        const pos = ns.gridToWorld(r, c, N, style.height * 0.5 - 0.1);
        dummy.position.copy(pos);
        dummy.scale.set(1, 1, 1);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);

        const tName = inst.terrain_names[Number(key)];
        cellMeta.set(`${r},${c}`, {
          row: r,
          col: c,
          terrain: tName,
          cost: inst.terrain_cost[tName],
          blocked: false,
          toll: 0,
        });
      });

      mesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(mesh);
      pickables.push(mesh);
    });

    // Subtle miniature trees on select grass park tiles (skip start/stops so paths stay clean)
    const occupied = new Set([
      `${inst.start[0]},${inst.start[1]}`,
      ...inst.delivery_stops.map(([sr, sc]) => `${sr},${sc}`),
    ]);
    const treeCells = buckets["1"].filter(
      ([r, c]) => !occupied.has(`${r},${c}`) && hashCell(r * 3, c * 5) > 0.72
    );
    if (treeCells.length) {
      const crownGeo = new THREE.ConeGeometry(0.18, 0.42, 6);
      const crownMat = new THREE.MeshStandardMaterial({
        color: 0x15803d,
        roughness: 0.85,
      });
      const treeMesh = new THREE.InstancedMesh(crownGeo, crownMat, treeCells.length);
      treeMesh.castShadow = true;
      treeCells.forEach(([r, c], idx) => {
        const pos = ns.gridToWorld(r, c, N, 0.34);
        dummy.position.set(pos.x + 0.24, pos.y, pos.z - 0.24);
        const s = 0.85 + hashCell(c, r) * 0.4;
        dummy.scale.set(s, s, s);
        dummy.updateMatrix();
        treeMesh.setMatrixAt(idx, dummy.matrix);
      });
      treeMesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(treeMesh);
    }

    // Blocked cells -> #909090 architectural towers + rooftop trim
    const blockedCells = buckets["-1"];
    if (blockedCells.length) {
      const bGeo = new THREE.BoxGeometry(0.86, 1.0, 0.86);
      const bMat = new THREE.MeshStandardMaterial({
        map: createBuildingFacadeTexture(),
        color: 0xffffff,
        roughness: 0.65,
        metalness: 0.08,
      });
      const bMesh = new THREE.InstancedMesh(bGeo, bMat, blockedCells.length);
      bMesh.castShadow = true;
      bMesh.receiveShadow = true;
      bMesh.userData = { terrainKey: -1, cells: blockedCells };

      const capGeo = new THREE.BoxGeometry(0.90, 0.08, 0.90);
      const capMat = new THREE.MeshStandardMaterial({
        color: 0x707070,
        roughness: 0.55,
        metalness: 0.15,
      });
      const capMesh = new THREE.InstancedMesh(capGeo, capMat, blockedCells.length);
      capMesh.castShadow = true;

      const color = new THREE.Color();
      blockedCells.forEach(([r, c], idx) => {
        const h = 0.72 + hashCell(r, c) * 1.45;
        const pos = ns.gridToWorld(r, c, N, h * 0.5 - 0.08);
        dummy.position.copy(pos);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        bMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x, h - 0.05, pos.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        capMesh.setMatrixAt(idx, dummy.matrix);

        const shade = 0.94 + hashCell(c, r) * 0.08;
        color.setRGB(shade, shade, shade);
        bMesh.setColorAt(idx, color);

        cellMeta.set(`${r},${c}`, {
          row: r,
          col: c,
          terrain: "blocked",
          cost: Infinity,
          blocked: true,
          toll: 0,
        });
      });

      bMesh.instanceMatrix.needsUpdate = true;
      if (bMesh.instanceColor) bMesh.instanceColor.needsUpdate = true;
      capMesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(bMesh);
      cityGroup.add(capMesh);
      pickables.push(bMesh);
    }

    // Start Depot Pad
    const startPos = ns.gridToWorld(inst.start[0], inst.start[1], N, 0.12);
    const depotGeo = new THREE.CylinderGeometry(0.42, 0.48, 0.14, 18);
    const depotMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.45,
      roughness: 0.35,
    });
    const depot = new THREE.Mesh(depotGeo, depotMat);
    depot.position.copy(startPos);
    cityGroup.add(depot);

    // Delivery Stop Beacons
    const stopMarkers = [];
    const pillarGeo = new THREE.CylinderGeometry(0.14, 0.24, 1.8, 12);
    const parcelGeo = new THREE.BoxGeometry(0.34, 0.34, 0.34);

    inst.delivery_stops.forEach(([r, c], idx) => {
      const group = new THREE.Group();
      const basePos = ns.gridToWorld(r, c, N, 0.14);
      group.position.copy(basePos);

      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xd97706,
        emissiveIntensity: 0.35,
        transparent: true,
        opacity: 0.42,
      });
      const pillar = new THREE.Mesh(pillarGeo, pillarMat);
      pillar.position.y = 0.9;
      group.add(pillar);

      const parcelMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xd97706,
        emissiveIntensity: 0.28,
        roughness: 0.3,
      });
      const parcel = new THREE.Mesh(parcelGeo, parcelMat);
      parcel.position.y = 1.48;
      parcel.castShadow = true;
      group.add(parcel);

      cityGroup.add(group);
      stopMarkers.push({ row: r, col: c, index: idx, group, pillar, parcel });
    });

    // Toll Gate Arches (if tolls enabled and present)
    if (twists.tolls_enabled && twists.toll_gates && twists.toll_gates.length) {
      const postGeo = new THREE.BoxGeometry(0.1, 0.75, 0.1);
      const beamGeo = new THREE.BoxGeometry(0.88, 0.1, 0.1);
      const archMat = new THREE.MeshStandardMaterial({
        color: 0xd97706,
        emissive: 0xb45309,
        emissiveIntensity: 0.35,
      });

      twists.toll_gates.forEach((gate) => {
        const g = new THREE.Group();
        const p = ns.gridToWorld(gate.row, gate.col, N, 0.12);
        g.position.copy(p);

        const left = new THREE.Mesh(postGeo, archMat);
        left.position.set(-0.38, 0.38, 0);
        const right = new THREE.Mesh(postGeo, archMat);
        right.position.set(0.38, 0.38, 0);
        const beam = new THREE.Mesh(beamGeo, archMat);
        beam.position.set(0, 0.72, 0);

        g.add(left, right, beam);
        cityGroup.add(g);

        const meta = cellMeta.get(`${gate.row},${gate.col}`);
        if (meta) meta.toll = gate.toll;
      });
    }

    return { cityGroup, pickables, cellMeta, stopMarkers };
  };
})(window.Dakiya3D);
