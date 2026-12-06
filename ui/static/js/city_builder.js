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

  ns.buildCity = function (scene, payload) {
    const inst = payload.instance;
    const twists = payload.twists;
    const N = inst.grid_size;
    const grid = inst.grid;

    const cityGroup = new THREE.Group();
    scene.add(cityGroup);

    // Base plinth under the 33x33 diorama
    const plinthGeo = new THREE.BoxGeometry(N + 1.4, 0.9, N + 1.4);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.85,
      metalness: 0.15,
    });
    const plinth = new THREE.Mesh(plinthGeo, plinthMat);
    plinth.position.y = -0.55;
    plinth.receiveShadow = true;
    cityGroup.add(plinth);

    // Bucket cells by terrain index (-1 blocked, 0 road, 1 grass, 2 mud, 3 ford)
    const buckets = { "-1": [], "0": [], "1": [], "2": [], "3": [] };
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const key = String(grid[r][c]);
        if (buckets[key]) buckets[key].push([r, c]);
      }
    }

    const terrainStyles = {
      "0": { color: 0x334155, height: 0.18, roughness: 0.85, metalness: 0.05 }, // road
      "1": { color: 0x2f855a, height: 0.26, roughness: 0.9, metalness: 0.02 },  // grass
      "2": { color: 0x7c4a2d, height: 0.14, roughness: 0.95, metalness: 0.02 }, // mud
      "3": { color: 0x0284c7, height: 0.11, roughness: 0.2, metalness: 0.25 },  // ford
    };

    const pickables = [];
    const cellMeta = new Map();
    const dummy = new THREE.Object3D();

    Object.entries(terrainStyles).forEach(([key, style]) => {
      const cells = buckets[key];
      if (!cells.length) return;

      const geo = new THREE.BoxGeometry(0.95, style.height, 0.95);
      const mat = new THREE.MeshStandardMaterial({
        color: style.color,
        roughness: style.roughness,
        metalness: style.metalness,
        transparent: key === "3",
        opacity: key === "3" ? 0.88 : 1.0,
      });

      const mesh = new THREE.InstancedMesh(geo, mat, cells.length);
      mesh.receiveShadow = true;
      mesh.castShadow = false;
      mesh.userData = { terrainKey: Number(key), cells: cells };

      cells.forEach(([r, c], idx) => {
        const pos = ns.gridToWorld(r, c, N, style.height * 0.5 - 0.1);
        dummy.position.copy(pos);
        dummy.scale.set(1, 1, 1);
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

    // Blocked cells -> low-poly city buildings (InstancedMesh)
    const blockedCells = buckets["-1"];
    if (blockedCells.length) {
      const bGeo = new THREE.BoxGeometry(0.86, 1.0, 0.86);
      const bMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.6,
        metalness: 0.25,
      });
      const bMesh = new THREE.InstancedMesh(bGeo, bMat, blockedCells.length);
      bMesh.castShadow = true;
      bMesh.receiveShadow = true;
      bMesh.userData = { terrainKey: -1, cells: blockedCells };

      const color = new THREE.Color();
      blockedCells.forEach(([r, c], idx) => {
        const h = 0.75 + hashCell(r, c) * 1.45;
        const pos = ns.gridToWorld(r, c, N, h * 0.5 - 0.08);
        dummy.position.copy(pos);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        bMesh.setMatrixAt(idx, dummy.matrix);

        const shade = 0.78 + hashCell(c, r) * 0.35;
        color.setRGB(0.28 * shade, 0.34 * shade, 0.44 * shade);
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
      cityGroup.add(bMesh);
      pickables.push(bMesh);
    }

    // Start Depot Pad
    const startPos = ns.gridToWorld(inst.start[0], inst.start[1], N, 0.12);
    const depotGeo = new THREE.CylinderGeometry(0.42, 0.48, 0.14, 16);
    const depotMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.6,
      roughness: 0.35,
    });
    const depot = new THREE.Mesh(depotGeo, depotMat);
    depot.position.copy(startPos);
    cityGroup.add(depot);

    // Delivery Stop Beacons
    const stopMarkers = [];
    const pillarGeo = new THREE.CylinderGeometry(0.14, 0.24, 1.8, 12);
    const parcelGeo = new THREE.BoxGeometry(0.32, 0.32, 0.32);

    inst.delivery_stops.forEach(([r, c], idx) => {
      const group = new THREE.Group();
      const basePos = ns.gridToWorld(r, c, N, 0.15);
      group.position.copy(basePos);

      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xf59e0b,
        emissiveIntensity: 0.45,
        transparent: true,
        opacity: 0.42,
      });
      const pillar = new THREE.Mesh(pillarGeo, pillarMat);
      pillar.position.y = 0.9;
      group.add(pillar);

      const parcelMat = new THREE.MeshStandardMaterial({
        color: 0xfbbf24,
        emissive: 0xd97706,
        emissiveIntensity: 0.4,
        roughness: 0.3,
      });
      const parcel = new THREE.Mesh(parcelGeo, parcelMat);
      parcel.position.y = 1.45;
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
        color: 0xf59e0b,
        emissive: 0xb45309,
        emissiveIntensity: 0.55,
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
