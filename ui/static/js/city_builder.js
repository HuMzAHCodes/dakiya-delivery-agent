window.Dakiya3D = window.Dakiya3D || {};

(function (ns) {
  "use strict";

  const SURFACE_Y = {
    0: 0.0,    // Stone brick road
    1: 0.14,   // Raised grass turf block
    2: -0.07,  // Sunken wet mud pit
    3: -0.14,  // Carved shallow water ford
  };

  ns.getSurfaceY = function (grid, row, col) {
    if (!grid || row < 0 || col < 0 || row >= grid.length || col >= grid.length) {
      return 0.0;
    }
    const val = grid[row][col];
    return val in SURFACE_Y ? SURFACE_Y[val] : 0.0;
  };

  ns.gridToWorld = function (row, col, gridSize, y) {
    const offset = (gridSize - 1) * 0.5;
    return new THREE.Vector3(col - offset, y || 0, row - offset);
  };

  function hashCell(row, col) {
    const n = Math.sin(row * 127.1 + col * 311.7) * 43758.5453;
    return n - Math.floor(n);
  }

  function makeVoxelTexture(drawPixelsFn, pxSize) {
    const size = pxSize || 16;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    drawPixelsFn(ctx, size);

    const tex = new THREE.CanvasTexture(canvas);
    tex.encoding = THREE.sRGBEncoding;
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  function px(ctx, x, y, color, w, h) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w || 1, h || 1);
  }

  function createGrassTopTexture() {
    return makeVoxelTexture((ctx, s) => {
      const greens = ["#5da832", "#69b83a", "#529929", "#74c244"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const h = Math.floor(hashCell(x + 11, y + 29) * greens.length);
          px(ctx, x, y, greens[h]);
        }
      }
    });
  }

  function createGrassSideTexture() {
    return makeVoxelTexture((ctx, s) => {
      const dirts = ["#7c5333", "#6e472b", "#8a5e3c", "#5e3c23"];
      const greens = ["#5da832", "#69b83a", "#529929"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const grassDepth = 2 + Math.floor(hashCell(x * 3, 7) * 2.6);
          if (y < grassDepth) {
            const g = Math.floor(hashCell(x + 5, y + 2) * greens.length);
            px(ctx, x, y, greens[g]);
          } else {
            const d = Math.floor(hashCell(x + 17, y + 41) * dirts.length);
            px(ctx, x, y, dirts[d]);
          }
        }
      }
      // Subtle pebble speckles in dirt
      px(ctx, 3, 9, "#64748b");
      px(ctx, 11, 12, "#64748b");
      px(ctx, 7, 14, "#475569");
    });
  }

  function createRoadStoneTexture() {
    return makeVoxelTexture((ctx, s) => {
      const stones = ["#475569", "#526072", "#3f4c5e", "#5b6a7d"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const st = Math.floor(hashCell(x + 31, y + 19) * stones.length);
          px(ctx, x, y, stones[st]);
        }
      }
      // Crisp stone-brick mortar grid (Minecraft stone bricks)
      ctx.fillStyle = "#334155";
      ctx.fillRect(0, 0, s, 1);
      ctx.fillRect(0, 8, s, 1);
      ctx.fillRect(0, 0, 1, 8);
      ctx.fillRect(8, 8, 1, 8);
      // Subtle sidewalk highlight edge & dashed center stone
      ctx.fillStyle = "#94a3b8";
      ctx.fillRect(1, 1, s - 2, 1);
      ctx.fillRect(1, s - 1, s - 2, 1);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillRect(6, 7, 4, 2);
    });
  }

  function createMudSlickTexture() {
    return makeVoxelTexture((ctx, s) => {
      const muds = ["#6b3e1e", "#5c3317", "#7c4a26", "#4a2710"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const m = Math.floor(hashCell(x + 53, y + 71) * muds.length);
          px(ctx, x, y, muds[m]);
        }
      }
      // Wet slick puddle pixels in center
      ctx.fillStyle = "#3b2314";
      ctx.fillRect(4, 5, 8, 6);
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(6, 7, 3, 1);
      ctx.fillStyle = "#bae6fd";
      ctx.fillRect(8, 6, 2, 1);
      // Amber voxel hazard corner pips so slick/muddy terrain is unmistakable
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(0, 0, 2, 2);
      ctx.fillRect(s - 2, 0, 2, 2);
      ctx.fillRect(0, s - 2, 2, 2);
      ctx.fillRect(s - 2, s - 2, 2, 2);
    });
  }

  function createWaterVoxelTexture() {
    return makeVoxelTexture((ctx, s) => {
      const blues = ["#0ea5e9", "#0284c7", "#38bdf8", "#0369a1"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const b = Math.floor(hashCell(x + 9, y + 63) * blues.length);
          px(ctx, x, y, blues[b]);
        }
      }
      // Classic pixelated water foam ripples
      ctx.fillStyle = "#e0f2fe";
      ctx.fillRect(2, 3, 5, 1);
      ctx.fillRect(9, 7, 4, 1);
      ctx.fillRect(3, 12, 6, 1);
    });
  }

  function createBuildingWallTexture() {
    return makeVoxelTexture((ctx, s) => {
      // #909090 stone/concrete voxel tower tone so buildings contrast cleanly against light sky
      const wall = ["#909090", "#848484", "#9c9c9c"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const c = Math.floor(hashCell(x + 7, y + 13) * wall.length);
          px(ctx, x, y, wall[c]);
        }
      }
      // Pixel mortar lines & recessed voxel windows
      ctx.fillStyle = "#666666";
      ctx.fillRect(0, 0, s, 1);
      ctx.fillRect(0, 8, s, 1);
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(2, 3, 4, 3);
      ctx.fillRect(10, 3, 4, 3);
      ctx.fillRect(2, 11, 4, 3);
      ctx.fillRect(10, 11, 4, 3);
      ctx.fillStyle = "#e0f2fe";
      ctx.fillRect(2, 3, 1, 2);
      ctx.fillRect(10, 3, 1, 2);
      ctx.fillRect(2, 11, 1, 2);
      ctx.fillRect(10, 11, 1, 2);
    });
  }

  function createLeafVoxelTexture() {
    return makeVoxelTexture((ctx, s) => {
      const leaves = ["#2e7d22", "#3a942b", "#226319", "#4aa638"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const l = Math.floor(hashCell(x + 41, y + 83) * leaves.length);
          px(ctx, x, y, leaves[l]);
        }
      }
    });
  }

  function createLogVoxelTexture() {
    return makeVoxelTexture((ctx, s) => {
      const bark = ["#6b4423", "#5a381c", "#7a4f2a"];
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const b = Math.floor(hashCell(x * 7, y) * bark.length);
          px(ctx, x, y, bark[b]);
        }
      }
    });
  }

  function createParcelChestTexture() {
    return makeVoxelTexture((ctx, s) => {
      ctx.fillStyle = "#d97706";
      ctx.fillRect(0, 0, s, s);
      ctx.fillStyle = "#92400e";
      ctx.fillRect(0, 0, s, 2);
      ctx.fillRect(0, s - 2, s, 2);
      ctx.fillRect(0, 0, 2, s);
      ctx.fillRect(s - 2, 0, 2, s);
      ctx.fillStyle = "#fbbf24";
      ctx.fillRect(2, 2, s - 4, s - 4);
      ctx.fillStyle = "#334155";
      ctx.fillRect(2, 6, s - 4, 2);
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(7, 5, 2, 4);
    });
  }

  ns.buildCity = function (scene, payload) {
    const inst = payload.instance;
    const twists = payload.twists;
    const N = inst.grid_size;
    const grid = inst.grid;

    const cityGroup = new THREE.Group();
    scene.add(cityGroup);

    // Minecraft Chunk Bedrock / Stone Slab Plinth
    const crustGeo = new THREE.BoxGeometry(N + 0.6, 0.45, N + 0.6);
    const crustMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.85,
      metalness: 0.05,
    });
    const crust = new THREE.Mesh(crustGeo, crustMat);
    crust.position.y = -1.22;
    crust.receiveShadow = true;
    cityGroup.add(crust);

    const bedrockGeo = new THREE.BoxGeometry(N + 1.0, 0.35, N + 1.0);
    const bedrockMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.9,
      metalness: 0.08,
    });
    const bedrock = new THREE.Mesh(bedrockGeo, bedrockMat);
    bedrock.position.y = -1.60;
    bedrock.receiveShadow = true;
    cityGroup.add(bedrock);

    // Bucket cells by terrain index (-1 blocked, 0 road, 1 grass, 2 mud, 3 ford)
    const buckets = { "-1": [], "0": [], "1": [], "2": [], "3": [] };
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const key = String(grid[r][c]);
        if (buckets[key]) buckets[key].push([r, c]);
      }
    }

    const grassTopMat = new THREE.MeshStandardMaterial({
      map: createGrassTopTexture(),
      roughness: 0.9,
      metalness: 0.02,
    });
    const grassSideMat = new THREE.MeshStandardMaterial({
      map: createGrassSideTexture(),
      roughness: 0.92,
      metalness: 0.02,
    });

    const terrainConfigs = {
      "0": {
        topY: SURFACE_Y[0],
        height: 1.0,
        material: new THREE.MeshStandardMaterial({
          map: createRoadStoneTexture(),
          roughness: 0.85,
          metalness: 0.05,
        }),
      },
      "1": {
        topY: SURFACE_Y[1],
        height: 1.14,
        // [+x, -x, +y (top), -y (bottom), +z, -z]
        material: [
          grassSideMat,
          grassSideMat,
          grassTopMat,
          grassSideMat,
          grassSideMat,
          grassSideMat,
        ],
      },
      "2": {
        topY: SURFACE_Y[2],
        height: 0.93,
        material: new THREE.MeshStandardMaterial({
          map: createMudSlickTexture(),
          roughness: 0.24,
          metalness: 0.12,
        }),
      },
      "3": {
        topY: SURFACE_Y[3],
        height: 0.86,
        material: new THREE.MeshStandardMaterial({
          map: createWaterVoxelTexture(),
          roughness: 0.14,
          metalness: 0.16,
          transparent: true,
          opacity: 0.86,
        }),
      },
    };

    const pickables = [];
    const cellMeta = new Map();
    const dummy = new THREE.Object3D();

    Object.entries(terrainConfigs).forEach(([key, cfg]) => {
      const cells = buckets[key];
      if (!cells.length) return;

      const geo = new THREE.BoxGeometry(1.0, cfg.height, 1.0);
      const mesh = new THREE.InstancedMesh(geo, cfg.material, cells.length);
      mesh.receiveShadow = true;
      mesh.castShadow = key === "1";
      mesh.userData = { terrainKey: Number(key), cells: cells };

      const centerY = cfg.topY - cfg.height * 0.5;
      cells.forEach(([r, c], idx) => {
        const pos = ns.gridToWorld(r, c, N, centerY);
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
          topY: cfg.topY,
        });
      });

      mesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(mesh);
      pickables.push(mesh);
    });

    // Voxel Minecraft Oak Trees on subset of grass blocks (skip start/stops)
    const occupied = new Set([
      `${inst.start[0]},${inst.start[1]}`,
      ...inst.delivery_stops.map(([sr, sc]) => `${sr},${sc}`),
    ]);
    const treeCells = buckets["1"].filter(
      ([r, c]) => !occupied.has(`${r},${c}`) && hashCell(r * 3, c * 5) > 0.78
    );
    if (treeCells.length) {
      const trunkGeo = new THREE.BoxGeometry(0.24, 0.52, 0.24);
      const trunkMat = new THREE.MeshStandardMaterial({
        map: createLogVoxelTexture(),
        roughness: 0.9,
      });
      const trunkMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, treeCells.length);
      trunkMesh.castShadow = true;

      const leafGeo = new THREE.BoxGeometry(0.68, 0.44, 0.68);
      const leafMat = new THREE.MeshStandardMaterial({
        map: createLeafVoxelTexture(),
        roughness: 0.85,
      });
      const leafMesh = new THREE.InstancedMesh(leafGeo, leafMat, treeCells.length);
      leafMesh.castShadow = true;
      leafMesh.receiveShadow = true;

      const topLeafGeo = new THREE.BoxGeometry(0.42, 0.28, 0.42);
      const topLeafMesh = new THREE.InstancedMesh(topLeafGeo, leafMat, treeCells.length);
      topLeafMesh.castShadow = true;

      treeCells.forEach(([r, c], idx) => {
        const baseY = SURFACE_Y[1];
        const pos = ns.gridToWorld(r, c, N, baseY);
        const ox = 0.16;
        const oz = -0.16;

        dummy.position.set(pos.x + ox, baseY + 0.26, pos.z + oz);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        trunkMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x + ox, baseY + 0.68, pos.z + oz);
        dummy.updateMatrix();
        leafMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x + ox, baseY + 0.98, pos.z + oz);
        dummy.updateMatrix();
        topLeafMesh.setMatrixAt(idx, dummy.matrix);
      });

      trunkMesh.instanceMatrix.needsUpdate = true;
      leafMesh.instanceMatrix.needsUpdate = true;
      topLeafMesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(trunkMesh, leafMesh, topLeafMesh);
    }

    // Blocked cells -> Stepped Voxel City Buildings
    const blockedCells = buckets["-1"];
    if (blockedCells.length) {
      const bGeo = new THREE.BoxGeometry(0.96, 1.0, 0.96);
      const bMat = new THREE.MeshStandardMaterial({
        map: createBuildingWallTexture(),
        color: 0xffffff,
        roughness: 0.65,
        metalness: 0.08,
      });
      const bMesh = new THREE.InstancedMesh(bGeo, bMat, blockedCells.length);
      bMesh.castShadow = true;
      bMesh.receiveShadow = true;
      bMesh.userData = { terrainKey: -1, cells: blockedCells };

      const roofGeo = new THREE.BoxGeometry(1.0, 0.12, 1.0);
      const roofMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.7,
      });
      const roofMesh = new THREE.InstancedMesh(roofGeo, roofMat, blockedCells.length);
      roofMesh.castShadow = true;
      roofMesh.receiveShadow = true;

      const color = new THREE.Color();
      const steppedHeights = [1.8, 2.3, 2.8, 3.4];
      blockedCells.forEach(([r, c], idx) => {
        const tier = Math.floor(hashCell(r, c) * steppedHeights.length);
        const h = steppedHeights[tier];
        const topY = h - 1.0;
        const pos = ns.gridToWorld(r, c, N, topY - h * 0.5);

        dummy.position.copy(pos);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        bMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x, topY + 0.06, pos.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        roofMesh.setMatrixAt(idx, dummy.matrix);

        const shade = 0.9 + hashCell(c, r) * 0.1;
        color.setRGB(shade * 0.97, shade * 0.98, shade);
        bMesh.setColorAt(idx, color);

        cellMeta.set(`${r},${c}`, {
          row: r,
          col: c,
          terrain: "blocked",
          cost: Infinity,
          blocked: true,
          toll: 0,
          topY: topY,
        });
      });

      bMesh.instanceMatrix.needsUpdate = true;
      if (bMesh.instanceColor) bMesh.instanceColor.needsUpdate = true;
      roofMesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(bMesh, roofMesh);
      pickables.push(bMesh);
    }

    // Start Depot -> Emerald Voxel Pad
    const startY = ns.getSurfaceY(grid, inst.start[0], inst.start[1]);
    const startPos = ns.gridToWorld(inst.start[0], inst.start[1], N, startY + 0.08);
    const depotGeo = new THREE.BoxGeometry(0.84, 0.16, 0.84);
    const depotMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.45,
      roughness: 0.3,
    });
    const depot = new THREE.Mesh(depotGeo, depotMat);
    depot.position.copy(startPos);
    cityGroup.add(depot);

    // Delivery Stop Beacons -> Beacon Light + Floating Pixel Chest
    const stopMarkers = [];
    const pillarGeo = new THREE.BoxGeometry(0.24, 1.7, 0.24);
    const parcelGeo = new THREE.BoxGeometry(0.38, 0.38, 0.38);
    const chestMat = new THREE.MeshStandardMaterial({
      map: createParcelChestTexture(),
      roughness: 0.35,
    });

    inst.delivery_stops.forEach(([r, c], idx) => {
      const stopY = ns.getSurfaceY(grid, r, c);
      const group = new THREE.Group();
      const basePos = ns.gridToWorld(r, c, N, stopY);
      group.position.copy(basePos);

      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xd97706,
        emissiveIntensity: 0.35,
        transparent: true,
        opacity: 0.38,
      });
      const pillar = new THREE.Mesh(pillarGeo, pillarMat);
      pillar.position.y = 0.85;
      group.add(pillar);

      const parcel = new THREE.Mesh(parcelGeo, chestMat);
      parcel.position.y = 1.48;
      parcel.castShadow = true;
      group.add(parcel);

      cityGroup.add(group);
      stopMarkers.push({ row: r, col: c, index: idx, group, pillar, parcel });
    });

    // Toll Gate Arches (voxel timber/amber gateposts)
    if (twists.tolls_enabled && twists.toll_gates && twists.toll_gates.length) {
      const postGeo = new THREE.BoxGeometry(0.14, 0.78, 0.14);
      const beamGeo = new THREE.BoxGeometry(0.94, 0.14, 0.14);
      const archMat = new THREE.MeshStandardMaterial({
        color: 0xd97706,
        emissive: 0xb45309,
        emissiveIntensity: 0.3,
        roughness: 0.5,
      });

      twists.toll_gates.forEach((gate) => {
        const gy = ns.getSurfaceY(grid, gate.row, gate.col);
        const g = new THREE.Group();
        const p = ns.gridToWorld(gate.row, gate.col, N, gy);
        g.position.copy(p);

        const left = new THREE.Mesh(postGeo, archMat);
        left.position.set(-0.4, 0.39, 0);
        const right = new THREE.Mesh(postGeo, archMat);
        right.position.set(0.4, 0.39, 0);
        const beam = new THREE.Mesh(beamGeo, archMat);
        beam.position.set(0, 0.75, 0);

        g.add(left, right, beam);
        cityGroup.add(g);

        const meta = cellMeta.get(`${gate.row},${gate.col}`);
        if (meta) meta.toll = gate.toll;
      });
    }

    return { cityGroup, pickables, cellMeta, stopMarkers };
  };
})(window.Dakiya3D);
