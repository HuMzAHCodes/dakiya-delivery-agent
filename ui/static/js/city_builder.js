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

  function makeRoundedRectShape(width, depth, radius) {
    const hw = width * 0.5;
    const hd = depth * 0.5;
    const r = Math.min(radius, hw * 0.9, hd * 0.9);
    const shape = new THREE.Shape();
    shape.moveTo(-hw + r, -hd);
    shape.lineTo(hw - r, -hd);
    shape.quadraticCurveTo(hw, -hd, hw, -hd + r);
    shape.lineTo(hw, hd - r);
    shape.quadraticCurveTo(hw, hd, hw - r, hd);
    shape.lineTo(-hw + r, hd);
    shape.quadraticCurveTo(-hw, hd, -hw, hd - r);
    shape.lineTo(-hw, -hd + r);
    shape.quadraticCurveTo(-hw, -hd, -hw + r, -hd);
    return shape;
  }

  /**
   * Build a beveled, rounded-corner clay block lying flat on XZ, centered at (0, 0, 0).
   */
  ns.createClayBlockGeo = function (width, height, depth, cornerRadius, bevel) {
    const b = Math.min(bevel || 0.04, height * 0.28, width * 0.18, depth * 0.18);
    const innerW = Math.max(0.05, width - 2 * b);
    const innerD = Math.max(0.05, depth - 2 * b);
    const innerH = Math.max(0.02, height - 2 * b);
    const r = Math.max(0.01, (cornerRadius || 0.14) - b * 0.5);

    const shape = makeRoundedRectShape(innerW, innerD, r);
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: innerH,
      bevelEnabled: true,
      bevelThickness: b,
      bevelSize: b,
      bevelSegments: 3,
      curveSegments: 4,
    });
    geo.rotateX(-Math.PI * 0.5);
    geo.center();

    // Normalize top planar UVs to [0, 1] x [0, 1] so CanvasTextures map cleanly onto top faces.
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      const u = pos.getX(i) / width + 0.5;
      const v = pos.getZ(i) / depth + 0.5;
      uv.setXY(i, u, 1.0 - v);
    }
    uv.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  };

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

  function createClayRoadTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Deep crisp asphalt slate for high contrast against buildings & light backdrop
      ctx.fillStyle = "#273244";
      ctx.fillRect(0, 0, w, h);

      // Subtle sidewalk curb ring
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 7;
      ctx.strokeRect(4, 4, w - 8, h - 8);

      // Crisp cream dashed road centerlines
      ctx.strokeStyle = "rgba(248, 250, 252, 0.85)";
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      ctx.setLineDash([12, 14]);
      ctx.beginPath();
      ctx.moveTo(w * 0.5, 14);
      ctx.lineTo(w * 0.5, h - 14);
      ctx.moveTo(14, h * 0.5);
      ctx.lineTo(w - 14, h * 0.5);
      ctx.stroke();
    });
  }

  function createClayGrassTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Rich botanical park green
      ctx.fillStyle = "#2e8b57";
      ctx.fillRect(0, 0, w, h);

      // Tactile meadow dots
      for (let i = 0; i < 36; i++) {
        const x = ((i * 41) % (w - 22)) + 11;
        const y = ((i * 67) % (h - 22)) + 11;
        ctx.fillStyle = i % 2 === 0 ? "rgba(134, 239, 172, 0.36)" : "rgba(20, 83, 45, 0.28)";
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  function createClayMudTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Deep rich terracotta-mahogany mud
      ctx.fillStyle = "#7c2d12";
      ctx.fillRect(0, 0, w, h);

      // Glossy dark puddle + specular glint
      ctx.fillStyle = "rgba(67, 20, 7, 0.65)";
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.52, 32, 20, 0.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(253, 224, 71, 0.35)";
      ctx.beginPath();
      ctx.ellipse(w * 0.43, h * 0.45, 13, 6, 0.3, 0, Math.PI * 2);
      ctx.fill();

      // Bold amber warning chevrons signaling slick/heavy mud
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 8;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(12, 30);
      ctx.lineTo(30, 12);
      ctx.moveTo(w - 30, h - 12);
      ctx.lineTo(w - 12, h - 30);
      ctx.moveTo(w - 30, 12);
      ctx.lineTo(w - 12, 30);
      ctx.moveTo(12, h - 30);
      ctx.lineTo(30, h - 12);
      ctx.stroke();
    });
  }

  function createClayFordTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Vivid deep cerulean-cobalt shallow crossing
      ctx.fillStyle = "#0284c7";
      ctx.fillRect(0, 0, w, h);

      // Bright crisp white water ripple crests
      ctx.strokeStyle = "rgba(255, 255, 255, 0.88)";
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      [0.3, 0.54, 0.76].forEach((rowFrac, idx) => {
        const y = h * rowFrac;
        const shift = idx % 2 === 0 ? 0 : 10;
        ctx.beginPath();
        ctx.moveTo(16 + shift, y);
        ctx.quadraticCurveTo(w * 0.38, y - 8, w * 0.56, y);
        ctx.quadraticCurveTo(w * 0.74, y + 8, w - 16, y);
        ctx.stroke();
      });
    });
  }

  function createClayBuildingTexture() {
    return makeCanvasTexture((ctx, w, h) => {
      // Crisp cool-ivory architectural wall with high-contrast slate windows
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = "#64748b";
      for (let row = 18; row < h - 18; row += 24) {
        for (let col = 18; col < w - 18; col += 24) {
          ctx.fillRect(col, row, 13, 11);
        }
      }

      ctx.strokeStyle = "#cbd5e1";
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

    // Deep dark-slate architectural board plinth & dark outer tray for high contrast on light canvas
    const plinthGeo = ns.createClayBlockGeo(N + 1.6, 0.95, N + 1.6, 0.9, 0.14);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.72,
      metalness: 0.08,
    });
    const plinth = new THREE.Mesh(plinthGeo, plinthMat);
    plinth.position.y = -0.56;
    plinth.receiveShadow = true;
    cityGroup.add(plinth);

    const rimGeo = ns.createClayBlockGeo(N + 2.2, 0.32, N + 2.2, 1.15, 0.08);
    const rimMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.58,
      metalness: 0.14,
    });
    const rim = new THREE.Mesh(rimGeo, rimMat);
    rim.position.y = -0.92;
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
        map: createClayRoadTexture(),
        color: 0xffffff,
        height: 0.18,
        bevel: 0.045,
        roughness: 0.74,
        metalness: 0.02,
      },
      "1": {
        map: createClayGrassTexture(),
        color: 0xffffff,
        height: 0.30,
        bevel: 0.06,
        roughness: 0.84,
        metalness: 0.01,
      },
      "2": {
        map: createClayMudTexture(),
        color: 0xffffff,
        height: 0.16,
        bevel: 0.045,
        roughness: 0.28,
        metalness: 0.08,
      },
      "3": {
        map: createClayFordTexture(),
        color: 0xffffff,
        height: 0.12,
        bevel: 0.035,
        roughness: 0.14,
        metalness: 0.12,
        transparent: true,
        opacity: 0.90,
      },
    };

    const pickables = [];
    const cellMeta = new Map();
    const dummy = new THREE.Object3D();

    Object.entries(terrainStyles).forEach(([key, style]) => {
      const cells = buckets[key];
      if (!cells.length) return;

      const geo = ns.createClayBlockGeo(0.93, style.height, 0.93, 0.16, style.bevel);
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
      mesh.castShadow = true;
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

    // Puffy clay park trees (spherical clay crowns + soft trunk) on ~28% of grass cells
    const occupied = new Set([
      `${inst.start[0]},${inst.start[1]}`,
      ...inst.delivery_stops.map(([sr, sc]) => `${sr},${sc}`),
    ]);
    const treeCells = buckets["1"].filter(
      ([r, c]) => !occupied.has(`${r},${c}`) && hashCell(r * 3, c * 5) > 0.72
    );
    if (treeCells.length) {
      const trunkGeo = new THREE.CylinderGeometry(0.05, 0.065, 0.22, 10);
      const trunkMat = new THREE.MeshStandardMaterial({
        color: 0xb07d56,
        roughness: 0.85,
      });
      const trunkMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, treeCells.length);
      trunkMesh.castShadow = true;

      const crownGeo = new THREE.SphereGeometry(0.20, 14, 12);
      const crownMat = new THREE.MeshStandardMaterial({
        color: 0x166534,
        roughness: 0.72,
        metalness: 0.02,
      });
      const crownMesh = new THREE.InstancedMesh(crownGeo, crownMat, treeCells.length);
      crownMesh.castShadow = true;

      treeCells.forEach(([r, c], idx) => {
        const pos = ns.gridToWorld(r, c, N, 0.28);
        const s = 0.85 + hashCell(c, r) * 0.38;
        const ox = 0.22;
        const oz = -0.22;

        dummy.position.set(pos.x + ox, 0.28, pos.z + oz);
        dummy.scale.set(s, s, s);
        dummy.updateMatrix();
        trunkMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x + ox, 0.44 + 0.06 * s, pos.z + oz);
        dummy.scale.set(s, s * 1.05, s);
        dummy.updateMatrix();
        crownMesh.setMatrixAt(idx, dummy.matrix);
      });
      trunkMesh.instanceMatrix.needsUpdate = true;
      crownMesh.instanceMatrix.needsUpdate = true;
      cityGroup.add(trunkMesh);
      cityGroup.add(crownMesh);
    }

    // Blocked cells -> Soft rounded clay architectural towers + pillowy pastel caps
    const blockedCells = buckets["-1"];
    if (blockedCells.length) {
      const bGeo = ns.createClayBlockGeo(0.84, 1.0, 0.84, 0.18, 0.07);
      const bMat = new THREE.MeshStandardMaterial({
        map: createClayBuildingTexture(),
        color: 0xffffff,
        roughness: 0.72,
        metalness: 0.03,
      });
      const bMesh = new THREE.InstancedMesh(bGeo, bMat, blockedCells.length);
      bMesh.castShadow = true;
      bMesh.receiveShadow = true;
      bMesh.userData = { terrainKey: -1, cells: blockedCells };

      const capGeo = ns.createClayBlockGeo(0.76, 0.14, 0.76, 0.16, 0.045);
      const capMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.58,
        metalness: 0.12,
      });
      const capMesh = new THREE.InstancedMesh(capGeo, capMat, blockedCells.length);
      capMesh.castShadow = true;

      const color = new THREE.Color();
      const pastelPalette = [
        [0.98, 0.99, 1.0],
        [0.94, 0.97, 1.0],
        [0.99, 0.96, 0.93],
        [0.95, 0.98, 0.96],
      ];

      blockedCells.forEach(([r, c], idx) => {
        const h = 0.78 + hashCell(r, c) * 1.4;
        const pos = ns.gridToWorld(r, c, N, h * 0.5 - 0.08);
        dummy.position.copy(pos);
        dummy.scale.set(1, h, 1);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        bMesh.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(pos.x, h - 0.04, pos.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        capMesh.setMatrixAt(idx, dummy.matrix);

        const pal = pastelPalette[Math.floor(hashCell(c, r) * pastelPalette.length) % pastelPalette.length];
        color.setRGB(pal[0], pal[1], pal[2]);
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

    // Start Depot Pad (soft mint clay puck)
    const startPos = ns.gridToWorld(inst.start[0], inst.start[1], N, 0.14);
    const depotGeo = new THREE.CylinderGeometry(0.40, 0.46, 0.16, 22);
    const depotMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.35,
      roughness: 0.55,
    });
    const depot = new THREE.Mesh(depotGeo, depotMat);
    depot.position.copy(startPos);
    depot.castShadow = true;
    cityGroup.add(depot);

    // Control Tower Depot Charging Bays (visible in Control Tower Mode)
    const projectMode = payload.project_mode || {};
    if (projectMode.enabled && Number(projectMode.charging_bays) > 0) {
      const bayCount = Number(projectMode.charging_bays);
      const bayGeo = new THREE.CylinderGeometry(0.22, 0.25, 0.10, 18);
      const ringGeo = new THREE.TorusGeometry(0.24, 0.025, 8, 24);
      const postGeo = new THREE.BoxGeometry(0.10, 0.36, 0.10);
      for (let b = 0; b < bayCount; b += 1) {
        const angle = (b / Math.max(1, bayCount)) * Math.PI + Math.PI * 0.25;
        const bx = startPos.x + Math.cos(angle) * 0.72;
        const bz = startPos.z + Math.sin(angle) * 0.72;

        const bayMat = new THREE.MeshStandardMaterial({
          color: 0x06b6d4,
          emissive: 0x0891b2,
          emissiveIntensity: 0.65,
          roughness: 0.35,
        });
        const bayPad = new THREE.Mesh(bayGeo, bayMat);
        bayPad.position.set(bx, startPos.y - 0.02, bz);
        bayPad.castShadow = true;
        cityGroup.add(bayPad);

        const ringMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.set(bx, startPos.y + 0.04, bz);
        cityGroup.add(ring);

        const postMat = new THREE.MeshStandardMaterial({
          color: 0x0f172a,
          emissive: 0x22d3ee,
          emissiveIntensity: 0.35,
        });
        const post = new THREE.Mesh(postGeo, postMat);
        post.position.set(bx, startPos.y + 0.18, bz - 0.18);
        cityGroup.add(post);
      }
    }

    // Control Tower Special Parcel Markers (hazmat / fragile / standard)
    const projectParcels = Array.isArray(projectMode.parcels) ? projectMode.parcels : [];
    if (projectMode.enabled && projectParcels.length > 0) {
      const classColors = {
        hazmat: { color: 0xf43f5e, emissive: 0xe11d48, y: 0.56, r: 0.16 },
        fragile: { color: 0xa855f7, emissive: 0x7e22ce, y: 0.62, r: 0.16 },
        standard: { color: 0x38bdf8, emissive: 0x0284c7, y: 0.44, r: 0.11 },
      };
      const beaconGeo = new THREE.OctahedronGeometry(1, 0);
      projectParcels.forEach((p) => {
        const spec = classColors[p.parcel_class] || classColors.standard;
        const pos = ns.gridToWorld(p.row, p.col, N, spec.y);
        const mat = new THREE.MeshStandardMaterial({
          color: spec.color,
          emissive: spec.emissive,
          emissiveIntensity: p.parcel_class === "standard" ? 0.35 : 0.7,
          roughness: 0.3,
        });
        const marker = new THREE.Mesh(beaconGeo, mat);
        marker.scale.setScalar(spec.r);
        marker.position.copy(pos);
        cityGroup.add(marker);
      });
    }

    // Delivery Stop Beacons (soft amber clay parcels + translucent halo column)
    const stopMarkers = [];
    const pillarGeo = new THREE.CylinderGeometry(0.14, 0.24, 1.75, 16);
    const parcelGeo = ns.createClayBlockGeo(0.36, 0.36, 0.36, 0.08, 0.04);

    inst.delivery_stops.forEach(([r, c], idx) => {
      const group = new THREE.Group();
      const basePos = ns.gridToWorld(r, c, N, 0.15);
      group.position.copy(basePos);

      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xd97706,
        emissiveIntensity: 0.3,
        transparent: true,
        opacity: 0.38,
      });
      const pillar = new THREE.Mesh(pillarGeo, pillarMat);
      pillar.position.y = 0.88;
      group.add(pillar);

      const parcelMat = new THREE.MeshStandardMaterial({
        color: 0xfbbf24,
        emissive: 0xd97706,
        emissiveIntensity: 0.25,
        roughness: 0.45,
      });
      const parcel = new THREE.Mesh(parcelGeo, parcelMat);
      parcel.position.y = 1.48;
      parcel.castShadow = true;
      group.add(parcel);

      cityGroup.add(group);
      stopMarkers.push({ row: r, col: c, index: idx, group, pillar, parcel });
    });

    // Toll Gate Arches (rounded clay pillars & beam)
    if (twists.tolls_enabled && twists.toll_gates && twists.toll_gates.length) {
      const postGeo = new THREE.CylinderGeometry(0.055, 0.065, 0.72, 12);
      const beamGeo = ns.createClayBlockGeo(0.88, 0.13, 0.14, 0.05, 0.03);
      const archMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xb45309,
        emissiveIntensity: 0.28,
        roughness: 0.52,
      });

      twists.toll_gates.forEach((gate) => {
        const g = new THREE.Group();
        const p = ns.gridToWorld(gate.row, gate.col, N, 0.12);
        g.position.copy(p);

        const left = new THREE.Mesh(postGeo, archMat);
        left.position.set(-0.36, 0.36, 0);
        left.castShadow = true;
        const right = new THREE.Mesh(postGeo, archMat);
        right.position.set(0.36, 0.36, 0);
        right.castShadow = true;
        const beam = new THREE.Mesh(beamGeo, archMat);
        beam.position.set(0, 0.72, 0);
        beam.castShadow = true;

        g.add(left, right, beam);
        cityGroup.add(g);

        const meta = cellMeta.get(`${gate.row},${gate.col}`);
        if (meta) meta.toll = gate.toll;
      });
    }

    return { cityGroup, pickables, cellMeta, stopMarkers };
  };
})(window.Dakiya3D);
