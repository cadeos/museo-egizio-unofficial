let map;
let markers = [];
let attestations = [];
let syncretismEdges = [];
let godProfiles = { gods: {} };
let collectedIds = new Set();
let collectedOrder = [];
let selectedGraphGodId = null;
let previewCircle = null;
let pickFlashCircle = null;
let graphDragState = null;

const EGYPT_BOUNDS = { south: 21.8, west: 24.7, north: 31.6, east: 36.5 };

const EGYPT_MAJOR_CITIES = [
  { name: "Cairo", lat: 30.0444, lon: 31.2357, radiusKm: 28 },
  { name: "Alexandria", lat: 31.2001, lon: 29.9187, radiusKm: 22 },
  { name: "Giza", lat: 30.0131, lon: 31.2089, radiusKm: 18 },
  { name: "Luxor", lat: 25.6872, lon: 32.6396, radiusKm: 20 },
  { name: "Aswan", lat: 24.0889, lon: 32.8998, radiusKm: 18 },
  { name: "Port Said", lat: 31.2653, lon: 32.3019, radiusKm: 16 },
  { name: "Suez", lat: 29.9668, lon: 32.5498, radiusKm: 16 },
  { name: "Ismailia", lat: 30.5965, lon: 32.2715, radiusKm: 14 },
  { name: "Mansoura", lat: 31.0364, lon: 31.3807, radiusKm: 14 },
  { name: "Tanta", lat: 30.7865, lon: 31.0004, radiusKm: 14 },
  { name: "Zagazig", lat: 30.5877, lon: 31.502, radiusKm: 14 },
  { name: "Faiyum", lat: 29.3084, lon: 30.8441, radiusKm: 16 },
  { name: "Minya", lat: 28.1099, lon: 30.7503, radiusKm: 14 },
  { name: "Asyut", lat: 27.1783, lon: 31.1859, radiusKm: 14 },
  { name: "Sohag", lat: 26.559, lon: 31.6956, radiusKm: 14 },
  { name: "Qena", lat: 26.1642, lon: 32.7267, radiusKm: 14 },
  { name: "Damanhur", lat: 31.0341, lon: 30.4682, radiusKm: 12 },
  { name: "Rosetta", lat: 31.3994, lon: 30.4176, radiusKm: 12 },
  { name: "Siwa", lat: 29.2032, lon: 25.5197, radiusKm: 14 },
  { name: "Kharga", lat: 25.4442, lon: 30.5463, radiusKm: 14 },
  { name: "Arish", lat: 31.132, lon: 33.8033, radiusKm: 14 },
];

const EGYPT_REGIONS = [
  { name: "Faiyum", south: 29.05, north: 29.65, west: 30.35, east: 31.05 },
  { name: "Greater Cairo", south: 29.75, north: 30.25, west: 30.9, east: 31.55 },
  { name: "Nile Delta", south: 29.75, north: 31.65, west: 29.35, east: 32.55 },
  { name: "Middle Egypt", south: 27.35, north: 29.75, west: 30.15, east: 32.45 },
  { name: "Upper Egypt", south: 21.8, north: 27.35, west: 30.0, east: 33.2 },
  { name: "Western Desert", south: 21.8, north: 31.6, west: 24.7, east: 29.35 },
  { name: "Sinai", south: 27.5, north: 31.6, west: 32.95, east: 36.5 },
];
const SELECTION_RADIUS = { min: 8, max: 100, default: 45 };

const ZOOM_VISIBLE_LIMITS = {
  5: 20,
  6: 35,
  7: 55,
  8: 81,
  9: 81,
  10: 81,
  11: 81,
  12: 81,
  13: 81,
  14: 81,
};

async function loadJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Impossibile caricare ${path}`);
  return res.json();
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text || "";
  return div.innerHTML;
}

function sortedAttestations() {
  return [...attestations].sort((a, b) =>
    a.god_name.localeCompare(b.god_name, "it")
  );
}

function visibleLimitForZoom(zoom) {
  const z = Math.floor(zoom);
  if (ZOOM_VISIBLE_LIMITS[z] != null) return ZOOM_VISIBLE_LIMITS[z];
  if (z < 6) return ZOOM_VISIBLE_LIMITS[6];
  return 81;
}

function selectionRadiusKm() {
  return Number(document.getElementById("selection-radius-slider").value);
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const toRad = (deg) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function attestationsWithinRadius(centerLat, centerLon, radiusKm) {
  return attestations.filter((att) => {
    if (att.lat == null || att.lon == null) return false;
    return haversineKm(centerLat, centerLon, att.lat, att.lon) <= radiusKm;
  });
}

function markerTooltipHtml(att) {
  return `<span class="map-tooltip-god">${escapeHtml(att.god_name)}</span><span class="map-tooltip-place">${escapeHtml(att.place_label)}</span>`;
}

function updateSelectionRadiusLabel() {
  const km = selectionRadiusKm();
  document.getElementById("selection-radius-label").textContent = `${km} km`;
  document.getElementById("selection-radius-value").textContent = String(km);
}

function ensurePreviewCircle() {
  if (previewCircle) return previewCircle;
  previewCircle = L.circle([0, 0], {
    radius: selectionRadiusKm() * 1000,
    interactive: false,
    stroke: true,
    color: "#d4b76a",
    weight: 2,
    opacity: 0.95,
    dashArray: "6 5",
    fillColor: "#d4b76a",
    fillOpacity: 0.12,
    className: "selection-preview-circle",
  });
  previewCircle.addTo(map);
  return previewCircle;
}

function updatePreviewCircle(latlng) {
  if (!latlng) {
    if (previewCircle && map.hasLayer(previewCircle)) {
      map.removeLayer(previewCircle);
    }
    return;
  }
  const circle = ensurePreviewCircle();
  circle.setLatLng(latlng);
  circle.setRadius(selectionRadiusKm() * 1000);
  if (!map.hasLayer(circle)) circle.addTo(map);
}

function flashPickCircle(latlng, radiusKm) {
  if (pickFlashCircle && map.hasLayer(pickFlashCircle)) {
    map.removeLayer(pickFlashCircle);
  }
  pickFlashCircle = L.circle(latlng, {
    radius: radiusKm * 1000,
    interactive: false,
    stroke: true,
    color: "#8b1e1e",
    weight: 2,
    opacity: 0.85,
    fillColor: "#8b1e1e",
    fillOpacity: 0.1,
    className: "selection-pick-circle",
  }).addTo(map);
  setTimeout(() => {
    if (pickFlashCircle && map.hasLayer(pickFlashCircle)) {
      map.removeLayer(pickFlashCircle);
    }
  }, 450);
}

function godProfile(godId) {
  return godProfiles.gods?.[String(godId)] || null;
}

function godImagePath(godId) {
  const profile = godProfile(godId);
  if (!profile?.image?.file || profile.image.note) return null;
  return `images/gods/${profile.image.file}`;
}

function godImageCredit(godId) {
  const profile = godProfile(godId);
  if (!profile?.image?.wikimedia || profile.image.note) return "";
  return `Wikimedia Commons · ${profile.image.wikimedia}`;
}

function updateGodImagePanel(godId) {
  const titleEl = document.getElementById("god-image-title");
  const bodyEl = document.getElementById("god-image-body");
  const visualEl = document.getElementById("god-image-visual");
  const descEl = document.getElementById("god-image-description");
  const creditEl = document.getElementById("god-image-credit");
  if (!titleEl || !bodyEl || !visualEl || !descEl) return;

  if (godId == null) {
    titleEl.textContent = "Divinità";
    bodyEl.classList.add("is-empty");
    bodyEl.classList.remove("is-text-only");
    visualEl.innerHTML = "";
    descEl.innerHTML =
      '<p class="god-image-placeholder">Clicca un nodo nel grafo per leggere la scheda della divinità.</p>';
    if (creditEl) creditEl.textContent = "";
    return;
  }

  bodyEl.classList.remove("is-empty");
  const node = selectedGodNodes().find((item) => item.god_id === godId);
  const profile = godProfile(godId);
  const name = profile?.name || node?.god_name || "Divinità";
  titleEl.textContent = name;

  const imagePath = godImagePath(godId);
  bodyEl.classList.toggle("is-text-only", !imagePath);
  visualEl.innerHTML = "";

  if (imagePath) {
    visualEl.innerHTML = `<img src="${escapeHtml(imagePath)}" alt="${escapeHtml(name)}" loading="lazy" />`;
    const imgEl = visualEl.querySelector("img");
    if (imgEl) {
      imgEl.onerror = () => {
        bodyEl.classList.add("is-text-only");
        visualEl.innerHTML = "";
        if (creditEl) creditEl.textContent = "";
      };
    }
    if (creditEl) creditEl.textContent = godImageCredit(godId);
  } else if (creditEl) {
    creditEl.textContent = "";
  }

  descEl.innerHTML = "";
  const paragraph = document.createElement("p");
  paragraph.className = "god-image-description-text";
  paragraph.textContent =
    profile?.description ||
    "Scheda descrittiva non ancora disponibile per questa divinità.";
  descEl.appendChild(paragraph);
}

function updateGraphNodeSelection(svgEl) {
  if (!svgEl) return;
  for (const nodeEl of svgEl.querySelectorAll(".graph-node")) {
    const godId = Number(nodeEl.dataset.godId);
    nodeEl.classList.toggle("is-selected", godId === selectedGraphGodId);
  }
}

function selectGraphGod(godId) {
  selectedGraphGodId = godId;
  updateGraphNodeSelection(document.getElementById("syncretism-graph"));
  updateGodImagePanel(godId);
}
const NODE_RADIUS = 9;
const NODE_SELECTION_RING_RADIUS = 17;
const EDGE_STROKE_WIDTH = 2.5;
const GRAPH_ZOOM_MIN = 0.25;
const GRAPH_ZOOM_MAX = 5;
const DETAIL_SPLIT_STORAGE_KEY = "gods-dashboard-graph-panel-ratio";

function selectedAttestations() {
  return collectedOrder
    .map((id) => attestations.find((a) => a.attestation_id === id))
    .filter(Boolean);
}

function selectedGodNodes() {
  const byGod = new Map();
  for (const att of selectedAttestations()) {
    const existing = byGod.get(att.god_id);
    if (existing) {
      existing.count += 1;
    } else {
      byGod.set(att.god_id, {
        god_id: att.god_id,
        god_name: att.god_name,
        count: 1,
      });
    }
  }
  return [...byGod.values()].sort((a, b) =>
    a.god_name.localeCompare(b.god_name, "it")
  );
}

function subgraphForGodIds(godIds) {
  const idSet = new Set(godIds);
  const edges = syncretismEdges.filter(
    (edge) => idSet.has(edge.god_a) && idSet.has(edge.god_b)
  );
  return { edges };
}

function edgeDashArray(lineStyle) {
  if (lineStyle === "dashed") return "14 9";
  if (lineStyle === "dotted") return "0 9";
  return null;
}

function edgeLineClass(lineStyle) {
  return `graph-edge graph-edge-${lineStyle || "solid"}`;
}

function hideEdgeTooltip() {
  const tooltip = document.getElementById("graph-edge-tooltip");
  if (tooltip) tooltip.classList.add("is-hidden");
}

function showEdgeTooltip(edge, clientX, clientY) {
  const tooltip = document.getElementById("graph-edge-tooltip");
  const wrap = document.getElementById("graph-canvas-wrap");
  if (!tooltip || !wrap) return;

  const textEl = tooltip.querySelector(".graph-edge-tooltip-text");
  const sourceEl = tooltip.querySelector(".graph-edge-tooltip-source");
  const label = edge.label || edge.note || "Relazione tra divinità";
  textEl.textContent = label;

  if (edge.source_url && edge.source_label) {
    sourceEl.href = edge.source_url;
    sourceEl.textContent = edge.source_label;
    sourceEl.classList.remove("is-hidden");
  } else {
    sourceEl.removeAttribute("href");
    sourceEl.textContent = "";
    sourceEl.classList.add("is-hidden");
  }

  tooltip.classList.remove("is-hidden");

  const rect = wrap.getBoundingClientRect();
  let left = clientX - rect.left + 12;
  let top = clientY - rect.top + 12;
  const maxLeft = Math.max(8, rect.width - tooltip.offsetWidth - 8);
  const maxTop = Math.max(8, rect.height - tooltip.offsetHeight - 8);
  left = Math.min(Math.max(left, 8), maxLeft);
  top = Math.min(Math.max(top, 8), maxTop);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function bindGraphEdgeEvents(svgEl, edges) {
  svgEl.onmouseleave = () => hideEdgeTooltip();
  svgEl.onmousemove = (event) => {
    if (graphDragState) return;
    const hit = event.target.closest(".graph-edge-hit");
    if (!hit) {
      hideEdgeTooltip();
      return;
    }
    const index = Number(hit.dataset.edgeIndex);
    const edge = edges[index];
    if (edge) showEdgeTooltip(edge, event.clientX, event.clientY);
  };
}

function layoutCanvasSize(nodeCount, viewportW, viewportH) {
  const base = Math.max(viewportW, viewportH, 320);
  const density = Math.max(1, Math.sqrt(nodeCount / 5));
  const side = Math.round(base * density * 1.55);
  return { width: side, height: side };
}

function graphContentBounds(nodes) {
  const padX = 42;
  const padY = 36;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const node of nodes) {
    minX = Math.min(minX, node.x - padX);
    maxX = Math.max(maxX, node.x + padX);
    minY = Math.min(minY, node.y - padY);
    maxY = Math.max(maxY, node.y + NODE_RADIUS + 22);
  }

  if (!Number.isFinite(minX)) {
    return { minX: 0, minY: 0, maxX: 320, maxY: 280, width: 320, height: 280 };
  }

  return {
    minX,
    minY,
    maxX,
    maxY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

function applyGraphViewBox(svgEl, viewport) {
  if (!viewport) return;
  svgEl.setAttribute("viewBox", `${viewport.x} ${viewport.y} ${viewport.w} ${viewport.h}`);
}

function fitGraphViewport(graphState, svgEl, padding = 56) {
  const bounds = graphContentBounds(graphState.layoutNodes);
  const vw = svgEl.clientWidth || 320;
  const vh = svgEl.clientHeight || 280;
  const aspect = vw / Math.max(vh, 1);

  let viewW = bounds.width + padding * 2;
  let viewH = bounds.height + padding * 2;
  if (viewW / viewH > aspect) {
    viewH = viewW / aspect;
  } else {
    viewW = viewH * aspect;
  }

  const cx = (bounds.minX + bounds.maxX) / 2;
  const cy = (bounds.minY + bounds.maxY) / 2;
  graphState.viewport = {
    x: cx - viewW / 2,
    y: cy - viewH / 2,
    w: viewW,
    h: viewH,
  };
  graphState.fitViewport = { ...graphState.viewport };
  applyGraphViewBox(svgEl, graphState.viewport);
}

function syncGraphViewportAspect(graphState, svgEl) {
  if (!graphState.viewport) return;
  const vw = svgEl.clientWidth || 320;
  const vh = svgEl.clientHeight || 280;
  const aspect = vw / Math.max(vh, 1);
  const centerX = graphState.viewport.x + graphState.viewport.w / 2;
  const centerY = graphState.viewport.y + graphState.viewport.h / 2;
  graphState.viewport.h = graphState.viewport.w / aspect;
  graphState.viewport.x = centerX - graphState.viewport.w / 2;
  graphState.viewport.y = centerY - graphState.viewport.h / 2;
  applyGraphViewBox(svgEl, graphState.viewport);
}

function clientToSvg(svgEl, clientX, clientY) {
  const point = svgEl.createSVGPoint();
  point.x = clientX;
  point.y = clientY;
  const matrix = svgEl.getScreenCTM();
  if (!matrix) return { x: clientX, y: clientY };
  const svgPoint = point.matrixTransform(matrix.inverse());
  return { x: svgPoint.x, y: svgPoint.y };
}

function updateGraphGeometry(svgEl, graphState) {
  const nodeById = new Map(graphState.layoutNodes.map((node) => [node.god_id, node]));

  for (const group of svgEl.querySelectorAll(".graph-edge-group")) {
    const index = Number(group.dataset.edgeIndex);
    const edge = graphState.edges[index];
    if (!edge) continue;
    const a = nodeById.get(edge.god_a);
    const b = nodeById.get(edge.god_b);
    if (!a || !b) continue;
    for (const line of group.querySelectorAll("line")) {
      line.setAttribute("x1", String(a.x));
      line.setAttribute("y1", String(a.y));
      line.setAttribute("x2", String(b.x));
      line.setAttribute("y2", String(b.y));
    }
  }

  for (const nodeEl of svgEl.querySelectorAll(".graph-node")) {
    const godId = Number(nodeEl.dataset.godId);
    const node = nodeById.get(godId);
    if (node) {
      nodeEl.setAttribute("transform", `translate(${node.x}, ${node.y})`);
    }
  }
}

function bindGraphInteraction(svgEl, graphState, wrapEl) {
  const worldW = graphState.world?.width || 800;
  const worldH = graphState.world?.height || 800;
  const margin = 36;
  let dragStart = null;

  const clampPoint = (x, y) => ({
    x: Math.max(margin, Math.min(worldW - margin, x)),
    y: Math.max(margin, Math.min(worldH - margin, y)),
  });

  const endInteraction = (event) => {
    if (!graphDragState || event.pointerId !== graphDragState.pointerId) return;

    if (graphDragState.mode === "node") {
      const isClick =
        dragStart &&
        Math.hypot(event.clientX - dragStart.x, event.clientY - dragStart.y) < 6;

      if (isClick && !graphDragState.didMove) {
        selectGraphGod(graphDragState.godId);
      }
      graphDragState.nodeEl?.classList.remove("is-dragging");
      svgEl.classList.remove("is-dragging-node");
    } else if (graphDragState.mode === "pan") {
      svgEl.classList.remove("is-panning");
      wrapEl?.classList.remove("is-panning");
    }

    if (graphDragState.captureEl?.hasPointerCapture(event.pointerId)) {
      graphDragState.captureEl.releasePointerCapture(event.pointerId);
    }
    graphDragState = null;
    dragStart = null;
  };

  svgEl.onpointerdown = (event) => {
    if (event.button !== 0) return;

    const nodeEl = event.target.closest(".graph-node");
    if (nodeEl) {
      const godId = Number(nodeEl.dataset.godId);
      const node = graphState.layoutNodes.find((item) => item.god_id === godId);
      if (!node) return;

      hideEdgeTooltip();
      dragStart = { x: event.clientX, y: event.clientY };
      graphDragState = {
        mode: "node",
        godId,
        nodeEl,
        pointerId: event.pointerId,
        didMove: false,
        captureEl: nodeEl,
      };
      nodeEl.classList.add("is-dragging");
      svgEl.classList.add("is-dragging-node");
      nodeEl.setPointerCapture(event.pointerId);
      event.preventDefault();
      event.stopPropagation();
      return;
    }

    hideEdgeTooltip();
    dragStart = {
      x: event.clientX,
      y: event.clientY,
      viewX: graphState.viewport.x,
      viewY: graphState.viewport.y,
    };
    graphDragState = {
      mode: "pan",
      pointerId: event.pointerId,
      captureEl: svgEl,
    };
    svgEl.classList.add("is-panning");
    wrapEl?.classList.add("is-panning");
    svgEl.setPointerCapture(event.pointerId);
    event.preventDefault();
  };

  svgEl.onpointermove = (event) => {
    if (!graphDragState || event.pointerId !== graphDragState.pointerId) return;

    if (graphDragState.mode === "node") {
      const node = graphState.layoutNodes.find((item) => item.god_id === graphDragState.godId);
      if (!node) return;

      if (dragStart && Math.hypot(event.clientX - dragStart.x, event.clientY - dragStart.y) >= 6) {
        graphDragState.didMove = true;
      }

      const point = clientToSvg(svgEl, event.clientX, event.clientY);
      const clamped = clampPoint(point.x, point.y);
      node.x = clamped.x;
      node.y = clamped.y;
      updateGraphGeometry(svgEl, graphState);
      return;
    }

    if (graphDragState.mode === "pan" && dragStart) {
      const scale = graphState.viewport.w / Math.max(svgEl.clientWidth, 1);
      const dx = (event.clientX - dragStart.x) * scale;
      const dy = (event.clientY - dragStart.y) * scale;
      graphState.viewport.x = dragStart.viewX - dx;
      graphState.viewport.y = dragStart.viewY - dy;
      applyGraphViewBox(svgEl, graphState.viewport);
    }
  };

  svgEl.onpointerup = endInteraction;
  svgEl.onpointercancel = endInteraction;

  if (wrapEl) {
    wrapEl.onwheel = (event) => {
      if (!graphState.viewport) return;
      event.preventDefault();

      const factor = event.deltaY > 0 ? 1.12 : 0.88;
      const fitW = graphState.fitViewport?.w || graphState.viewport.w;
      const minW = fitW * GRAPH_ZOOM_MIN;
      const maxW = fitW * GRAPH_ZOOM_MAX;

      const cursor = clientToSvg(svgEl, event.clientX, event.clientY);
      const vb = graphState.viewport;
      const newW = Math.min(maxW, Math.max(minW, vb.w * factor));
      const newH = newW * (vb.h / vb.w);
      const rx = (cursor.x - vb.x) / vb.w;
      const ry = (cursor.y - vb.y) / vb.h;

      graphState.viewport = {
        x: cursor.x - rx * newW,
        y: cursor.y - ry * newH,
        w: newW,
        h: newH,
      };
      applyGraphViewBox(svgEl, graphState.viewport);
    };
  }
}

function segmentsCross(ax, ay, bx, by, cx, cy, dx, dy) {
  function cross(px, py, qx, qy, rx, ry) {
    return (qy - py) * (rx - qx) - (qx - px) * (ry - qy);
  }
  const d1 = cross(cx, cy, dx, dy, ax, ay);
  const d2 = cross(cx, cy, dx, dy, bx, by);
  const d3 = cross(ax, ay, bx, by, cx, cy);
  const d4 = cross(ax, ay, bx, by, dx, dy);
  return d1 * d2 < 0 && d3 * d4 < 0;
}

function countEdgeCrossings(positions, edges) {
  const byId = new Map(positions.map((node) => [node.god_id, node]));
  const lines = edges
    .map((edge) => {
      const a = byId.get(edge.god_a);
      const b = byId.get(edge.god_b);
      return a && b ? { edge, a, b } : null;
    })
    .filter(Boolean);

  let crossings = 0;
  for (let i = 0; i < lines.length; i += 1) {
    for (let j = i + 1; j < lines.length; j += 1) {
      if (
        lines[i].edge.god_a === lines[j].edge.god_a ||
        lines[i].edge.god_a === lines[j].edge.god_b ||
        lines[i].edge.god_b === lines[j].edge.god_a ||
        lines[i].edge.god_b === lines[j].edge.god_b
      ) {
        continue;
      }
      const a = lines[i].a;
      const b = lines[i].b;
      const c = lines[j].a;
      const d = lines[j].b;
      if (segmentsCross(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y)) crossings += 1;
    }
  }
  return crossings;
}

function clonePositions(nodes) {
  return nodes.map((node) => ({ ...node }));
}

function applyPositions(nodes, positions) {
  const byId = new Map(positions.map((node) => [node.god_id, node]));
  for (const node of nodes) {
    const next = byId.get(node.god_id);
    if (next) {
      node.x = next.x;
      node.y = next.y;
    }
  }
}

function reduceEdgeCrossings(nodes, edges, width, height) {
  const centerX = width / 2;
  const centerY = height / 2;
  const margin = 28;
  const clamp = (x, y) => ({
    x: Math.max(margin, Math.min(width - margin, x)),
    y: Math.max(margin, Math.min(height - margin, y)),
  });

  const degree = new Map(nodes.map((node) => [node.god_id, 0]));
  for (const edge of edges) {
    degree.set(edge.god_a, (degree.get(edge.god_a) || 0) + 1);
    degree.set(edge.god_b, (degree.get(edge.god_b) || 0) + 1);
  }

  let best = clonePositions(nodes);
  let bestCount = countEdgeCrossings(best, edges);

  for (let pass = 0; pass < 4; pass += 1) {
    let improved = false;
    const ordered = [...best].sort(
      (a, b) => (degree.get(a.god_id) || 0) - (degree.get(b.god_id) || 0)
    );

    for (const node of ordered) {
      const mirrors = [
        (x, y) => clamp(centerX + (centerX - x), y),
        (x, y) => clamp(x, centerY + (centerY - y)),
        (x, y) => clamp(centerX + (centerX - x), centerY + (centerY - y)),
      ];
      for (const mirror of mirrors) {
        const trial = best.map((item) => {
          if (item.god_id !== node.god_id) return { ...item };
          const point = mirror(item.x, item.y);
          return { ...item, x: point.x, y: point.y };
        });
        const count = countEdgeCrossings(trial, edges);
        if (count < bestCount) {
          best = trial;
          bestCount = count;
          improved = true;
        }
      }
    }

    for (let i = 0; i < best.length; i += 1) {
      for (let j = i + 1; j < best.length; j += 1) {
        const trial = best.map((item) => ({ ...item }));
        const tmpX = trial[i].x;
        const tmpY = trial[i].y;
        trial[i].x = trial[j].x;
        trial[i].y = trial[j].y;
        trial[j].x = tmpX;
        trial[j].y = tmpY;
        const count = countEdgeCrossings(trial, edges);
        if (count < bestCount) {
          best = trial;
          bestCount = count;
          improved = true;
        }
      }
    }

    if (!improved || bestCount === 0) break;
  }

  applyPositions(nodes, best);
}

function minNodeDistance(nodeCount) {
  return NODE_RADIUS * 2 + Math.max(22, 34 - nodeCount * 0.35);
}

function separateOverlappingNodes(nodes, width, height, nodeCount) {
  const minDist = minNodeDistance(nodeCount);
  const margin = 36;

  for (let pass = 0; pass < 48; pass += 1) {
    let moved = false;
    for (let i = 0; i < nodes.length; i += 1) {
      for (let j = i + 1; j < nodes.length; j += 1) {
        const a = nodes[i];
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dist = Math.hypot(dx, dy);
        if (dist >= minDist) continue;

        if (dist < 0.01) {
          const angle = ((i - j) * 2.1) % (Math.PI * 2);
          dx = Math.cos(angle) * 0.01;
          dy = Math.sin(angle) * 0.01;
          dist = 0.01;
        }

        const push = ((minDist - dist) / dist) * 0.5;
        const fx = dx * push;
        const fy = dy * push;
        a.x -= fx;
        a.y -= fy;
        b.x += fx;
        b.y += fy;
        moved = true;
      }
    }

    for (const node of nodes) {
      node.x = Math.max(margin, Math.min(width - margin, node.x));
      node.y = Math.max(margin, Math.min(height - margin, node.y));
    }

    if (!moved) break;
  }
}

function runForceLayout(nodes, edges, width, height) {
  const centerX = width / 2;
  const centerY = height / 2;
  const nodeById = new Map(nodes.map((n) => [n.god_id, n]));
  const nodeCount = nodes.length;

  for (let i = 0; i < nodes.length; i += 1) {
    const angle = (i / Math.max(nodes.length, 1)) * Math.PI * 2;
    const spread = Math.min(0.42, 0.22 + nodes.length * 0.012);
    const radius = Math.min(width, height) * spread;
    nodes[i].x = centerX + Math.cos(angle) * radius;
    nodes[i].y = centerY + Math.sin(angle) * radius;
    nodes[i].vx = 0;
    nodes[i].vy = 0;
  }

  const repulseBase =
    nodeCount > 20 ? 14000 : nodeCount > 12 ? 11000 : nodeCount > 8 ? 9000 : 7000;

  const iterations = 160 + nodeCount * 12;
  for (let step = 0; step < iterations; step += 1) {
    const cooling = 1 - step / iterations;

    for (let i = 0; i < nodes.length; i += 1) {
      for (let j = i + 1; j < nodes.length; j += 1) {
        const a = nodes[i];
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dist = Math.hypot(dx, dy);
        if (dist < 0.01) {
          dx = (Math.random() - 0.5) * 0.01;
          dy = (Math.random() - 0.5) * 0.01;
          dist = 0.01;
        }
        const repulse = (repulseBase * cooling) / (dist * dist);
        const fx = (dx / dist) * repulse;
        const fy = (dy / dist) * repulse;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    for (const edge of edges) {
      const a = nodeById.get(edge.god_a);
      const b = nodeById.get(edge.god_b);
      if (!a || !b) continue;
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let dist = Math.hypot(dx, dy);
      if (dist < 0.01) dist = 0.01;
      const ideal = 72 + (1 - edge.strength) * 48 + nodeCount * 1.8;
      const pull = (dist - ideal) * (0.04 + edge.strength * 0.035) * cooling;
      const fx = (dx / dist) * pull;
      const fy = (dy / dist) * pull;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    const margin = 36;
    for (const node of nodes) {
      node.vx += (centerX - node.x) * 0.0018;
      node.vy += (centerY - node.y) * 0.0018;
      node.vx *= 0.84;
      node.vy *= 0.84;
      node.x += node.vx;
      node.y += node.vy;
      node.x = Math.max(margin, Math.min(width - margin, node.x));
      node.y = Math.max(margin, Math.min(height - margin, node.y));
    }
  }
  reduceEdgeCrossings(nodes, edges, width, height);
  separateOverlappingNodes(nodes, width, height, nodeCount);
}

function renderSyncretismGraph(svgEl, graphState, resetLayout = false) {
  const { nodes, edges } = graphState;
  const viewportW = svgEl.clientWidth || 320;
  const viewportH = svgEl.clientHeight || 280;
  const world = layoutCanvasSize(nodes.length, viewportW, viewportH);
  graphState.world = world;

  if (resetLayout || !graphState.layoutNodes) {
    graphState.layoutNodes = nodes.map((node) => ({ ...node }));
    runForceLayout(graphState.layoutNodes, edges, world.width, world.height);
    fitGraphViewport(graphState, svgEl);
  } else if (graphState.viewport) {
    applyGraphViewBox(svgEl, graphState.viewport);
  }

  const layoutNodes = graphState.layoutNodes;
  const nodeById = new Map(layoutNodes.map((n) => [n.god_id, n]));
  const edgeLines = edges
    .map((edge, index) => {
      const a = nodeById.get(edge.god_a);
      const b = nodeById.get(edge.god_b);
      if (!a || !b) return "";
      const dash = edgeDashArray(edge.line_style);
      const dashAttr = dash ? ` stroke-dasharray="${dash}"` : "";
      const className = edgeLineClass(edge.line_style);
      return `<g class="graph-edge-group" data-edge-index="${index}">
        <line class="graph-edge-hit" data-edge-index="${index}"
          x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" />
        <line class="${className}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"
          stroke-width="${EDGE_STROKE_WIDTH}"${dashAttr} pointer-events="none" />
      </g>`;
    })
    .join("");

  const nodeMarkup = layoutNodes
    .map((node) => {
      const label = escapeHtml(node.god_name);
      const selected = node.god_id === selectedGraphGodId ? " is-selected" : "";
      return `<g class="graph-node${selected}" data-god-id="${node.god_id}" transform="translate(${node.x}, ${node.y})">
        <title>${label}</title>
        <circle class="graph-node-selection-ring" r="${NODE_SELECTION_RING_RADIUS}" />
        <circle class="graph-node-circle" r="${NODE_RADIUS}" />
        <text class="graph-node-label" y="${NODE_RADIUS + 12}">${label}</text>
        <circle class="graph-node-hit" r="18" />
      </g>`;
    })
    .join("");

  const wrapEl = document.getElementById("graph-canvas-wrap");
  svgEl.innerHTML = `<rect class="graph-bg" x="0" y="0" width="${world.width}" height="${world.height}" />
    <g class="graph-content">${edgeLines}${nodeMarkup}</g>`;
  bindGraphEdgeEvents(svgEl, edges);
  bindGraphInteraction(svgEl, graphState, wrapEl);
}

function renderCollectionPanel() {
  const panel = document.getElementById("detail-panel");
  const godNodes = selectedGodNodes();

  if (!godNodes.length) {
    panel.innerHTML = `
      <div class="detail-empty">
        <p class="detail-empty-title">Grafo di sincretismo</p>
        <p class="detail-empty-text">Regola l'area con lo slider e clicca sulla mappa: i dei attestati nel cerchio compaiono come nodi, collegati da archi di affinità nota.</p>
      </div>`;
    return;
  }

  const godIds = godNodes.map((n) => n.god_id);
  const { edges } = subgraphForGodIds(godIds);
  const connectedIds = new Set(edges.flatMap((e) => [e.god_a, e.god_b]));
  const isolatedCount = godNodes.filter((n) => !connectedIds.has(n.god_id)).length;

  const denseHint =
    godNodes.length > 12 ? " · trascina lo sfondo o usa la rotella per esplorare" : "";

  panel.innerHTML = `
    <div class="detail-split">
      <div class="graph-panel">
        <div class="graph-header">
          <div>
            <p class="detail-eyebrow">Sincretismo nell'area</p>
            <h2 class="graph-title">${godNodes.length} ${godNodes.length === 1 ? "dio" : "dei"}</h2>
            <p class="graph-meta">${edges.length} ${edges.length === 1 ? "legame" : "legami"} noti${isolatedCount > 0 ? ` · ${isolatedCount} isolati` : ""}${denseHint}</p>
          </div>
          <button type="button" class="collection-clear" id="clear-collection">Svuota</button>
        </div>
        <div class="graph-canvas-wrap" id="graph-canvas-wrap">
          <svg class="graph-canvas" id="syncretism-graph" role="img"
            aria-label="Grafo di sincretismo tra ${godNodes.length} divinità"></svg>
          <div id="graph-edge-tooltip" class="graph-edge-tooltip is-hidden" aria-live="polite">
            <p class="graph-edge-tooltip-text"></p>
            <a class="graph-edge-tooltip-source" href="#" target="_blank" rel="noopener noreferrer"></a>
          </div>
        </div>
        <div class="graph-legend" aria-label="Legenda archi">
          <span class="graph-legend-item"><span class="graph-legend-line solid"></span>Sincretismo</span>
          <span class="graph-legend-item"><span class="graph-legend-line dashed"></span>Affinità</span>
          <span class="graph-legend-item"><span class="graph-legend-line dotted"></span>Egizio ↔ greco-romano</span>
          <span class="graph-legend-hint">Trascina lo sfondo per navigare · rotella per zoom · nodo per selezionare</span>
        </div>
      </div>
      <div
        class="detail-split-resizer"
        id="detail-split-resizer"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Ridimensiona pannelli grafo e immagine"
        tabindex="0"
      ></div>
      <section class="god-image-panel" aria-label="Scheda della divinità selezionata">
        <div class="god-image-header">
          <h3 class="god-image-title" id="god-image-title">Divinità</h3>
          <p class="god-image-hint">Selezione dal grafo</p>
        </div>
        <div class="god-image-body is-empty" id="god-image-body">
          <div class="god-image-visual" id="god-image-visual" aria-hidden="true"></div>
          <div class="god-image-split" id="god-image-split" aria-hidden="true"></div>
          <div class="god-image-description" id="god-image-description">
            <p class="god-image-placeholder">Clicca un nodo nel grafo per leggere la scheda della divinità.</p>
          </div>
        </div>
        <p class="god-image-credit" id="god-image-credit"></p>
      </section>
    </div>`;

  document.getElementById("clear-collection").addEventListener("click", clearCollection);
  setupDetailSplitResizer();

  const svgEl = document.getElementById("syncretism-graph");
  const graphState = { nodes: godNodes, edges, layoutNodes: null, viewport: null, world: null };
  svgEl._graphState = graphState;
  const draw = (resetLayout = false) => renderSyncretismGraph(svgEl, graphState, resetLayout);
  draw();

  const godIdSet = new Set(godNodes.map((n) => n.god_id));
  if (selectedGraphGodId != null && !godIdSet.has(selectedGraphGodId)) {
    selectedGraphGodId = null;
  }
  updateGodImagePanel(selectedGraphGodId);

  if (typeof ResizeObserver !== "undefined") {
    const wrap = document.getElementById("graph-canvas-wrap");
    const observer = new ResizeObserver(() => {
      if (!graphState.layoutNodes) return;
      syncGraphViewportAspect(graphState, svgEl);
    });
    observer.observe(wrap);
    wrap._graphObserver = observer;
    wrap._graphState = graphState;
  }
}

function clearCollection() {
  collectedIds.clear();
  collectedOrder = [];
  selectedGraphGodId = null;
  graphDragState = null;
  hideEdgeTooltip();
  renderCollectionPanel();
  updateMarkerStates();
}

function setCollection(items) {
  collectedIds = new Set(items.map((att) => att.attestation_id));
  collectedOrder = items.map((att) => att.attestation_id);
  renderCollectionPanel();
  updateMarkerStates();
}

function collectAt(latlng) {
  const radiusKm = selectionRadiusKm();
  const picked = attestationsWithinRadius(latlng.lat, latlng.lng, radiusKm);
  flashPickCircle(latlng, radiusKm);
  setCollection(picked);
}

function updateMarkerStates() {
  for (const { marker, attestation } of markers) {
    const el = marker.getElement()?.querySelector(".god-marker");
    if (el) {
      el.classList.toggle("collected", collectedIds.has(attestation.attestation_id));
    }
  }
}

function updateMarkerVisibility() {
  const visible = sortedAttestations();
  const limit = visibleLimitForZoom(map.getZoom());
  const allowedIds = new Set(visible.slice(0, limit).map((a) => a.attestation_id));
  for (const id of collectedIds) allowedIds.add(id);

  let shown = 0;
  for (const { marker, attestation } of markers) {
    const show = allowedIds.has(attestation.attestation_id);
    if (show) shown += 1;
    if (show) {
      if (!map.hasLayer(marker)) marker.addTo(map);
    } else if (map.hasLayer(marker)) {
      map.removeLayer(marker);
    }
  }
  updateMarkerStates();

  const godsCount = new Set(visible.map((a) => a.god_id)).size;
  const capped = shown < visible.length;
  const collectedHint =
    collectedIds.size > 0 ? ` · ${collectedIds.size} raccolte` : "";
  document.getElementById("visible-count").textContent = capped
    ? `${shown} di ${visible.length} attestazioni · ${godsCount} dei · zoom per tutte${collectedHint}`
    : `${visible.length} attestazioni · ${godsCount} dei${collectedHint}`;
}

function nearestMajorCity(lat, lon) {
  let best = null;
  let bestDist = Infinity;
  for (const city of EGYPT_MAJOR_CITIES) {
    const dist = haversineKm(lat, lon, city.lat, city.lon);
    if (dist <= city.radiusKm && dist < bestDist) {
      best = city;
      bestDist = dist;
    }
  }
  return best;
}

function regionAt(lat, lon) {
  for (const region of EGYPT_REGIONS) {
    if (
      lat >= region.south &&
      lat <= region.north &&
      lon >= region.west &&
      lon <= region.east
    ) {
      return region.name;
    }
  }
  return null;
}

function describeMapLocation(lat, lon) {
  const city = nearestMajorCity(lat, lon);
  const region = regionAt(lat, lon);
  if (city && region && city.name !== region) return `${city.name} · ${region}`;
  if (city) return city.name;
  if (region) return region;
  return "Egypt";
}

function setupMapHoverLegend() {
  const hoverEl = document.getElementById("map-hover-place");
  if (!hoverEl) return;

  const defaultText = "Passa il mouse sulla mappa";
  hoverEl.textContent = defaultText;

  map.on("mousemove", (event) => {
    hoverEl.textContent = describeMapLocation(event.latlng.lat, event.latlng.lng);
  });

  map.getContainer().addEventListener("mouseleave", () => {
    hoverEl.textContent = defaultText;
  });
}

function setupBaseMap() {
  L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Physical_Map/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 8,
      minZoom: 5,
      attribution:
        'Relief &copy; <a href="https://www.esri.com/">Esri</a> · NASA, USGS',
    }
  ).addTo(map);

  const legendEl = document.getElementById("map-legend");
  if (legendEl) {
    legendEl.innerHTML = `
      <div class="legend-item"><span class="legend-dot"></span>Attestazione TM</div>
      <div class="legend-item"><span class="legend-ring"></span>Cursore di selezione</div>
      <div class="legend-hover" id="map-hover-place">Passa il mouse sulla mappa</div>`;
  }

  setupMapHoverLegend();
}

function setupDetailSplitResizer() {
  const resizer = document.getElementById("detail-split-resizer");
  const split = document.querySelector(".detail-split");
  if (!resizer || !split) return;

  const MIN_RATIO = 0.28;
  const MAX_RATIO = 0.82;

  const readRatio = () => {
    const value = getComputedStyle(document.documentElement).getPropertyValue("--detail-graph-ratio");
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) ? parsed : 0.52;
  };

  const applyRatio = (ratio) => {
    const clamped = Math.min(MAX_RATIO, Math.max(MIN_RATIO, ratio));
    document.documentElement.style.setProperty("--detail-graph-ratio", String(clamped));
    resizer.setAttribute("aria-valuenow", String(Math.round(clamped * 100)));
    return clamped;
  };

  const stored = localStorage.getItem(DETAIL_SPLIT_STORAGE_KEY);
  if (stored) applyRatio(Number(stored));

  const resizeFromPointer = (clientY) => {
    const rect = split.getBoundingClientRect();
    const ratio = (clientY - rect.top) / Math.max(rect.height, 1);
    applyRatio(ratio);
  };

  resizer.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    resizer.classList.add("is-dragging");
    document.body.classList.add("is-resizing-detail-split");
    resizer.setPointerCapture(event.pointerId);
    event.preventDefault();
  });

  resizer.addEventListener("pointermove", (event) => {
    if (!resizer.classList.contains("is-dragging")) return;
    resizeFromPointer(event.clientY);
  });

  const endResize = (event) => {
    if (!resizer.classList.contains("is-dragging")) return;
    resizer.classList.remove("is-dragging");
    document.body.classList.remove("is-resizing-detail-split");
    if (resizer.hasPointerCapture(event.pointerId)) {
      resizer.releasePointerCapture(event.pointerId);
    }
    localStorage.setItem(DETAIL_SPLIT_STORAGE_KEY, String(readRatio()));
    const wrap = document.getElementById("graph-canvas-wrap");
    const svgEl = document.getElementById("syncretism-graph");
    if (wrap?._graphState && svgEl) {
      syncGraphViewportAspect(wrap._graphState, svgEl);
    }
  };

  resizer.addEventListener("pointerup", endResize);
  resizer.addEventListener("pointercancel", endResize);

  resizer.addEventListener("keydown", (event) => {
    if (event.key === "ArrowUp") {
      applyRatio(readRatio() - 0.04);
      localStorage.setItem(DETAIL_SPLIT_STORAGE_KEY, String(readRatio()));
      event.preventDefault();
    } else if (event.key === "ArrowDown") {
      applyRatio(readRatio() + 0.04);
      localStorage.setItem(DETAIL_SPLIT_STORAGE_KEY, String(readRatio()));
      event.preventDefault();
    }
  });
}

function setupPanelResizer() {
  const resizer = document.getElementById("panel-resizer");
  const dashboard = document.querySelector(".dashboard");
  if (!resizer || !dashboard) return;

  const MIN_WIDTH = 260;
  const MAX_WIDTH = 640;
  const STORAGE_KEY = "gods-dashboard-detail-width";

  const applyWidth = (width) => {
    const clamped = Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, width));
    document.documentElement.style.setProperty("--detail-width", `${clamped}px`);
    resizer.setAttribute("aria-valuenow", String(clamped));
    return clamped;
  };

  const readWidth = () => {
    const value = getComputedStyle(document.documentElement).getPropertyValue("--detail-width");
    return Number.parseInt(value, 10) || 380;
  };

  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored) applyWidth(Number(stored));

  const refreshMap = () => {
    if (map) map.invalidateSize();
  };

  const resizeFromPointer = (clientX) => {
    const rect = dashboard.getBoundingClientRect();
    applyWidth(rect.right - clientX);
    refreshMap();
  };

  resizer.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    resizer.classList.add("is-dragging");
    document.body.classList.add("is-resizing-panels");
    resizer.setPointerCapture(event.pointerId);
    event.preventDefault();
  });

  resizer.addEventListener("pointermove", (event) => {
    if (!resizer.classList.contains("is-dragging")) return;
    resizeFromPointer(event.clientX);
  });

  const endResize = (event) => {
    if (!resizer.classList.contains("is-dragging")) return;
    resizer.classList.remove("is-dragging");
    document.body.classList.remove("is-resizing-panels");
    if (resizer.hasPointerCapture(event.pointerId)) {
      resizer.releasePointerCapture(event.pointerId);
    }
    localStorage.setItem(STORAGE_KEY, String(readWidth()));
    refreshMap();
  };

  resizer.addEventListener("pointerup", endResize);
  resizer.addEventListener("pointercancel", endResize);

  resizer.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") {
      applyWidth(readWidth() + 16);
      localStorage.setItem(STORAGE_KEY, String(readWidth()));
      refreshMap();
      event.preventDefault();
    } else if (event.key === "ArrowRight") {
      applyWidth(readWidth() - 16);
      localStorage.setItem(STORAGE_KEY, String(readWidth()));
      refreshMap();
      event.preventDefault();
    }
  });
}

function setupSelectionControls() {
  const slider = document.getElementById("selection-radius-slider");
  slider.min = String(SELECTION_RADIUS.min);
  slider.max = String(SELECTION_RADIUS.max);
  slider.value = String(SELECTION_RADIUS.default);
  updateSelectionRadiusLabel();

  slider.addEventListener("input", () => {
    updateSelectionRadiusLabel();
    slider.setAttribute("aria-valuenow", slider.value);
    slider.setAttribute("aria-valuetext", `${slider.value} chilometri`);
    if (previewCircle) {
      previewCircle.setRadius(selectionRadiusKm() * 1000);
    }
  });

  map.getContainer().classList.add("map-select-mode");
  map.getContainer().addEventListener("mouseleave", () => updatePreviewCircle(null));

  map.on("mousemove", (e) => updatePreviewCircle(e.latlng));
  map.on("click", (e) => collectAt(e.latlng));
  map.on("zoomend", () => {
    if (previewCircle) {
      previewCircle.setRadius(selectionRadiusKm() * 1000);
    }
  });
}

async function init() {
  const [attData, syncData, profileData] = await Promise.all([
    loadJson("data/attestations.json"),
    loadJson("data/syncretism_edges.json"),
    loadJson("data/god_profiles.json").catch(() => ({ gods: {} })),
  ]);
  attestations = attData.attestations || [];
  syncretismEdges = syncData.edges || [];
  godProfiles = profileData || { gods: {} };
  const bounds = EGYPT_BOUNDS;

  map = L.map("map", {
    zoomControl: true,
    attributionControl: true,
    minZoom: 5,
    maxZoom: 8,
    maxBounds: [
      [bounds.south - 0.4, bounds.west - 0.8],
      [bounds.north + 0.4, bounds.east + 0.8],
    ],
  }).setView([27.0, 31.0], 7);

  map.zoomControl.setPosition("bottomright");
  map.attributionControl.setPosition("bottomleft");
  setupBaseMap();
  setupPanelResizer();
  setupSelectionControls();

  for (const att of attestations) {
    if (att.lat == null || att.lon == null) continue;
    const icon = L.divIcon({
      className: "",
      html: '<div class="god-marker" role="presentation"></div>',
      iconSize: [10, 10],
      iconAnchor: [5, 5],
    });
    const marker = L.marker([att.lat, att.lon], {
      icon,
      interactive: false,
    });
    marker.bindTooltip(markerTooltipHtml(att), {
      direction: "top",
      offset: [0, -8],
      opacity: 1,
      className: "map-tooltip",
      sticky: true,
    });
    markers.push({ marker, attestation: att });
  }

  map.on("zoomend", updateMarkerVisibility);
  renderCollectionPanel();
  updateMarkerVisibility();
  setTimeout(() => map.invalidateSize(), 100);
}

init().catch((err) => {
  console.error(err);
  document.getElementById("visible-count").textContent = `Errore: ${err.message}`;
});
