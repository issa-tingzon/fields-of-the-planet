import * as duckdb from "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.28.0/+esm";
import maplibregl from "https://cdn.jsdelivr.net/npm/maplibre-gl@5/+esm";
import { fromArrayBuffer } from "https://cdn.jsdelivr.net/npm/geotiff@3/+esm";
import proj4 from "https://cdn.jsdelivr.net/npm/proj4@2/+esm";

const BASE = "https://data.source.coop/tge-labs/ftp/";
const ZOOM_OUTLINE = 5; // below this: heatmap only. at/above: patch outlines visible.
const ZOOM_DETAIL = 12; // at/above this: imagery auto-loads for every patch in view.
const MAX_AUTO_TILES = 60;

const statusEl = document.getElementById("ex-status");
function setStatus(text) {
  statusEl.textContent = text;
  statusEl.style.display = text ? "block" : "none";
}

// ---------- DuckDB-WASM ----------
async function initDuckDB() {
  const bundles = duckdb.getJsDelivrBundles();
  const bundle = await duckdb.selectBundle(bundles);
  const workerUrl = URL.createObjectURL(
    new Blob([`importScripts("${bundle.mainWorker}");`], { type: "text/javascript" }),
  );
  const worker = new Worker(workerUrl);
  const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), worker);
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  URL.revokeObjectURL(workerUrl);
  const conn = await db.connect();
  const buf = new Uint8Array(await (await fetch(BASE + "index.parquet")).arrayBuffer());
  await db.registerFileBuffer("index.parquet", buf);
  await conn.query(`CREATE VIEW idx AS SELECT * FROM read_parquet('index.parquet')`);
  return { db, conn };
}

function rowsOf(result) {
  return result.toArray().map((r) => r.toJSON());
}

// ---------- UTM reprojection (per-corner, not bbox envelope) ----------
function utmProjFromEpsg(crs) {
  const zone = parseInt(crs.replace("EPSG:", ""), 10);
  const isSouth = zone >= 32700;
  const zoneNum = isSouth ? zone - 32700 : zone - 32600;
  return `+proj=utm +zone=${zoneNum}${isSouth ? " +south" : ""} +datum=WGS84 +units=m +no_defs`;
}

function reprojectCorners(bbox, crs) {
  const [xmin, ymin, xmax, ymax] = bbox;
  const def = utmProjFromEpsg(crs);
  const toWgs84 = (x, y) => proj4(def, "EPSG:4326", [x, y]);
  return [toWgs84(xmin, ymax), toWgs84(xmax, ymax), toWgs84(xmax, ymin), toWgs84(xmin, ymin)];
}

// ---------- WKB polygon parsing (no spatial extension needed) ----------
function parseWKBPolygons(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 0;
  function readRing() {
    const n = dv.getUint32(off, true);
    off += 4;
    const pts = new Array(n);
    for (let i = 0; i < n; i++) {
      pts[i] = [dv.getFloat64(off, true), dv.getFloat64(off + 8, true)];
      off += 16;
    }
    return pts;
  }
  function readPolygon() {
    off += 5; // byte order + type
    const nRings = dv.getUint32(off, true);
    off += 4;
    const rings = [];
    for (let i = 0; i < nRings; i++) rings.push(readRing());
    return rings;
  }
  const type = dv.getUint32(1, true);
  if (type === 3) return readPolygon();
  if (type === 6) {
    off = 5;
    const nPolys = dv.getUint32(off, true);
    off += 4;
    let rings = [];
    for (let i = 0; i < nPolys; i++) rings = rings.concat(readPolygon());
    return rings;
  }
  return [];
}

// ---------- Map ----------
const map = new maplibregl.Map({
  style: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  container: "explore-map",
  center: [12, 38],
  zoom: 2.2,
  projection: { type: "globe" },
  attributionControl: false,
});
map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
map.addControl(new maplibregl.AttributionControl({ compact: true }));

let conn = null;
let duckdbInstance = null;
let selectedCountry = null;

// season/composite/polygon toggles are global and apply to every loaded tile
const view = { season: "a", composite: "true", showPolygons: true };
const tiles = new Map(); // patch_id -> { row, rasters:{a,b}, polyRings, removed, ready }

map.on("load", async () => {
  map.setProjection({ type: "globe" });
  map.addSource("patch-points", { type: "geojson", data: emptyFC() });
  map.addLayer({
    id: "patches-heat",
    type: "heatmap",
    source: "patch-points",
    maxzoom: ZOOM_OUTLINE + 1,
    paint: {
      "heatmap-weight": 1,
      "heatmap-intensity": ["interpolate", ["linear"], ["zoom"], 0, 1, ZOOM_OUTLINE, 3],
      "heatmap-radius": ["interpolate", ["linear"], ["zoom"], 0, 6, ZOOM_OUTLINE, 20],
      "heatmap-opacity": ["interpolate", ["linear"], ["zoom"], ZOOM_OUTLINE - 1, 0.85, ZOOM_OUTLINE + 1, 0],
      "heatmap-color": [
        "interpolate", ["linear"], ["heatmap-density"],
        0, "rgba(0,71,71,0)",
        0.2, "rgba(0,71,71,0.35)",
        0.5, "rgba(224,122,47,0.65)",
        1, "rgba(199,70,51,0.95)",
      ],
    },
  });

  map.addSource("patches", { type: "geojson", data: emptyFC() });
  map.addLayer({
    id: "patches-fill",
    type: "fill",
    source: "patches",
    minzoom: ZOOM_OUTLINE - 1,
    paint: { "fill-color": "#004747", "fill-opacity": ["interpolate", ["linear"], ["zoom"], ZOOM_OUTLINE - 1, 0.1, 9, 0.18, ZOOM_DETAIL, 0.02] },
  });
  map.addLayer({
    id: "patches-line",
    type: "line",
    source: "patches",
    minzoom: ZOOM_OUTLINE - 1,
    paint: { "line-color": "#004747", "line-width": 1, "line-opacity": 0.5 },
  });
  map.on("click", "patches-fill", (e) => {
    const row = e.features[0].properties;
    setCaption(row);
    const center = [(row.xmin + row.xmax) / 2, (row.ymin + row.ymax) / 2];
    map.flyTo({ center, zoom: Math.max(map.getZoom(), ZOOM_DETAIL + 1) });
  });
  map.on("mouseenter", "patches-fill", () => (map.getCanvas().style.cursor = "pointer"));
  map.on("mouseleave", "patches-fill", () => (map.getCanvas().style.cursor = ""));
  map.on("moveend", onMoveEnd);

  try {
    setStatus("loading dataset index…");
    ({ db: duckdbInstance, conn } = await initDuckDB());
    await buildCountrySelect();
    await buildHeatmapPoints();
    await onMoveEnd();
    setStatus("");
  } catch (err) {
    console.error(err);
    setStatus(`error: ${err.message}`);
  }
});

function emptyFC() {
  return { type: "FeatureCollection", features: [] };
}

async function buildHeatmapPoints() {
  const rows = rowsOf(
    await conn.query(`SELECT (bounds_4326[1] + bounds_4326[3]) / 2 AS lon, (bounds_4326[2] + bounds_4326[4]) / 2 AS lat FROM idx`),
  );
  const features = rows.map((r) => ({ type: "Feature", properties: {}, geometry: { type: "Point", coordinates: [r.lon, r.lat] } }));
  map.getSource("patch-points").setData({ type: "FeatureCollection", features });
}

async function queryViewportRows() {
  const b = map.getBounds();
  const countryClause = selectedCountry ? `AND country = '${selectedCountry.replace(/'/g, "''")}'` : "";
  return rowsOf(
    await conn.query(`
      SELECT patch_id, country, crs,
        bounds_4326[1] AS xmin, bounds_4326[2] AS ymin, bounds_4326[3] AS xmax, bounds_4326[4] AS ymax,
        image_a_path, image_b_path,
        round(cloud_cover_a * 100, 1) AS cloud_a, round(cloud_cover_b * 100, 1) AS cloud_b,
        usable_pair,
        strftime(scene_date_a::TIMESTAMP, '%Y-%m-%d') AS date_a, strftime(scene_date_b::TIMESTAMP, '%Y-%m-%d') AS date_b
      FROM idx
      WHERE bounds_4326[3] >= ${b.getWest()} AND bounds_4326[1] <= ${b.getEast()}
        AND bounds_4326[4] >= ${b.getSouth()} AND bounds_4326[2] <= ${b.getNorth()}
        ${countryClause}
      LIMIT 6000`),
  );
}

async function onMoveEnd() {
  if (!conn) return;
  try {
    const rows = await queryViewportRows();
    const features = rows.map((r) => ({
      type: "Feature",
      properties: r,
      geometry: {
        type: "Polygon",
        coordinates: [[[r.xmin, r.ymax], [r.xmax, r.ymax], [r.xmax, r.ymin], [r.xmin, r.ymin], [r.xmin, r.ymax]]],
      },
    }));
    map.getSource("patches").setData({ type: "FeatureCollection", features });
    await reconcileAutoTiles(rows);
  } catch (err) {
    console.error(err);
    setStatus(`error: ${err.message}`);
  }
}

// Add imagery for every patch newly in view, remove imagery for patches that scrolled out.
async function reconcileAutoTiles(rows) {
  if (map.getZoom() < ZOOM_DETAIL) {
    for (const patchId of [...tiles.keys()]) unloadTile(patchId);
    return;
  }
  const wanted = new Map(rows.slice(0, MAX_AUTO_TILES).map((r) => [r.patch_id, r]));
  for (const patchId of [...tiles.keys()]) {
    if (!wanted.has(patchId)) unloadTile(patchId);
  }
  const loads = [];
  for (const [patchId, row] of wanted) {
    if (!tiles.has(patchId)) loads.push(loadTile(patchId, row));
  }
  await Promise.all(loads);
}

function unloadTile(patchId) {
  const tile = tiles.get(patchId);
  if (!tile) return;
  tile.removed = true;
  const layerId = `tile-layer-${patchId}`;
  const sourceId = `tile-src-${patchId}`;
  if (map.getLayer(layerId)) map.removeLayer(layerId);
  if (map.getSource(sourceId)) map.removeSource(sourceId);
  tiles.delete(patchId);
}

async function loadTile(patchId, row) {
  const tile = { row, rasters: {}, polyRings: null, removed: false };
  tiles.set(patchId, tile);
  try {
    await renderTile(tile);
  } catch (err) {
    console.error(`tile ${patchId} failed:`, err);
    tiles.delete(patchId);
  }
}

async function decodeWindow(row, which) {
  const path = which === "a" ? row.image_a_path : row.image_b_path;
  const buf = await (await fetch(BASE + path)).arrayBuffer();
  const tiff = await fromArrayBuffer(buf);
  const image = await tiff.getImage();
  const rasters = await image.readRasters();
  const bbox = image.getBoundingBox(); // native CRS [xmin, ymin, xmax, ymax]
  return { bands: rasters, width: rasters.width, height: rasters.height, bbox };
}

function makeStretch(...bands) {
  const samples = [];
  for (const band of bands) {
    for (let i = 0; i < band.length; i += 5) samples.push(band[i]);
  }
  samples.sort((a, b) => a - b);
  const pick = (p) => samples[Math.floor(p * (samples.length - 1))];
  const lo = pick(0.02);
  const hi = Math.max(pick(0.98), lo + 1);
  return (v) => Math.max(0, Math.min(255, ((v - lo) / (hi - lo)) * 255));
}

function drawComposite(raster, composite) {
  const { bands, width, height } = raster;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(width, height);
  const [B, G, R, NIR] = bands;
  const [c0, c1, c2] = composite === "false" ? [NIR, R, G] : [R, G, B];
  const stretch = makeStretch(c0, c1, c2);
  for (let i = 0; i < c0.length; i++) {
    imgData.data[i * 4] = stretch(c0[i]);
    imgData.data[i * 4 + 1] = stretch(c1[i]);
    imgData.data[i * 4 + 2] = stretch(c2[i]);
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return { canvas, ctx };
}

function drawPolygons(ctx, rings, bbox, width, height) {
  const [xmin, ymin, xmax, ymax] = bbox;
  const sx = width / (xmax - xmin);
  const sy = height / (ymax - ymin);
  ctx.strokeStyle = "rgba(224, 122, 47, 0.95)";
  ctx.lineWidth = Math.max(1, width / 250);
  for (const ring of rings) {
    ctx.beginPath();
    ring.forEach(([x, y], i) => {
      const px = (x - xmin) * sx;
      const py = height - (y - ymin) * sy;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
}

async function fetchPolygonRings(row) {
  const url = `${BASE}${row.country}/polygons/${row.patch_id}.parquet`;
  const res = await fetch(url);
  if (!res.ok) return [];
  const buf = new Uint8Array(await res.arrayBuffer());
  const name = `poly_${row.country}_${row.patch_id}.parquet`;
  await duckdbInstance.registerFileBuffer(name, buf);
  const result = await conn.query(`SELECT geometry FROM read_parquet('${name}')`);
  const geoms = result.toArray().map((r) => r.toJSON().geometry);
  let rings = [];
  for (const g of geoms) rings = rings.concat(parseWKBPolygons(g));
  return rings;
}

async function renderTile(tile) {
  if (tile.removed) return;
  if (!tile.rasters[view.season]) {
    tile.rasters[view.season] = await decodeWindow(tile.row, view.season);
  }
  if (tile.removed) return;
  const raster = tile.rasters[view.season];
  const { canvas, ctx } = drawComposite(raster, view.composite);

  if (view.showPolygons) {
    if (tile.polyRings === null) tile.polyRings = await fetchPolygonRings(tile.row);
    if (tile.removed) return;
    drawPolygons(ctx, tile.polyRings, raster.bbox, raster.width, raster.height);
  }

  const corners = reprojectCorners(raster.bbox, tile.row.crs);
  const url = canvas.toDataURL("image/png");
  if (tile.removed) return;
  const patchId = tile.row.patch_id;
  const sourceId = `tile-src-${patchId}`;
  const layerId = `tile-layer-${patchId}`;
  if (map.getSource(sourceId)) {
    map.getSource(sourceId).updateImage({ url, coordinates: corners });
  } else {
    map.addSource(sourceId, { type: "image", url, coordinates: corners });
    map.addLayer({ id: layerId, type: "raster", source: sourceId, paint: { "raster-opacity": 1 } });
  }
}

function setCaption(row) {
  const seasonLabel = view.season === "a" ? "planting" : "harvest";
  const date = view.season === "a" ? row.date_a : row.date_b;
  const cloud = view.season === "a" ? row.cloud_a : row.cloud_b;
  document.getElementById("ex-caption").textContent =
    `${row.country.replace(/_/g, " ")} / ${row.patch_id} — ${seasonLabel} window (${date}, ${cloud}% cloud)`;
}

async function rerenderAllTiles() {
  await Promise.all([...tiles.values()].map((tile) => renderTile(tile)));
}

async function buildCountrySelect() {
  const rows = rowsOf(
    await conn.query(`
      SELECT country, COUNT(*) AS n,
        AVG((bounds_4326[1] + bounds_4326[3]) / 2) AS clon,
        AVG((bounds_4326[2] + bounds_4326[4]) / 2) AS clat
      FROM idx GROUP BY country ORDER BY country`),
  );
  const sel = document.getElementById("ex-country");
  const centroids = {};
  rows.forEach((r) => {
    centroids[r.country] = [r.clon, r.clat];
    const opt = document.createElement("option");
    opt.value = r.country;
    opt.textContent = `${r.country.replace(/_/g, " ")} (${r.n})`;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", () => {
    selectedCountry = sel.value || null;
    if (selectedCountry) map.flyTo({ center: centroids[selectedCountry], zoom: 7 });
    else map.flyTo({ center: [12, 38], zoom: 2.2 });
  });
}

// ---------- Toolbar wiring ----------
document.querySelectorAll("#ex-season .ex-btn").forEach((btn) =>
  btn.addEventListener("click", async () => {
    document.querySelectorAll("#ex-season .ex-btn").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    view.season = btn.dataset.value;
    setStatus("decoding…");
    await rerenderAllTiles();
    setStatus("");
  }),
);
document.querySelectorAll("#ex-composite .ex-btn").forEach((btn) =>
  btn.addEventListener("click", async () => {
    document.querySelectorAll("#ex-composite .ex-btn").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    view.composite = btn.dataset.value;
    setStatus("compositing…");
    await rerenderAllTiles();
    setStatus("");
  }),
);
document.getElementById("ex-polygons").addEventListener("change", async (e) => {
  view.showPolygons = e.target.checked;
  setStatus("redrawing…");
  await rerenderAllTiles();
  setStatus("");
});
