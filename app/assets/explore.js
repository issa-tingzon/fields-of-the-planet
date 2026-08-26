import * as duckdb from "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.28.0/+esm";
import maplibregl from "https://cdn.jsdelivr.net/npm/maplibre-gl@4/+esm";
import { fromArrayBuffer } from "https://cdn.jsdelivr.net/npm/geotiff@3/+esm";
import proj4 from "https://cdn.jsdelivr.net/npm/proj4@2/+esm";

const BASE = "https://data.source.coop/tge-labs/ftp/";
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
  attributionControl: false,
});
map.addControl(new maplibregl.AttributionControl({ compact: true }));

let conn = null;
let duckdbInstance = null;
let selectedCountry = null;

map.on("load", async () => {
  map.addSource("patches", { type: "geojson", data: emptyFC() });
  map.addLayer({
    id: "patches-fill",
    type: "fill",
    source: "patches",
    paint: { "fill-color": "#004747", "fill-opacity": ["interpolate", ["linear"], ["zoom"], 3, 0.08, 9, 0.22] },
  });
  map.addLayer({
    id: "patches-line",
    type: "line",
    source: "patches",
    paint: { "line-color": "#004747", "line-width": 1, "line-opacity": 0.5 },
  });
  map.on("click", "patches-fill", (e) => selectPatch(e.features[0].properties));
  map.on("mouseenter", "patches-fill", () => (map.getCanvas().style.cursor = "pointer"));
  map.on("mouseleave", "patches-fill", () => (map.getCanvas().style.cursor = ""));
  map.on("moveend", refreshPatches);

  try {
    setStatus("loading dataset index…");
    ({ db: duckdbInstance, conn } = await initDuckDB());
    await buildCountrySelect();
    await refreshPatches();
    setStatus("");
  } catch (err) {
    console.error(err);
    setStatus(`error: ${err.message}`);
  }
});

function emptyFC() {
  return { type: "FeatureCollection", features: [] };
}

async function refreshPatches() {
  if (!conn) return;
  try {
    const b = map.getBounds();
    const countryClause = selectedCountry ? `AND country = '${selectedCountry.replace(/'/g, "''")}'` : "";
    const rows = rowsOf(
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
    const features = rows.map((r) => ({
      type: "Feature",
      properties: r,
      geometry: {
        type: "Polygon",
        coordinates: [
          [
            [r.xmin, r.ymax],
            [r.xmax, r.ymax],
            [r.xmax, r.ymin],
            [r.xmin, r.ymin],
            [r.xmin, r.ymax],
          ],
        ],
      },
    }));
    map.getSource("patches").setData({ type: "FeatureCollection", features });
  } catch (err) {
    console.error(err);
    setStatus(`error: ${err.message}`);
  }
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

// ---------- Patch detail: fetch, decode, composite, overlay ----------
const state = {
  row: null,
  rasters: { a: null, b: null }, // decoded {bands, width, height, bbox}
  polyRings: null, // cached parsed polygon rings for current patch (UTM coords)
  season: "a", // 'a' = planting, 'b' = harvest
  composite: "true", // 'true' | 'false'
  showPolygons: true,
};

async function selectPatch(row) {
  state.row = row;
  state.rasters = { a: null, b: null };
  state.polyRings = null;
  document.getElementById("ex-caption").textContent = `${row.country.replace(/_/g, " ")} / ${row.patch_id}`;
  await renderCurrent();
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

function drawComposite(canvas, raster, composite) {
  const { bands, width, height } = raster;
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
  return ctx;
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

async function renderCurrent() {
  const row = state.row;
  if (!row) return;
  setStatus("decoding image…");
  if (!state.rasters[state.season]) {
    state.rasters[state.season] = await decodeWindow(row, state.season);
  }
  const raster = state.rasters[state.season];
  const canvas = document.getElementById("ex-canvas");
  const ctx = drawComposite(canvas, raster, state.composite);

  if (state.showPolygons) {
    if (state.polyRings === null) {
      setStatus("loading polygons…");
      state.polyRings = await fetchPolygonRings(row);
    }
    drawPolygons(ctx, state.polyRings, raster.bbox, raster.width, raster.height);
  }

  const corners = reprojectCorners(raster.bbox, row.crs);
  const url = canvas.toDataURL("image/png");
  if (map.getSource("overlay")) {
    map.getSource("overlay").updateImage({ url, coordinates: corners });
  } else {
    map.addSource("overlay", { type: "image", url, coordinates: corners });
    map.addLayer({ id: "overlay-layer", type: "raster", source: "overlay", paint: { "raster-opacity": 1 } });
  }
  const center = [(row.xmin + row.xmax) / 2, (row.ymin + row.ymax) / 2];
  map.flyTo({ center, zoom: Math.max(map.getZoom(), 13) });

  const seasonLabel = state.season === "a" ? "planting" : "harvest";
  const date = state.season === "a" ? row.date_a : row.date_b;
  const cloud = state.season === "a" ? row.cloud_a : row.cloud_b;
  document.getElementById("ex-caption").textContent =
    `${row.country.replace(/_/g, " ")} / ${row.patch_id} — ${seasonLabel} window (${date}, ${cloud}% cloud)`;
  setStatus("");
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

// ---------- Toolbar wiring ----------
document.querySelectorAll("#ex-season .ex-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll("#ex-season .ex-btn").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    state.season = btn.dataset.value;
    if (state.row) renderCurrent();
  }),
);
document.querySelectorAll("#ex-composite .ex-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll("#ex-composite .ex-btn").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    state.composite = btn.dataset.value;
    if (state.row) renderCurrent();
  }),
);
document.getElementById("ex-polygons").addEventListener("change", (e) => {
  state.showPolygons = e.target.checked;
  if (state.row) renderCurrent();
});
