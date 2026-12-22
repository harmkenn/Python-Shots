import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { apiPost } from '../api/client';
import {
  TOOL_BY_ID,
  useWorkspace,
  type CameraHint,
  type FlightPath3DConfig,
} from '../context/WorkspaceContext';
import type { GeoJSONFeatureCollection, LookupResult, MGRS2LLResult } from '../types';

const EMPTY_FC: GeoJSONFeatureCollection = {
  type: 'FeatureCollection',
  features: [],
};

interface FlightBufferState {
  config: FlightPath3DConfig;
  buffer: WebGLBuffer;
  vertexCount: number;
  lastOffsets: [number, number] | null;
}

interface MultiFlightLayer extends maplibregl.CustomLayerInterface {
  setFlightPaths: (configs: FlightPath3DConfig[]) => void;
  setExaggeration: (exag: number) => void;
}

function createMultiFlightPathLayer(id: string): MultiFlightLayer {
  let glRef: WebGL2RenderingContext | null = null;
  let mapRef: maplibregl.Map | null = null;
  let configs: FlightPath3DConfig[] = [];
  let exaggeration = 1.0;
  const programs = new Map<string, WebGLProgram>();
  const buffers = new Map<string, FlightBufferState>();

  function getOrCompileProgram(
    gl: WebGL2RenderingContext,
    shaderData: { variantName: string; vertexShaderPrelude: string; define: string },
  ): WebGLProgram {
    const cached = programs.get(shaderData.variantName);
    if (cached) return cached;

    const vertex = `#version 300 es
      ${shaderData.vertexShaderPrelude}
      ${shaderData.define}
      in vec4 a_prev;
      in vec4 a_curr;
      in vec4 a_next;
      in float a_side;
      uniform vec2 u_resolution;
      uniform float u_width;

      vec4 projectPoint(vec4 pt) {
        #ifdef GLOBE
        return projectTileFor3D(pt.xy, pt.z);
        #else
        return projectTileFor3D(pt.xy, pt.w);
        #endif
      }

      void main() {
        vec4 prev = projectPoint(a_prev);
        vec4 curr = projectPoint(a_curr);
        vec4 next = projectPoint(a_next);
        vec2 p0 = prev.xy / max(abs(prev.w), 0.00001);
        vec2 p1 = curr.xy / max(abs(curr.w), 0.00001);
        vec2 p2 = next.xy / max(abs(next.w), 0.00001);
        vec2 v0 = p1 - p0;
        vec2 v1 = p2 - p1;
        float len0 = length(v0);
        float len1 = length(v1);
        vec2 d0 = len0 > 0.000001 ? v0 / len0 : vec2(0.0);
        vec2 d1 = len1 > 0.000001 ? v1 / len1 : vec2(0.0);
        vec2 direction = d0 + d1;
        vec2 tangent = length(direction) > 0.000001 ? normalize(direction) : (len1 > 0.000001 ? d1 : d0);
        vec2 normal = vec2(-tangent.y, tangent.x);
        curr.xy += normal * a_side * u_width * curr.w / u_resolution;
        gl_Position = curr;
      }`;

    const fragment = `#version 300 es
      precision highp float;
      uniform vec4 u_color;
      out vec4 fragColor;
      void main() { fragColor = u_color; }`;

    const compile = (type: number, source: string) => {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(shader) || 'Flight shader compile error');
      }
      return shader;
    };

    const program = gl.createProgram()!;
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) || 'Flight shader link error');
    }
    programs.set(shaderData.variantName, program);
    return program;
  }

  function uploadBufferData(state: FlightBufferState, launchOffset: number, impactOffset: number) {
    if (!glRef) return;
    const pts = state.config.points;
    if (pts.length < 2) {
      state.vertexCount = 0;
      return;
    }

    const mapPoints = pts.map(([lon, lat, altitude, pathProgress], index) => {
      const progress = Number.isFinite(pathProgress)
        ? pathProgress
        : index / Math.max(pts.length - 1, 1);
      const groundOffset = launchOffset + (impactOffset - launchOffset) * progress;
      const elevMeters = (altitude + groundOffset) * exaggeration;
      const mc = maplibregl.MercatorCoordinate.fromLngLat([lon, lat], elevMeters);
      return [mc.x, mc.y, elevMeters, mc.z];
    });

    const positions = mapPoints.flatMap((point, index) => {
      const previous = mapPoints[Math.max(0, index - 1)];
      const next = mapPoints[Math.min(mapPoints.length - 1, index + 1)];
      return [-1, 1].flatMap((side) => [...previous, ...point, ...next, side]);
    });

    state.vertexCount = pts.length;
    glRef.bindBuffer(glRef.ARRAY_BUFFER, state.buffer);
    glRef.bufferData(glRef.ARRAY_BUFFER, new Float32Array(positions), glRef.STATIC_DRAW);
    glRef.bindBuffer(glRef.ARRAY_BUFFER, null);
  }

  function syncBuffers() {
    if (!glRef) return;
    const activeIds = new Set(configs.map((c) => c.id));
    for (const [key, state] of buffers.entries()) {
      if (!activeIds.has(key)) {
        glRef.deleteBuffer(state.buffer);
        buffers.delete(key);
      }
    }
    for (const cfg of configs) {
      let state = buffers.get(cfg.id);
      if (!state) {
        const buffer = glRef.createBuffer()!;
        state = { config: cfg, buffer, vertexCount: 0, lastOffsets: null };
        buffers.set(cfg.id, state);
      } else {
        state.config = cfg;
        state.lastOffsets = null;
      }
      uploadBufferData(state, 0, 0);
    }
    mapRef?.triggerRepaint();
  }

  return {
    id,
    type: 'custom',
    renderingMode: '3d',
    setFlightPaths(nextConfigs: FlightPath3DConfig[]) {
      configs = nextConfigs;
      syncBuffers();
    },
    setExaggeration(nextExag: number) {
      if (Math.abs(nextExag - exaggeration) < 0.01) return;
      exaggeration = nextExag;
      for (const state of buffers.values()) {
        state.lastOffsets = null;
        uploadBufferData(state, 0, 0);
      }
      mapRef?.triggerRepaint();
    },
    onAdd(map, gl) {
      mapRef = map;
      glRef = gl as WebGL2RenderingContext;
      syncBuffers();
    },
    render(gl, options) {
      if (buffers.size === 0 || !mapRef) return;
      const gl2 = gl as WebGL2RenderingContext;
      const proj = options.defaultProjectionData;
      if (!proj || !options.shaderData) return;

      let program: WebGLProgram;
      try {
        program = getOrCompileProgram(gl2, options.shaderData);
      } catch {
        return;
      }

      gl2.useProgram(program);

      const uMain = gl2.getUniformLocation(program, 'u_projection_matrix');
      if (uMain) gl2.uniformMatrix4fv(uMain, false, proj.mainMatrix);
      const uFallback = gl2.getUniformLocation(program, 'u_projection_fallback_matrix');
      if (uFallback && proj.fallbackMatrix) gl2.uniformMatrix4fv(uFallback, false, proj.fallbackMatrix);
      const uTile = gl2.getUniformLocation(program, 'u_projection_tile_mercator_coords');
      if (uTile && proj.tileMercatorCoords) gl2.uniform4fv(uTile, proj.tileMercatorCoords);
      const uClip = gl2.getUniformLocation(program, 'u_projection_clipping_plane');
      if (uClip && proj.clippingPlane) gl2.uniform4fv(uClip, proj.clippingPlane);
      const uTrans = gl2.getUniformLocation(program, 'u_projection_transition');
      if (uTrans) gl2.uniform1f(uTrans, proj.projectionTransition);

      gl2.uniform2f(
        gl2.getUniformLocation(program, 'u_resolution'),
        gl2.drawingBufferWidth,
        gl2.drawingBufferHeight,
      );

      gl2.enable(gl2.DEPTH_TEST);
      gl2.depthFunc(gl2.LEQUAL);

      const stride = 13 * Float32Array.BYTES_PER_ELEMENT;
      const attributes: [string, number, number][] = [
        ['a_prev', 4, 0],
        ['a_curr', 4, 4],
        ['a_next', 4, 8],
        ['a_side', 1, 12],
      ];
      const colorLoc = gl2.getUniformLocation(program, 'u_color');
      const widthLoc = gl2.getUniformLocation(program, 'u_width');

      for (const state of buffers.values()) {
        const launchGround = mapRef.queryTerrainElevation(state.config.launchCoordinate);
        const impactGround = mapRef.queryTerrainElevation(state.config.impactCoordinate);
        if (
          launchGround !== null &&
          impactGround !== null &&
          Number.isFinite(launchGround) &&
          Number.isFinite(impactGround)
        ) {
          const baseLaunchGround = launchGround / Math.max(exaggeration, 0.01);
          const baseImpactGround = impactGround / Math.max(exaggeration, 0.01);
          const launchOffset = baseLaunchGround - Number(state.config.modeledLaunchAltitude || 0);
          const impactOffset = baseImpactGround - Number(state.config.modeledImpactAltitude || 0);
          if (
            state.lastOffsets === null ||
            Math.abs(launchOffset - state.lastOffsets[0]) > 0.5 ||
            Math.abs(impactOffset - state.lastOffsets[1]) > 0.5
          ) {
            uploadBufferData(state, launchOffset, impactOffset);
            state.lastOffsets = [launchOffset, impactOffset];
          }
        }

        if (state.vertexCount < 2) continue;

        gl2.bindBuffer(gl2.ARRAY_BUFFER, state.buffer);
        for (const [name, size, offset] of attributes) {
          const loc = gl2.getAttribLocation(program, name);
          if (loc >= 0) {
            gl2.enableVertexAttribArray(loc);
            gl2.vertexAttribPointer(loc, size, gl2.FLOAT, false, stride, offset * Float32Array.BYTES_PER_ELEMENT);
          }
        }

        const halo = state.config.haloColor ?? [1, 1, 1, 1];
        const core = state.config.coreColor ?? [0.05, 0.08, 0.14, 1];
        gl2.uniform4f(colorLoc, halo[0], halo[1], halo[2], halo[3]);
        gl2.uniform1f(widthLoc, 10);
        gl2.drawArrays(gl2.TRIANGLE_STRIP, 0, state.vertexCount * 2);

        gl2.uniform4f(colorLoc, core[0], core[1], core[2], core[3]);
        gl2.uniform1f(widthLoc, 5.5);
        gl2.drawArrays(gl2.TRIANGLE_STRIP, 0, state.vertexCount * 2);
      }

      for (const [name] of attributes) {
        const loc = gl2.getAttribLocation(program, name);
        if (loc >= 0) gl2.disableVertexAttribArray(loc);
      }
      gl2.bindBuffer(gl2.ARRAY_BUFFER, null);
      gl2.useProgram(null);
    },
    onRemove() {
      if (glRef) {
        for (const state of buffers.values()) glRef.deleteBuffer(state.buffer);
        for (const prog of programs.values()) glRef.deleteProgram(prog);
      }
      buffers.clear();
      programs.clear();
      glRef = null;
      mapRef = null;
    },
  };
}

function applyCameraHint(map: maplibregl.Map, hint: CameraHint) {
  if (hint.bounds && hint.bounds.length > 1) {
    const anchorLon = hint.anchorLon ?? hint.center?.[0] ?? hint.bounds[0][0];
    let prevLon = anchorLon;
    const adjusted = hint.bounds.map(([lon, lat]) => {
      let adj = lon;
      while (adj - prevLon > 180) adj -= 360;
      while (adj - prevLon < -180) adj += 360;
      prevLon = adj;
      return [adj, lat] as [number, number];
    });
    const box = adjusted.reduce(
      (b, coord) => b.extend(coord),
      new maplibregl.LngLatBounds(adjusted[0], adjusted[0]),
    );
    map.fitBounds(box, {
      padding: { top: 70, right: 65, bottom: 65, left: 65 },
      maxZoom: hint.maxZoom ?? 13,
      pitch: hint.pitch ?? 42,
      duration: 650,
    });
  } else if (hint.center) {
    map.flyTo({
      center: hint.center,
      zoom: hint.zoom ?? 8,
      pitch: hint.pitch ?? 40,
      duration: 650,
    });
  }
}

export function MainGlobeMap() {
  const {
    layers,
    layerOrder,
    toggleLayerVisibility,
    removeLayer,
    clearAllLayers,
    focusLayer,
    flyToLocation,
    cameraCommand,
    projection,
    setProjection,
    terrainExaggeration,
    setTerrainExaggeration,
    pickRequest,
    cancelMapPick,
    lookupMarker,
    setLookupMarker,
  } = useWorkspace();

  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const flightLayerRef = useRef<MultiFlightLayer | null>(null);
  const loadedRef = useRef(false);
  const pickRequestRef = useRef(pickRequest);
  pickRequestRef.current = pickRequest;

  const [mapError, setMapError] = useState<string | null>(null);
  const [cursorCoords, setCursorCoords] = useState<{ lat: number; lon: number } | null>(null);
  const [layerStackOpen, setLayerStackOpen] = useState(true);

  // Shared Location Lookup bar state
  const [lookupQuery, setLookupQuery] = useState('');
  const [lookupLoading, setLookupLoading] = useState(false);
  const [lookupResult, setLookupResult] = useState<LookupResult | null>(null);
  const [lookupError, setLookupError] = useState<string | null>(null);
  const [copiedMgrs, setCopiedMgrs] = useState(false);

  // Combine all visible stacked tool layers into one unified FeatureCollection
  const combinedGeoJson = useMemo<GeoJSONFeatureCollection>(() => {
    const features = layerOrder.flatMap((id) => {
      const entry = layers[id];
      if (!entry || !entry.visible) return [];
      return entry.geojson.features;
    });
    if (lookupMarker) {
      features.push({
        type: 'Feature',
        properties: {
          toolId: 'lookup',
          pointColor: '#37c5f0',
          pointRadius: 9,
          pointCategory: 'major',
          label: lookupMarker.label,
          popup: `${lookupMarker.label}\nMGRS: ${lookupMarker.mgrs}\nLL: ${lookupMarker.lat.toFixed(5)}, ${lookupMarker.lon.toFixed(5)}`,
        },
        geometry: {
          type: 'Point',
          coordinates: [lookupMarker.lon, lookupMarker.lat],
        },
      });
    }
    return { type: 'FeatureCollection', features };
  }, [layers, layerOrder, lookupMarker]);

  const activeFlightPaths = useMemo<FlightPath3DConfig[]>(() => {
    const list: FlightPath3DConfig[] = [];
    for (const id of layerOrder) {
      const entry = layers[id];
      if (entry?.visible && entry.flightPath && entry.flightPath.points.length > 1) {
        list.push(entry.flightPath);
      }
    }
    return list;
  }, [layers, layerOrder]);

  // Cancel pick mode on Escape key
  useEffect(() => {
    if (!pickRequest) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') cancelMapPick();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [pickRequest, cancelMapPick]);

  // Mount persistent MapLibre 3D Globe once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const map = new maplibregl.Map({
      container,
      style: 'https://tiles.openfreemap.org/styles/liberty',
      center: [15, 20],
      zoom: 1.8,
      pitch: 25,
      maxPitch: 85,
      dragRotate: true,
      touchZoomRotate: true,
      attributionControl: false,
    });

    mapRef.current = map;
    loadedRef.current = false;

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right');
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 120, unit: 'metric' }), 'bottom-left');
    map.addControl(new maplibregl.FullscreenControl(), 'top-right');

    const hoverPopup = new maplibregl.Popup({ closeButton: false, closeOnClick: false });

    map.once('style.load', () => {
      try {
        map.setProjection({ type: projection });
      } catch {
        // ignore if projection unavailable
      }

      map.addSource('globe-dem', {
        type: 'raster-dem',
        url: 'https://tiles.mapterhorn.com/tilejson.json',
      });
      const firstLabel = map.getStyle().layers.find((l) => l.type === 'symbol');
      map.addLayer(
        {
          id: 'globe-hillshade',
          type: 'hillshade',
          source: 'globe-dem',
          paint: { 'hillshade-exaggeration': 0.35 },
        },
        firstLabel?.id,
      );
      map.setTerrain({ source: 'globe-dem', exaggeration: terrainExaggeration });
      map.setSky({
        'sky-color': '#071324',
        'sky-horizon-blend': 0.38,
        'atmosphere-blend': 0.85,
      });

      map.addSource('stacked-layers', {
        type: 'geojson',
        data: EMPTY_FC as unknown as GeoJSON.FeatureCollection,
      });

      // 1. Solid tactical lines (range rings, azimuth/lay lines, routes, sun/celestial bearings)
      map.addLayer({
        id: 'stacked-lines-solid',
        type: 'line',
        source: 'stacked-layers',
        filter: [
          'all',
          ['in', ['geometry-type'], ['literal', ['LineString', 'MultiLineString']]],
          ['!=', ['get', 'dashed'], true],
        ],
        paint: {
          'line-color': ['coalesce', ['get', 'strokeColor'], '#e32636'],
          'line-width': ['coalesce', ['get', 'strokeWidth'], 3],
          'line-opacity': ['coalesce', ['get', 'strokeOpacity'], 0.92],
        },
      });

      // 2. Dashed tactical lines (e.g., Physics ground track)
      map.addLayer({
        id: 'stacked-lines-dashed',
        type: 'line',
        source: 'stacked-layers',
        filter: [
          'all',
          ['in', ['geometry-type'], ['literal', ['LineString', 'MultiLineString']]],
          ['==', ['get', 'dashed'], true],
        ],
        paint: {
          'line-color': ['coalesce', ['get', 'strokeColor'], '#e32636'],
          'line-width': ['coalesce', ['get', 'strokeWidth'], 2],
          'line-opacity': ['coalesce', ['get', 'strokeOpacity'], 0.9],
          'line-dasharray': [2, 2],
        },
      });

      // 3. Multi-trajectory 3D WebGL flight path ribbon layer (Globe + Mercator compatible)
      const flightLayer = createMultiFlightPathLayer('stacked-3d-flight-paths');
      flightLayer.setExaggeration(terrainExaggeration);
      flightLayerRef.current = flightLayer;
      map.addLayer(flightLayer);

      // 4. Small points (e.g., JADOCS spreadsheet points)
      map.addLayer({
        id: 'stacked-points-small',
        type: 'circle',
        source: 'stacked-layers',
        filter: [
          'all',
          ['==', ['geometry-type'], 'Point'],
          ['==', ['get', 'pointCategory'], 'small'],
        ],
        paint: {
          'circle-radius': ['coalesce', ['get', 'pointRadius'], 5],
          'circle-color': ['coalesce', ['get', 'pointColor'], '#1976d2'],
          'circle-opacity': 0.9,
          'circle-stroke-color': '#fff',
          'circle-stroke-width': 1.25,
        },
      });

      // 5. Major tactical points (Launch, Impact, Start, End, Subsolar, Observer, Lookup)
      map.addLayer({
        id: 'stacked-points-major',
        type: 'circle',
        source: 'stacked-layers',
        filter: [
          'all',
          ['==', ['geometry-type'], 'Point'],
          ['!=', ['get', 'pointCategory'], 'small'],
        ],
        paint: {
          'circle-radius': ['coalesce', ['get', 'pointRadius'], 8],
          'circle-color': ['coalesce', ['get', 'pointColor'], '#1976d2'],
          'circle-stroke-color': '#fff',
          'circle-stroke-width': 2,
        },
      });

      // 6. Labels for major points
      map.addLayer({
        id: 'stacked-labels',
        type: 'symbol',
        source: 'stacked-layers',
        filter: [
          'all',
          ['==', ['geometry-type'], 'Point'],
          ['!=', ['get', 'pointCategory'], 'small'],
          ['has', 'label'],
        ],
        layout: {
          'text-field': ['get', 'label'],
          'text-offset': [0, 1.25],
          'text-size': 12.5,
          'text-allow-overlap': true,
        },
        paint: {
          'text-color': '#111827',
          'text-halo-color': '#ffffff',
          'text-halo-width': 1.6,
        },
      });

      // Hover tooltips for small points (JADOCS)
      map.on('mouseenter', 'stacked-points-small', (event) => {
        if (!pickRequestRef.current) map.getCanvas().style.cursor = 'pointer';
        const feat = event.features?.[0];
        const hoverText = feat?.properties?.hoverLabel || feat?.properties?.label;
        if (hoverText) {
          hoverPopup.setLngLat(event.lngLat).setText(String(hoverText)).addTo(map);
        }
      });
      map.on('mousemove', 'stacked-points-small', (event) => {
        const feat = event.features?.[0];
        const hoverText = feat?.properties?.hoverLabel || feat?.properties?.label;
        if (hoverText) {
          hoverPopup.setLngLat(event.lngLat).setText(String(hoverText));
        }
      });
      map.on('mouseleave', 'stacked-points-small', () => {
        if (!pickRequestRef.current) map.getCanvas().style.cursor = '';
        hoverPopup.remove();
      });

      map.on('mouseenter', 'stacked-points-major', () => {
        if (!pickRequestRef.current) map.getCanvas().style.cursor = 'pointer';
      });
      map.on('mouseleave', 'stacked-points-major', () => {
        if (!pickRequestRef.current) map.getCanvas().style.cursor = '';
      });

      // Click handler: either fulfill coordinate pick OR show feature/coordinate popup
      map.on('click', async (event) => {
        const activePick = pickRequestRef.current;
        if (activePick) {
          const lat = event.lngLat.lat;
          const lon = ((event.lngLat.lng + 540) % 360) - 180;
          try {
            const converted = await apiPost<{ mgrs: string }>('/api/convert/ll2mgrs', { lat, lon });
            activePick.onPicked({ lat, lon, mgrs: converted.mgrs });
          } catch {
            // fallback ignore invalid polar click
          } finally {
            cancelMapPick();
          }
          return;
        }

        const hits = map.queryRenderedFeatures(event.point, {
          layers: ['stacked-points-major', 'stacked-points-small', 'stacked-lines-solid', 'stacked-lines-dashed'],
        });
        const feature = hits.find(
          (item) => item.properties && (item.properties.popup || item.properties.label),
        );
        const text = feature
          ? String(feature.properties.popup || feature.properties.label)
          : `${event.lngLat.lat.toFixed(5)}, ${event.lngLat.lng.toFixed(5)}`;
        new maplibregl.Popup().setLngLat(event.lngLat).setText(text).addTo(map);
      });

      map.on('mousemove', (event) => {
        setCursorCoords({
          lat: event.lngLat.lat,
          lon: ((event.lngLat.lng + 540) % 360) - 180,
        });
      });

      loadedRef.current = true;
      const src = map.getSource('stacked-layers') as maplibregl.GeoJSONSource | undefined;
      src?.setData(combinedGeoJson as unknown as GeoJSON.FeatureCollection);
      flightLayer.setFlightPaths(activeFlightPaths);
    });

    map.on('error', (event) => {
      const source = (event as { sourceId?: string }).sourceId || 'map';
      const detail = event.error?.message ? `: ${event.error.message}` : '';
      setMapError((prev) => prev ?? `${source} could not load${detail}`);
    });

    // Keep MapLibre cleanly sized whenever drawers collapse/expand
    const resizeObserver = new ResizeObserver(() => {
      map.resize();
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      loadedRef.current = false;
      flightLayerRef.current = null;
      hoverPopup.remove();
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Update crosshair cursor during pick mode
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.getCanvas().style.cursor = pickRequest ? 'crosshair' : '';
  }, [pickRequest]);

  // Sync stacked GeoJSON & 3D flight paths without remounting the map
  useEffect(() => {
    if (!loadedRef.current || !mapRef.current) return;
    const src = mapRef.current.getSource('stacked-layers') as maplibregl.GeoJSONSource | undefined;
    src?.setData(combinedGeoJson as unknown as GeoJSON.FeatureCollection);
  }, [combinedGeoJson]);

  useEffect(() => {
    if (!loadedRef.current || !flightLayerRef.current) return;
    flightLayerRef.current.setFlightPaths(activeFlightPaths);
  }, [activeFlightPaths]);

  // Sync Globe / Mercator projection dynamically
  useEffect(() => {
    if (!loadedRef.current || !mapRef.current) return;
    try {
      mapRef.current.setProjection({ type: projection });
    } catch {
      // ignore
    }
  }, [projection]);

  // Sync terrain exaggeration dynamically
  useEffect(() => {
    if (!loadedRef.current || !mapRef.current) return;
    mapRef.current.setTerrain({ source: 'globe-dem', exaggeration: terrainExaggeration });
    flightLayerRef.current?.setExaggeration(terrainExaggeration);
  }, [terrainExaggeration]);

  // Execute camera commands
  useEffect(() => {
    if (!loadedRef.current || !mapRef.current || !cameraCommand) return;
    applyCameraHint(mapRef.current, cameraCommand.hint);
  }, [cameraCommand]);

  async function handleLookupSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = lookupQuery.trim();
    if (trimmed.length < 2) {
      setLookupError('Enter a place, address, or MGRS to search.');
      setLookupResult(null);
      return;
    }

    setLookupLoading(true);
    setLookupError(null);
    try {
      // Also allow quick MGRS jump directly from the top search bar!
      const cleanMgrs = trimmed.replace(/\s+/g, '').toUpperCase();
      if (/^(?:0?[1-9]|[1-5]\d|60)[C-HJ-NP-X][A-HJ-NP-Z][A-HJ-NP-V](?:\d{2}){0,5}$/.test(cleanMgrs)) {
        const res = await apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: cleanMgrs });
        const resultObj: LookupResult = {
          address: `MGRS ${cleanMgrs}`,
          lat: res.lat,
          lon: res.lon,
          mgrs: cleanMgrs,
          altitude: res.elevation,
        };
        setLookupResult(resultObj);
        setLookupMarker({ lat: res.lat, lon: res.lon, label: cleanMgrs, mgrs: cleanMgrs });
        flyToLocation(res.lon, res.lat, 11);
      } else {
        const data = await apiPost<LookupResult>('/api/lookup', { query: trimmed });
        setLookupResult(data);
        setLookupMarker({ lat: data.lat, lon: data.lon, label: data.address, mgrs: data.mgrs });
        flyToLocation(data.lon, data.lat, 11);
      }
    } catch (err) {
      setLookupResult(null);
      setLookupError(err instanceof Error ? err.message : String(err));
    } finally {
      setLookupLoading(false);
    }
  }

  function handleCopyMgrs(mgrs: string) {
    navigator.clipboard?.writeText(mgrs).catch(() => {});
    setCopiedMgrs(true);
    window.setTimeout(() => setCopiedMgrs(false), 1500);
  }

  const visibleCount = layerOrder.filter((id) => layers[id]?.visible).length;

  return (
    <div className="globe-stage">
      <div ref={containerRef} className="globe-canvas" />

      {/* Top-Left HUD: Shared Location / MGRS Search + Pick Mode Banner */}
      <div className="map-hud-top-left">
        <form className="map-search-bar" onSubmit={handleLookupSubmit}>
          <input
            type="text"
            className="form-control map-search-input"
            placeholder="Search place, address, or MGRS..."
            value={lookupQuery}
            onChange={(e) => setLookupQuery(e.target.value)}
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={lookupLoading}>
            {lookupLoading ? '...' : 'Go'}
          </button>
          {(lookupResult || lookupError) && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              title="Clear search"
              onClick={() => {
                setLookupResult(null);
                setLookupError(null);
                setLookupMarker(null);
              }}
            >
              ×
            </button>
          )}
        </form>

        {lookupError && <div className="map-search-popover alert-danger">{lookupError}</div>}

        {lookupResult && (
          <div className="map-search-popover">
            <div className="fw-bold mb-1">{lookupResult.address}</div>
            <div className="text-muted small">
              Lat: {lookupResult.lat.toFixed(5)} | Lon: {lookupResult.lon.toFixed(5)} | Alt:{' '}
              {lookupResult.altitude.toFixed(1)} m
            </div>
            <div className="map-search-mgrs-row">
              <code>{lookupResult.mgrs}</code>
              <button
                type="button"
                className="btn btn-secondary btn-xs"
                onClick={() => handleCopyMgrs(lookupResult.mgrs)}
              >
                {copiedMgrs ? 'Copied' : 'Copy MGRS'}
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-xs"
                onClick={() => flyToLocation(lookupResult.lon, lookupResult.lat, 11)}
              >
                Fly To
              </button>
            </div>
          </div>
        )}

        {pickRequest && (
          <div className="map-pick-banner">
            <span>
              Click on the 3D Globe to set <strong>{pickRequest.label}</strong>
            </span>
            <button type="button" className="btn btn-secondary btn-xs" onClick={cancelMapPick}>
              Cancel (Esc)
            </button>
          </div>
        )}
      </div>

      {/* Top-Right HUD (left of MapLibre nav controls): Layer Stack Manager */}
      <div className="map-hud-layer-stack">
        <button
          type="button"
          className="layer-stack-toggle"
          onClick={() => setLayerStackOpen((o) => !o)}
        >
          <span>
            Layers ({visibleCount}/{layerOrder.length})
          </span>
          <span>{layerStackOpen ? '▾' : '▸'}</span>
        </button>

        {layerStackOpen && (
          <div className="layer-stack-body">
            {layerOrder.length === 0 ? (
              <div className="text-muted small">No active layers yet.</div>
            ) : (
              <>
                {layerOrder.map((id) => {
                  const entry = layers[id];
                  if (!entry) return null;
                  const def = TOOL_BY_ID[id];
                  return (
                    <div key={id} className={`layer-row${entry.visible ? '' : ' layer-hidden'}`}>
                      <label className="layer-row-check">
                        <input
                          type="checkbox"
                          checked={entry.visible}
                          onChange={() => toggleLayerVisibility(id)}
                        />
                        <span className="layer-dot" style={{ backgroundColor: def.accent }} />
                        <span className="layer-name">
                          <span>{entry.label}</span>
                          {entry.summary && <span className="layer-summary">{entry.summary}</span>}
                        </span>
                      </label>
                      <div className="layer-row-actions">
                        <button
                          type="button"
                          className="icon-btn"
                          title={`Zoom to ${entry.label}`}
                          onClick={() => focusLayer(id)}
                        >
                          ◎
                        </button>
                        <button
                          type="button"
                          className="icon-btn"
                          title={`Remove ${entry.label} layer`}
                          onClick={() => removeLayer(id)}
                        >
                          ×
                        </button>
                      </div>
                    </div>
                  );
                })}
                {layerOrder.length > 1 && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-xs layer-clear-all"
                    onClick={clearAllLayers}
                  >
                    Clear all layers
                  </button>
                )}
              </>
            )}
          </div>
        )}
      </div>

      {/* Bottom-Left HUD (above scale bar): Projection, Terrain, & Cursor Readout */}
      <div className="map-hud-bottom-left">
        <div className="map-pill-group">
          <button
            type="button"
            className={`map-pill${projection === 'globe' ? ' active' : ''}`}
            onClick={() => setProjection('globe')}
          >
            3D Globe
          </button>
          <button
            type="button"
            className={`map-pill${projection === 'mercator' ? ' active' : ''}`}
            onClick={() => setProjection('mercator')}
          >
            Flat 3D
          </button>
        </div>

        <div className="map-pill-group">
          <button
            type="button"
            className={`map-pill${terrainExaggeration === 1 ? ' active' : ''}`}
            title="True 1x terrain elevation"
            onClick={() => setTerrainExaggeration(1)}
          >
            1× DEM
          </button>
          <button
            type="button"
            className={`map-pill${terrainExaggeration === 1.5 ? ' active' : ''}`}
            title="Balanced 1.5x terrain elevation"
            onClick={() => setTerrainExaggeration(1.5)}
          >
            1.5×
          </button>
          <button
            type="button"
            className={`map-pill${terrainExaggeration === 3 ? ' active' : ''}`}
            title="Exaggerated 3x terrain relief"
            onClick={() => setTerrainExaggeration(3)}
          >
            3×
          </button>
        </div>

        {cursorCoords && (
          <div className="map-coords-readout">
            {cursorCoords.lat.toFixed(4)}&deg;, {cursorCoords.lon.toFixed(4)}&deg;
          </div>
        )}
      </div>

      {mapError && <div className="map-error-banner">{mapError}</div>}

      <div className="map-attribution">
        <a href="https://maplibre.org/" target="_blank" rel="noopener noreferrer">
          MapLibre
        </a>{' '}
        |{' '}
        <a href="https://mapterhorn.com/attribution" target="_blank" rel="noopener noreferrer">
          &copy; Mapterhorn
        </a>{' '}
        |{' '}
        <a href="https://openfreemap.org/" target="_blank" rel="noopener noreferrer">
          OpenFreeMap
        </a>{' '}
        |{' '}
        <a href="https://www.openmaptiles.org/" target="_blank" rel="noopener noreferrer">
          &copy; OpenMapTiles
        </a>{' '}
        | Data from{' '}
        <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">
          OpenStreetMap
        </a>
      </div>
    </div>
  );
}
