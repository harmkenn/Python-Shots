import { useEffect, useRef, useState } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import type { GeoJSONFeatureCollection } from '../types';

export type MapMode =
  | 'deflection'
  | 'point-to-point'
  | 'polar'
  | 'afatds'
  | 'physics'
  | 'geojson'
  | 'jadocs';

export interface FlightPath3DConfig {
  points: [number, number, number, number][];
  launchCoordinate: [number, number];
  impactCoordinate: [number, number];
  modeledLaunchAltitude: number;
  modeledImpactAltitude: number;
}

interface TacticalMapProps {
  mode: MapMode;
  data: GeoJSONFeatureCollection | null;
  center?: [number, number];
  zoom?: number;
  pitch?: number;
  bounds?: [number, number][];
  height?: string;
  loading?: boolean;
  preview?: boolean;
  flightPath?: FlightPath3DConfig | null;
  title?: string;
}

const EMPTY_FC: GeoJSONFeatureCollection = {
  type: 'FeatureCollection',
  features: [],
};

interface CustomFlightLayer extends maplibregl.CustomLayerInterface {
  setFlightConfig: (config: FlightPath3DConfig | null) => void;
}

function createFlightPathLayer(id: string): CustomFlightLayer {
  let glRef: WebGL2RenderingContext | null = null;
  let mapRef: maplibregl.Map | null = null;
  let program: WebGLProgram | null = null;
  let buffer: WebGLBuffer | null = null;
  let vertexCount = 0;
  let lastOffsets: [number, number] | null = null;
  let config: FlightPath3DConfig | null = null;

  function updatePositions(launchOffset: number, impactOffset: number) {
    if (!glRef || !buffer || !config || config.points.length < 2) {
      vertexCount = 0;
      return;
    }
    const pts = config.points;
    const mapPoints = pts.map(([lon, lat, altitude, pathProgress], index) => {
      const progress = Number.isFinite(pathProgress)
        ? pathProgress
        : index / Math.max(pts.length - 1, 1);
      const groundOffset = launchOffset + (impactOffset - launchOffset) * progress;
      const adjusted = maplibregl.MercatorCoordinate.fromLngLat(
        [lon, lat],
        altitude + groundOffset,
      );
      return [adjusted.x, adjusted.y, adjusted.z];
    });
    const positions = mapPoints.flatMap((point, index) => {
      const previous = mapPoints[Math.max(0, index - 1)];
      const next = mapPoints[Math.min(mapPoints.length - 1, index + 1)];
      return [-1, 1].flatMap((side) => [...previous, ...point, ...next, side]);
    });
    vertexCount = pts.length;
    glRef.bindBuffer(glRef.ARRAY_BUFFER, buffer);
    glRef.bufferData(glRef.ARRAY_BUFFER, new Float32Array(positions), glRef.STATIC_DRAW);
    glRef.bindBuffer(glRef.ARRAY_BUFFER, null);
  }

  return {
    id,
    type: 'custom',
    renderingMode: '3d',
    setFlightConfig(nextConfig: FlightPath3DConfig | null) {
      config = nextConfig;
      lastOffsets = null;
      if (glRef && buffer) {
        updatePositions(0, 0);
        mapRef?.triggerRepaint();
      }
    },
    onAdd(map, gl) {
      mapRef = map;
      glRef = gl as WebGL2RenderingContext;
      const vertex = `#version 300 es
        in vec3 a_prev; in vec3 a_curr; in vec3 a_next; in float a_side;
        uniform mat4 u_matrix; uniform vec2 u_resolution; uniform float u_width;
        void main() {
          vec4 prev = u_matrix * vec4(a_prev, 1.0);
          vec4 curr = u_matrix * vec4(a_curr, 1.0);
          vec4 next = u_matrix * vec4(a_next, 1.0);
          vec2 p0 = prev.xy / prev.w; vec2 p1 = curr.xy / curr.w; vec2 p2 = next.xy / next.w;
          vec2 v0 = p1 - p0; vec2 v1 = p2 - p1;
          float len0 = length(v0); float len1 = length(v1);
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
        out vec4 color;
        void main() { color = u_color; }`;

      const compile = (type: number, source: string) => {
        const shader = glRef!.createShader(type)!;
        glRef!.shaderSource(shader, source);
        glRef!.compileShader(shader);
        if (!glRef!.getShaderParameter(shader, glRef!.COMPILE_STATUS)) {
          throw new Error(glRef!.getShaderInfoLog(shader) || 'Shader compile error');
        }
        return shader;
      };

      program = glRef.createProgram()!;
      glRef.attachShader(program, compile(glRef.VERTEX_SHADER, vertex));
      glRef.attachShader(program, compile(glRef.FRAGMENT_SHADER, fragment));
      glRef.linkProgram(program);
      if (!glRef.getProgramParameter(program, glRef.LINK_STATUS)) {
        throw new Error(glRef.getProgramInfoLog(program) || 'Program link error');
      }
      buffer = glRef.createBuffer();
      if (config && config.points.length > 1) {
        updatePositions(0, 0);
      }
    },
    render(gl, options) {
      if (!program || !buffer || !config || vertexCount < 2 || !mapRef) return;
      const gl2 = gl as WebGL2RenderingContext;
      const launchGround = mapRef.queryTerrainElevation(config.launchCoordinate);
      const impactGround = mapRef.queryTerrainElevation(config.impactCoordinate);
      if (
        launchGround !== null &&
        impactGround !== null &&
        Number.isFinite(launchGround) &&
        Number.isFinite(impactGround)
      ) {
        const launchOffset = launchGround - Number(config.modeledLaunchAltitude || 0);
        const impactOffset = impactGround - Number(config.modeledImpactAltitude || 0);
        if (
          lastOffsets === null ||
          Math.abs(launchOffset - lastOffsets[0]) > 0.5 ||
          Math.abs(impactOffset - lastOffsets[1]) > 0.5
        ) {
          updatePositions(launchOffset, impactOffset);
          lastOffsets = [launchOffset, impactOffset];
        }
      }

      const matrix = options.defaultProjectionData?.mainMatrix ?? options.modelViewProjectionMatrix;
      if (!matrix) return;

      gl2.useProgram(program);
      gl2.uniformMatrix4fv(gl2.getUniformLocation(program, 'u_matrix'), false, matrix);
      gl2.uniform2f(
        gl2.getUniformLocation(program, 'u_resolution'),
        gl2.drawingBufferWidth,
        gl2.drawingBufferHeight,
      );
      gl2.bindBuffer(gl2.ARRAY_BUFFER, buffer);
      const stride = 10 * Float32Array.BYTES_PER_ELEMENT;
      const attributes: [string, number, number][] = [
        ['a_prev', 3, 0],
        ['a_curr', 3, 3],
        ['a_next', 3, 6],
        ['a_side', 1, 9],
      ];
      for (const [name, size, offset] of attributes) {
        const loc = gl2.getAttribLocation(program, name);
        if (loc >= 0) {
          gl2.enableVertexAttribArray(loc);
          gl2.vertexAttribPointer(loc, size, gl2.FLOAT, false, stride, offset * Float32Array.BYTES_PER_ELEMENT);
        }
      }
      gl2.enable(gl2.DEPTH_TEST);
      gl2.depthFunc(gl2.LEQUAL);
      const colorLoc = gl2.getUniformLocation(program, 'u_color');
      const widthLoc = gl2.getUniformLocation(program, 'u_width');
      gl2.uniform4f(colorLoc, 1, 1, 1, 1);
      gl2.uniform1f(widthLoc, 10);
      gl2.drawArrays(gl2.TRIANGLE_STRIP, 0, vertexCount * 2);
      gl2.uniform4f(colorLoc, 0, 0, 0, 1);
      gl2.uniform1f(widthLoc, 6);
      gl2.drawArrays(gl2.TRIANGLE_STRIP, 0, vertexCount * 2);

      for (const [name] of attributes) {
        const loc = gl2.getAttribLocation(program, name);
        if (loc >= 0) gl2.disableVertexAttribArray(loc);
      }
      gl2.bindBuffer(gl2.ARRAY_BUFFER, null);
      gl2.useProgram(null);
    },
    onRemove() {
      if (glRef) {
        if (buffer) glRef.deleteBuffer(buffer);
        if (program) glRef.deleteProgram(program);
      }
      glRef = null;
      mapRef = null;
      buffer = null;
      program = null;
    },
  };
}

function fitAntimeridianMultiLines(
  map: maplibregl.Map,
  fc: GeoJSONFeatureCollection,
  anchorKind: string,
  padding: number,
  maxZoom: number,
  pitch: number,
) {
  const anchorFeature = fc.features.find((f) => f.properties?.kind === anchorKind);
  if (!anchorFeature || anchorFeature.geometry.type !== 'Point') return;
  const anchorLon = (anchorFeature.geometry.coordinates as number[])[0];
  const extent = fc.features
    .filter((f) => f.geometry.type === 'MultiLineString')
    .flatMap((f) => {
      let prevLon = anchorLon;
      return (f.geometry.coordinates as number[][][]).flat().map(([lon, lat]) => {
        let adjLon = lon;
        while (adjLon - prevLon > 180) adjLon -= 360;
        while (adjLon - prevLon < -180) adjLon += 360;
        prevLon = adjLon;
        return [adjLon, lat] as [number, number];
      });
    });
  if (extent.length === 0) return;
  const bounds = extent.reduce(
    (box, coord) => box.extend(coord),
    new maplibregl.LngLatBounds(extent[0], extent[0]),
  );
  map.fitBounds(bounds, { padding, maxZoom, pitch, duration: 0 });
}

export function TacticalMap({
  mode,
  data,
  center = [0, 15],
  zoom = 5,
  pitch = 40,
  bounds,
  height = '560px',
  loading = false,
  preview = false,
  flightPath = null,
  title = 'Interactive tactical map',
}: TacticalMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const flightLayerRef = useRef<CustomFlightLayer | null>(null);
  const loadedRef = useRef(false);
  const [mapError, setMapError] = useState<string | null>(null);

  const latestProps = useRef({ data, center, zoom, pitch, bounds, preview, flightPath, mode });
  latestProps.current = { data, center, zoom, pitch, bounds, preview, flightPath, mode };

  function syncDataToMap(map: maplibregl.Map) {
    const props = latestProps.current;
    const fc = props.data ?? EMPTY_FC;
    const source = map.getSource('tactical-data') as maplibregl.GeoJSONSource | undefined;
    if (source) {
      source.setData(fc as unknown as GeoJSON.FeatureCollection);
    }

    if (flightLayerRef.current) {
      flightLayerRef.current.setFlightConfig(props.flightPath ?? null);
    }

    if (!props.data || props.data.features.length === 0) {
      return;
    }

    if (props.mode === 'deflection') {
      fitAntimeridianMultiLines(map, props.data, 'start', 55, 12, 45);
    } else if (props.mode === 'point-to-point') {
      fitAntimeridianMultiLines(map, props.data, 'launch', 70, 12, 45);
    } else if (props.mode === 'polar') {
      map.jumpTo({
        center: props.center,
        zoom: props.zoom,
        pitch: 40,
      });
    } else if (props.mode === 'afatds') {
      fitAntimeridianMultiLines(map, props.data, 'launch', 55, 12, 45);
    } else if (props.mode === 'physics') {
      const launchF = props.data.features.find((f) => f.properties?.kind === 'launch');
      const impactF = props.data.features.find((f) => f.properties?.kind === 'impact');
      if (launchF && impactF && launchF.geometry.type === 'Point' && impactF.geometry.type === 'Point') {
        const lc = launchF.geometry.coordinates as [number, number];
        const ic = impactF.geometry.coordinates as [number, number];
        const box = new maplibregl.LngLatBounds(lc, lc).extend(ic);
        map.fitBounds(box, { padding: 70, maxZoom: 13, pitch: 45, duration: 0 });
      }
    } else if (props.mode === 'geojson') {
      if (props.bounds && props.bounds.length > 1) {
        const c = props.center;
        const box = new maplibregl.LngLatBounds(c, c);
        for (const [lon, lat] of props.bounds) {
          const wrappedLon = c[0] + ((((lon - c[0]) + 540) % 360) - 180);
          box.extend([wrappedLon, lat]);
        }
        map.fitBounds(box, { padding: 45, maxZoom: 14, pitch: props.pitch, duration: 0 });
      }
    } else if (props.mode === 'jadocs') {
      if (props.preview) {
        map.jumpTo({ center: props.center, zoom: 8, pitch: 30 });
      } else if (props.data.features.length > 1) {
        const impactCoord = props.center;
        const box = new maplibregl.LngLatBounds(impactCoord, impactCoord);
        for (const f of props.data.features) {
          if (f.geometry.type !== 'Point') continue;
          const [lon, lat] = f.geometry.coordinates as [number, number];
          const wrappedLon = impactCoord[0] + ((((lon - impactCoord[0]) + 540) % 360) - 180);
          box.extend([wrappedLon, lat]);
        }
        map.fitBounds(box, { padding: 45, maxZoom: 14, pitch: 40, duration: 0 });
      }
    }
  }

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const useGlobe = mode === 'deflection' || mode === 'point-to-point' || mode === 'polar';
    const exaggeration = useGlobe ? 3.0 : 1.0;

    const map = new maplibregl.Map({
      container,
      style: 'https://tiles.openfreemap.org/styles/liberty',
      center,
      zoom,
      pitch,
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
      if (useGlobe) {
        try {
          map.setProjection({ type: 'globe' });
        } catch {
          // ignore if projection unavailable
        }
      }

      map.addSource('tactical-dem', {
        type: 'raster-dem',
        url: 'https://tiles.mapterhorn.com/tilejson.json',
      });
      const firstLabel = map.getStyle().layers.find((l) => l.type === 'symbol');
      map.addLayer(
        {
          id: 'tactical-hillshade',
          type: 'hillshade',
          source: 'tactical-dem',
          paint: { 'hillshade-exaggeration': 0.35 },
        },
        firstLabel?.id,
      );
      map.setTerrain({ source: 'tactical-dem', exaggeration });
      map.setSky({
        'sky-color': '#081522',
        'sky-horizon-blend': 0.35,
        'atmosphere-blend': 0.8,
      });

      map.addSource('tactical-data', {
        type: 'geojson',
        data: (latestProps.current.data ?? EMPTY_FC) as unknown as GeoJSON.FeatureCollection,
      });

      if (mode === 'deflection') {
        map.addLayer({
          id: 'def-range',
          type: 'line',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], 'range'],
          paint: { 'line-color': '#14833b', 'line-width': 2, 'line-opacity': 0.8 },
        });
        map.addLayer({
          id: 'def-azimuth',
          type: 'line',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], 'azimuth'],
          paint: { 'line-color': '#1976d2', 'line-width': 3 },
        });
        map.addLayer({
          id: 'def-gtl',
          type: 'line',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], 'gtl'],
          paint: { 'line-color': '#e32636', 'line-width': 3 },
        });
        map.addLayer({
          id: 'def-points',
          type: 'circle',
          source: 'tactical-data',
          filter: ['in', ['get', 'kind'], ['literal', ['start', 'end']]],
          paint: {
            'circle-radius': 8,
            'circle-color': ['match', ['get', 'kind'], 'start', '#16803c', '#d62828'],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          },
        });
        map.addLayer({
          id: 'def-labels',
          type: 'symbol',
          source: 'tactical-data',
          filter: ['in', ['get', 'kind'], ['literal', ['start', 'end']]],
          layout: {
            'text-field': ['get', 'label'],
            'text-offset': [0, 1.2],
            'text-size': 13,
            'text-allow-overlap': true,
          },
          paint: { 'text-color': '#111827', 'text-halo-color': '#fff', 'text-halo-width': 1.5 },
        });
      } else if (mode === 'point-to-point' || mode === 'polar') {
        const lineKind = mode === 'point-to-point' ? 'route' : 'trajectory';
        map.addLayer({
          id: 'p2p-line',
          type: 'line',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], lineKind],
          paint: { 'line-color': '#e32636', 'line-width': 4, 'line-opacity': 0.95 },
        });
        map.addLayer({
          id: 'p2p-points',
          type: 'circle',
          source: 'tactical-data',
          filter: ['!=', ['get', 'kind'], lineKind],
          paint: {
            'circle-radius': mode === 'polar' ? 8 : 7,
            'circle-color': ['match', ['get', 'kind'], 'launch', '#16a34a', '#dc2626'],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          },
        });
        map.addLayer({
          id: 'p2p-labels',
          type: 'symbol',
          source: 'tactical-data',
          filter: ['!=', ['get', 'kind'], lineKind],
          layout: {
            'text-field': ['get', 'label'],
            'text-offset': [0, 1.2],
            'text-size': 13,
            'text-allow-overlap': true,
          },
          paint: { 'text-color': '#111827', 'text-halo-color': '#fff', 'text-halo-width': 1.5 },
        });
      } else if (mode === 'afatds' || mode === 'physics') {
        if (mode === 'afatds') {
          map.addLayer({
            id: 'af-range',
            type: 'line',
            source: 'tactical-data',
            filter: ['==', ['get', 'kind'], 'range'],
            paint: { 'line-color': '#dc2626', 'line-width': 2, 'line-opacity': 0.75 },
          });
          map.addLayer({
            id: 'af-lay',
            type: 'line',
            source: 'tactical-data',
            filter: ['==', ['get', 'kind'], 'lay'],
            paint: { 'line-color': '#1976d2', 'line-width': 3 },
          });
          map.addLayer({
            id: 'af-gtl',
            type: 'line',
            source: 'tactical-data',
            filter: ['==', ['get', 'kind'], 'gtl'],
            paint: { 'line-color': '#e32636', 'line-width': 3 },
          });
        } else {
          map.addLayer({
            id: 'ep-ground-track',
            type: 'line',
            source: 'tactical-data',
            filter: ['==', ['get', 'kind'], 'ground-track'],
            paint: { 'line-color': '#e32636', 'line-width': 2, 'line-dasharray': [2, 2] },
          });
        }

        const flightLayer = createFlightPathLayer('tactical-flight-path');
        flightLayerRef.current = flightLayer;
        map.addLayer(flightLayer);

        map.addLayer({
          id: 'shot-points',
          type: 'circle',
          source: 'tactical-data',
          filter: ['in', ['get', 'kind'], ['literal', ['launch', 'impact']]],
          paint: {
            'circle-radius': 8,
            'circle-color': ['match', ['get', 'kind'], 'launch', '#16803c', '#d62828'],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          },
        });
        map.addLayer({
          id: 'shot-labels',
          type: 'symbol',
          source: 'tactical-data',
          filter: ['in', ['get', 'kind'], ['literal', ['launch', 'impact']]],
          layout: {
            'text-field': ['get', 'label'],
            'text-offset': [0, 1.2],
            'text-size': mode === 'afatds' ? 13 : 12,
            'text-allow-overlap': true,
          },
          paint: { 'text-color': '#111827', 'text-halo-color': '#fff', 'text-halo-width': 1.5 },
        });
        map.on('click', (event) => {
          new maplibregl.Popup()
            .setLngLat(event.lngLat)
            .setText(`${event.lngLat.lat.toFixed(5)}, ${event.lngLat.lng.toFixed(5)}`)
            .addTo(map);
        });
      } else if (mode === 'geojson') {
        map.addLayer({
          id: 'map-lines',
          type: 'line',
          source: 'tactical-data',
          filter: ['==', ['geometry-type'], 'LineString'],
          paint: {
            'line-color': ['coalesce', ['get', 'color'], '#e32636'],
            'line-width': ['coalesce', ['get', 'width'], 3],
            'line-opacity': 0.9,
          },
        });
        map.addLayer({
          id: 'map-points',
          type: 'circle',
          source: 'tactical-data',
          filter: ['==', ['geometry-type'], 'Point'],
          paint: {
            'circle-radius': ['coalesce', ['get', 'radius'], 8],
            'circle-color': ['coalesce', ['get', 'color'], '#1976d2'],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          },
        });
        map.addLayer({
          id: 'map-labels',
          type: 'symbol',
          source: 'tactical-data',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['has', 'label']],
          layout: {
            'text-field': ['get', 'label'],
            'text-offset': [0, 1.2],
            'text-size': 12,
            'text-allow-overlap': true,
          },
          paint: { 'text-color': '#111827', 'text-halo-color': '#fff', 'text-halo-width': 1.5 },
        });
        map.on('mouseenter', 'map-points', () => {
          map.getCanvas().style.cursor = 'pointer';
        });
        map.on('mouseleave', 'map-points', () => {
          map.getCanvas().style.cursor = '';
        });
        map.on('click', (event) => {
          const hits = map.queryRenderedFeatures(event.point, {
            layers: ['map-points', 'map-lines'],
          });
          const feature = hits.find(
            (item) => item.properties && (item.properties.popup || item.properties.label),
          );
          const text = feature
            ? String(feature.properties.popup || feature.properties.label)
            : `${event.lngLat.lat.toFixed(5)}, ${event.lngLat.lng.toFixed(5)}`;
          new maplibregl.Popup().setLngLat(event.lngLat).setText(text).addTo(map);
        });
      } else if (mode === 'jadocs') {
        map.addLayer({
          id: 'jd-location-points',
          type: 'circle',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], 'location'],
          paint: {
            'circle-radius': 5,
            'circle-color': '#1976d2',
            'circle-opacity': 0.9,
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 1.25,
          },
        });
        map.addLayer({
          id: 'jd-impact-point',
          type: 'circle',
          source: 'tactical-data',
          filter: ['==', ['get', 'kind'], 'impact'],
          paint: {
            'circle-radius': 9,
            'circle-color': '#d62828',
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          },
        });
        map.on('mouseenter', 'jd-location-points', (event) => {
          map.getCanvas().style.cursor = 'pointer';
          const feature = event.features?.[0];
          if (feature) {
            hoverPopup
              .setLngLat(event.lngLat)
              .setText(String(feature.properties?.label || 'Location'))
              .addTo(map);
          }
        });
        map.on('mousemove', 'jd-location-points', (event) => {
          const feature = event.features?.[0];
          if (feature) {
            hoverPopup
              .setLngLat(event.lngLat)
              .setText(String(feature.properties?.label || 'Location'));
          }
        });
        map.on('mouseleave', 'jd-location-points', () => {
          map.getCanvas().style.cursor = '';
          hoverPopup.remove();
        });
        map.on('click', 'jd-location-points', (event) => {
          const feature = event.features?.[0];
          if (feature) {
            new maplibregl.Popup()
              .setLngLat(event.lngLat)
              .setText(String(feature.properties?.details || feature.properties?.label || 'Location'))
              .addTo(map);
          }
        });
        map.on('click', 'jd-impact-point', (event) => {
          new maplibregl.Popup().setLngLat(event.lngLat).setText('Impact Point').addTo(map);
        });
      }

      loadedRef.current = true;
      syncDataToMap(map);
    });

    map.on('error', (event) => {
      const source = (event as { sourceId?: string }).sourceId || 'map';
      const detail = event.error?.message ? `: ${event.error.message}` : '';
      setMapError((prev) => prev ?? `${source} could not load${detail}`);
    });

    return () => {
      loadedRef.current = false;
      flightLayerRef.current = null;
      hoverPopup.remove();
      map.remove();
      mapRef.current = null;
    };
  }, [mode]);

  useEffect(() => {
    if (loadedRef.current && mapRef.current) {
      syncDataToMap(mapRef.current);
    }
  }, [data, center, zoom, pitch, bounds, preview, flightPath]);

  return (
    <div className="map-wrapper" style={{ height }} aria-label={title}>
      <div ref={containerRef} className="map-canvas" />
      {loading && <div className="map-loading-badge">Calculating...</div>}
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
