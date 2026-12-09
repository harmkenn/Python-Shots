export interface GeoJSONFeature {
  type: 'Feature';
  properties: Record<string, unknown>;
  geometry: {
    type: 'Point' | 'LineString' | 'MultiLineString';
    coordinates: number[] | number[][] | number[][][];
  };
}

export interface GeoJSONFeatureCollection {
  type: 'FeatureCollection';
  features: GeoJSONFeature[];
}

export interface LookupResult {
  address: string;
  lat: number;
  lon: number;
  mgrs: string;
  altitude: number;
}

export interface LL2MGRSResult {
  utm: string;
  mgrs: string;
  impact_utm: string;
  impact_mgrs: string;
}

export interface MGRS2LLResult {
  utm: string;
  lat: number;
  lon: number;
  elevation: number;
}

export interface DeflectionResponse {
  start: { utm: string; lat: number; lon: number };
  end: { utm: string; lat: number; lon: number };
  distance_m: number;
  bearing_deg: number;
  azimuth_mils: number;
  deflection_mils: number;
  center: [number, number];
  overlays: GeoJSONFeatureCollection;
}

export interface PointToPointResponse {
  launch: { utm: string; lat: number; lon: number };
  impact: { utm: string; lat: number; lon: number };
  distance_m: number;
  launch_bearing_deg: number;
  launch_azimuth_mils: number;
  impact_bearing_deg: number;
  impact_azimuth_mils: number;
  overlays: GeoJSONFeatureCollection;
}

export interface PolarResponse {
  launch: { lat: number; lon: number };
  impact: { lat: number; lon: number; mgrs: string };
  distance_m: number;
  launch_bearing_deg: number;
  launch_azimuth_mils: number;
  impact_bearing_deg: number;
  impact_azimuth_mils: number;
  center: [number, number];
  zoom: number;
  overlays: GeoJSONFeatureCollection;
}

export interface TrajectoryPoint {
  time?: number;
  distance: number;
  height: number;
}

export interface AfatdsResponse {
  range_m: number;
  launch_bearing_deg: number;
  launch_azimuth_mils: number;
  max_ord_m: number;
  time_of_flight_s: number;
  qe_mils: number;
  deflection_mils: number;
  drift_mils: number;
  final_velocity_ms: number;
  final_qe_mils: number;
  launch: [number, number];
  impact: [number, number];
  launch_altitude: number;
  impact_altitude: number;
  overlays: GeoJSONFeatureCollection;
  flight_path: [number, number, number, number][];
  trajectory: TrajectoryPoint[];
}

export interface PhysicsSample {
  t2: number | null;
  x2: number | null;
  y2: number | null;
  z2: number | null;
  v2: number | null;
  qe2: number | null;
}

export interface PhysicsResponse {
  model_range_m: number;
  max_ordinate_m: number;
  time_of_flight_s: number;
  launch_angle_deg: number;
  launch_angle_mils: number;
  drift_mils: number;
  deflection_mils: number;
  drift_distance_m: number;
  final_velocity_ms: number;
  final_qe_mils: number;
  launch: { lat: number; lon: number; altitude: number };
  impact: { lat: number; lon: number; mgrs: string };
  overlays: GeoJSONFeatureCollection;
  flight_path: [number, number, number, number][];
  trajectory: TrajectoryPoint[];
  samples: PhysicsSample[];
}

export interface SubpointMapData {
  geojson: GeoJSONFeatureCollection;
  center: [number, number];
  bounds: [number, number][];
  zoom: number;
}

export interface SunGridResponse {
  utc_time: string;
  subsolar: { lat: number; lon: number; mgrs: string };
  observer: { lat: number; lon: number; mgrs: string };
  distance_m: number;
  azimuth_to_sun_deg: number;
  map: SubpointMapData;
}

export interface SunNorthResponse {
  utc_time: string;
  subsolar: { lat: number; lon: number; mgrs: string };
  observer: { lat: number; lon: number; mgrs: string };
  distance_m: number;
  azimuth_to_sun_deg: number;
  elevation_to_sun_deg: number;
  map: SubpointMapData;
}

export interface CelestialGridResponse {
  utc_time: string;
  object_name: string;
  body_azimuth_deg: number;
  body_altitude_deg: number;
  sub_celestial: { lat: number; lon: number; mgrs: string };
  observer: { lat: number; lon: number; mgrs: string };
  distance_m: number;
  bearing_to_object_deg: number;
  map: SubpointMapData;
}

export interface CelestialNorthResponse {
  utc_time: string;
  object_name: string;
  azimuth_deg: number;
  altitude_deg: number;
  observer: { lat: number; lon: number; mgrs: string };
  sub_celestial: { lat: number; lon: number; mgrs: string };
  distance_m: number;
  map: SubpointMapData;
}

export interface JadocsUploadResponse {
  filename: string;
  sheets: string[];
  selected_sheet: string | null;
  columns_by_sheet: Record<string, string[]>;
  row_count: number;
  guessed: {
    name_col: string | null;
    description_col: string | null;
    type_col: string | null;
    lat_col: string | null;
    lon_col: string | null;
  };
}

export interface JadocsProcessResponse {
  message: string;
  impact: [number, number];
  geojson: GeoJSONFeatureCollection;
  columns: string[];
  rows: Record<string, string | number | null>[];
}

export const CELESTIAL_OBJECTS = [
  'the Sun',
  'the Moon',
  'Polaris',
  'Mercury',
  'Venus',
  'Mars',
  'Jupiter',
  'Saturn',
  'Uranus',
  'Neptune',
] as const;
