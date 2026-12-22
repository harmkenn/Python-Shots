import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import type { GeoJSONFeatureCollection, PhysicsSample, TrajectoryPoint } from '../types';

export type ToolId =
  | 'deflection'
  | 'point-to-point'
  | 'polar'
  | 'afatds'
  | 'physics'
  | 'sun-grid'
  | 'sun-north'
  | 'celestial-grid'
  | 'celestial-north'
  | 'jadocs';

export type BottomTabId = 'afatds' | 'physics' | 'jadocs';

export interface ToolDefinition {
  id: ToolId;
  path: string;
  label: string;
  shortLabel: string;
  accent: string;
  hasBottomPanel?: boolean;
}

export const TOOL_DEFS: ToolDefinition[] = [
  { id: 'deflection', path: '/', label: 'Deflection', shortLabel: 'Deflection', accent: '#16a34a' },
  { id: 'point-to-point', path: '/b_points', label: 'Point to Point', shortLabel: 'Pt to Pt', accent: '#e32636' },
  { id: 'polar', path: '/c_polar', label: 'Polar Shot', shortLabel: 'Polar', accent: '#f97316' },
  { id: 'afatds', path: '/d_afatds', label: 'AFATDS', shortLabel: 'AFATDS', accent: '#38bdf8', hasBottomPanel: true },
  { id: 'physics', path: '/e_physics', label: 'Physics Shot', shortLabel: 'Physics', accent: '#a78bfa', hasBottomPanel: true },
  { id: 'sun-grid', path: '/f_sungrid', label: 'Sun Grid', shortLabel: 'Sun Grid', accent: '#f59e0b' },
  { id: 'sun-north', path: '/g_sunnorth', label: 'Sun North', shortLabel: 'Sun North', accent: '#fbbf24' },
  { id: 'celestial-grid', path: '/h_celgrid', label: 'Celestial Grid', shortLabel: 'Cel Grid', accent: '#c084fc' },
  { id: 'celestial-north', path: '/i_celnorth', label: 'Celestial North', shortLabel: 'Cel North', accent: '#818cf8' },
  { id: 'jadocs', path: '/j_jadocs', label: 'JADOCS', shortLabel: 'JADOCS', accent: '#3b82f6', hasBottomPanel: true },
];

export const TOOL_BY_ID: Record<ToolId, ToolDefinition> = Object.fromEntries(
  TOOL_DEFS.map((t) => [t.id, t]),
) as Record<ToolId, ToolDefinition>;

export function getToolByPath(pathname: string): ToolDefinition {
  return TOOL_DEFS.find((t) => t.path === pathname) ?? TOOL_DEFS[0];
}

export interface FlightPath3DConfig {
  id: string;
  points: [number, number, number, number][];
  launchCoordinate: [number, number];
  impactCoordinate: [number, number];
  modeledLaunchAltitude: number;
  modeledImpactAltitude: number;
  haloColor?: [number, number, number, number];
  coreColor?: [number, number, number, number];
}

export interface CameraHint {
  bounds?: [number, number][];
  anchorLon?: number;
  center?: [number, number];
  zoom?: number;
  pitch?: number;
  maxZoom?: number;
}

export interface ToolLayerEntry {
  toolId: ToolId;
  label: string;
  summary?: string;
  visible: boolean;
  geojson: GeoJSONFeatureCollection;
  flightPath?: FlightPath3DConfig | null;
  cameraHint?: CameraHint;
  updatedAt: number;
}

export interface CameraCommand {
  id: number;
  hint: CameraHint;
}

export interface BottomPanelsState {
  afatds?: {
    title: string;
    summary: string;
    trajectory: TrajectoryPoint[];
  };
  physics?: {
    title: string;
    summary: string;
    trajectory: TrajectoryPoint[];
    samples: PhysicsSample[];
    modelRange: number;
  };
  jadocs?: {
    message: string;
    columns: string[];
    rows: Record<string, string | number | null>[];
  };
}

export interface MapPickRequest {
  label: string;
  onPicked: (coords: { lat: number; lon: number; mgrs: string }) => void;
}

interface WorkspaceContextValue {
  layers: Partial<Record<ToolId, ToolLayerEntry>>;
  layerOrder: ToolId[];
  upsertLayer: (
    toolId: ToolId,
    payload: {
      summary?: string;
      geojson: GeoJSONFeatureCollection;
      flightPath?: FlightPath3DConfig | null;
      cameraHint?: CameraHint;
    },
    autoFocus?: boolean,
  ) => void;
  toggleLayerVisibility: (toolId: ToolId) => void;
  removeLayer: (toolId: ToolId) => void;
  clearAllLayers: () => void;
  focusLayer: (toolId: ToolId) => void;
  flyToLocation: (lon: number, lat: number, zoom?: number) => void;
  cameraCommand: CameraCommand | null;

  projection: 'globe' | 'mercator';
  setProjection: (proj: 'globe' | 'mercator') => void;
  terrainExaggeration: number;
  setTerrainExaggeration: (exag: number) => void;

  bottomPanels: BottomPanelsState;
  setBottomPanel: <K extends BottomTabId>(tab: K, data: BottomPanelsState[K], autoOpen?: boolean) => void;
  bottomDrawerOpen: boolean;
  setBottomDrawerOpen: (open: boolean) => void;
  activeBottomTab: BottomTabId | null;
  setActiveBottomTab: (tab: BottomTabId | null) => void;

  pickRequest: MapPickRequest | null;
  startMapPick: (label: string, onPicked: MapPickRequest['onPicked']) => void;
  cancelMapPick: () => void;

  lookupMarker: { lat: number; lon: number; label: string; mgrs: string } | null;
  setLookupMarker: (marker: { lat: number; lon: number; label: string; mgrs: string } | null) => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue | null>(null);

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [layers, setLayers] = useState<Partial<Record<ToolId, ToolLayerEntry>>>({});
  const [layerOrder, setLayerOrder] = useState<ToolId[]>([]);
  const [cameraCommand, setCameraCommand] = useState<CameraCommand | null>(null);

  const [projection, setProjection] = useState<'globe' | 'mercator'>('globe');
  const [terrainExaggeration, setTerrainExaggeration] = useState<number>(1.5);

  const [bottomPanels, setBottomPanels] = useState<BottomPanelsState>({});
  const [bottomDrawerOpen, setBottomDrawerOpen] = useState(false);
  const [activeBottomTab, setActiveBottomTab] = useState<BottomTabId | null>(null);

  const [pickRequest, setPickRequest] = useState<MapPickRequest | null>(null);
  const [lookupMarker, setLookupMarker] = useState<{
    lat: number;
    lon: number;
    label: string;
    mgrs: string;
  } | null>(null);

  const issueCamera = useCallback((hint: CameraHint) => {
    setCameraCommand({ id: Date.now() + Math.random(), hint });
  }, []);

  const upsertLayer = useCallback(
    (
      toolId: ToolId,
      payload: {
        summary?: string;
        geojson: GeoJSONFeatureCollection;
        flightPath?: FlightPath3DConfig | null;
        cameraHint?: CameraHint;
      },
      autoFocus = true,
    ) => {
      const def = TOOL_BY_ID[toolId];
      setLayers((prev) => {
        const existing = prev[toolId];
        return {
          ...prev,
          [toolId]: {
            toolId,
            label: def.label,
            summary: payload.summary,
            visible: existing ? existing.visible : true,
            geojson: payload.geojson,
            flightPath: payload.flightPath ?? null,
            cameraHint: payload.cameraHint,
            updatedAt: Date.now(),
          },
        };
      });
      setLayerOrder((prev) => (prev.includes(toolId) ? prev : [...prev, toolId]));
      if (autoFocus && payload.cameraHint) {
        issueCamera(payload.cameraHint);
      }
    },
    [issueCamera],
  );

  const toggleLayerVisibility = useCallback((toolId: ToolId) => {
    setLayers((prev) => {
      const current = prev[toolId];
      if (!current) return prev;
      return {
        ...prev,
        [toolId]: { ...current, visible: !current.visible },
      };
    });
  }, []);

  const removeLayer = useCallback((toolId: ToolId) => {
    setLayers((prev) => {
      const next = { ...prev };
      delete next[toolId];
      return next;
    });
    setLayerOrder((prev) => prev.filter((id) => id !== toolId));
  }, []);

  const clearAllLayers = useCallback(() => {
    setLayers({});
    setLayerOrder([]);
    setLookupMarker(null);
  }, []);

  const focusLayer = useCallback(
    (toolId: ToolId) => {
      setLayers((prev) => {
        const target = prev[toolId];
        if (!target) return prev;
        if (target.cameraHint) {
          issueCamera(target.cameraHint);
        }
        if (!target.visible) {
          return { ...prev, [toolId]: { ...target, visible: true } };
        }
        return prev;
      });
    },
    [issueCamera],
  );

  const flyToLocation = useCallback(
    (lon: number, lat: number, zoom = 10) => {
      issueCamera({ center: [lon, lat], zoom, pitch: 40 });
    },
    [issueCamera],
  );

  const setBottomPanel = useCallback(
    <K extends BottomTabId>(tab: K, data: BottomPanelsState[K], autoOpen = true) => {
      setBottomPanels((prev) => ({ ...prev, [tab]: data }));
      if (data) {
        setActiveBottomTab(tab);
        if (autoOpen) {
          setBottomDrawerOpen(true);
        }
      }
    },
    [],
  );

  const startMapPick = useCallback((label: string, onPicked: MapPickRequest['onPicked']) => {
    setPickRequest({ label, onPicked });
  }, []);

  const cancelMapPick = useCallback(() => {
    setPickRequest(null);
  }, []);

  const value = useMemo<WorkspaceContextValue>(
    () => ({
      layers,
      layerOrder,
      upsertLayer,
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
      bottomPanels,
      setBottomPanel,
      bottomDrawerOpen,
      setBottomDrawerOpen,
      activeBottomTab,
      setActiveBottomTab,
      pickRequest,
      startMapPick,
      cancelMapPick,
      lookupMarker,
      setLookupMarker,
    }),
    [
      layers,
      layerOrder,
      upsertLayer,
      toggleLayerVisibility,
      removeLayer,
      clearAllLayers,
      focusLayer,
      flyToLocation,
      cameraCommand,
      projection,
      terrainExaggeration,
      bottomPanels,
      setBottomPanel,
      bottomDrawerOpen,
      activeBottomTab,
      pickRequest,
      startMapPick,
      cancelMapPick,
      lookupMarker,
    ],
  );

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}

export function useWorkspace(): WorkspaceContextValue {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error('useWorkspace must be used within WorkspaceProvider');
  return ctx;
}
