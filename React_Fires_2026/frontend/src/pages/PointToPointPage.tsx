import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { extractBounds, styleGeoJSON } from '../utils/mapLayers';
import type { PointToPointResponse } from '../types';

const DEFAULT_LAUNCH_MGRS = '12RWU1059022575';
const DEFAULT_IMPACT_MGRS = '31UDQ5248411718';

export function PointToPointPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, startMapPick } = useWorkspace();

  const [launchMgrs, setLaunchMgrs] = useState(DEFAULT_LAUNCH_MGRS);
  const [impactMgrs, setImpactMgrs] = useState(DEFAULT_IMPACT_MGRS);
  const [result, setResult] = useState<PointToPointResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dLaunch = useDebouncedValue(launchMgrs, 250);
  const dImpact = useDebouncedValue(impactMgrs, 250);

  useEffect(() => {
    if (!dLaunch.trim() || !dImpact.trim()) {
      setResult(null);
      setError('Enter both MGRS coordinates.');
      return;
    }

    const controller = new AbortController();
    apiPost<PointToPointResponse>(
      '/api/point-to-point',
      { launch_mgrs: dLaunch.trim(), impact_mgrs: dImpact.trim() },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
        const styled = styleGeoJSON(data.overlays, 'point-to-point', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'route') {
            return {
              strokeColor: '#e32636',
              strokeWidth: 4,
              strokeOpacity: 0.95,
              popup: `Point-to-Point Route\nDistance: ${data.distance_m.toLocaleString()} m\nAzimuth: ${data.launch_azimuth_mils.toFixed(1)} mils`,
            };
          }
          if (kind === 'launch') {
            return {
              pointColor: '#16a34a',
              pointRadius: 7,
              pointCategory: 'major',
              label: 'Launch Point',
              popup: `Launch Point\nMGRS: ${dLaunch.trim()}`,
            };
          }
          return {
            pointColor: '#dc2626',
            pointRadius: 7,
            pointCategory: 'major',
            label: 'Impact Point',
            popup: `Impact Point\nMGRS: ${dImpact.trim()}`,
          };
        });

        upsertLayer(
          'point-to-point',
          {
            summary: `${(data.distance_m / 1000).toFixed(1)} km · ${data.launch_azimuth_mils.toFixed(0)} mils`,
            geojson: styled,
            cameraHint: {
              bounds: extractBounds(styled),
              anchorLon: data.launch.lon,
              maxZoom: 12,
              pitch: 35,
            },
          },
          isActive,
        );
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setError(err instanceof Error ? err.message : String(err));
      });

    return () => controller.abort();
  }, [dLaunch, dImpact, upsertLayer]);

  return (
    <div className="col-stack">
      <div className="card">
        <div className="card-header">Point coordinates</div>
        <div className="card-body">
          <div className="mb-1">
            <label className="form-label" htmlFor="p2p-launch">Launch Point (MGRS)</label>
            <div className="input-group">
              <input
                id="p2p-launch"
                type="text"
                className="form-control"
                value={launchMgrs}
                onChange={(e) => setLaunchMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Pt-to-Pt Launch Point', (c) => setLaunchMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          <div className="text-muted small mb-2">
            {result && `Launch (LL): ${result.launch.lat.toFixed(5)}, ${result.launch.lon.toFixed(5)}`}
          </div>

          <div className="mb-1">
            <label className="form-label" htmlFor="p2p-impact">Impact Point (MGRS)</label>
            <div className="input-group">
              <input
                id="p2p-impact"
                type="text"
                className="form-control"
                value={impactMgrs}
                onChange={(e) => setImpactMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Pt-to-Pt Impact Point', (c) => setImpactMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          <div className="text-muted small">
            {result && `Impact (LL): ${result.impact.lat.toFixed(5)}, ${result.impact.lon.toFixed(5)}`}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Point-to-point details</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate route: {error}</div>
          ) : result ? (
            <div className="metrics-stack">
              <div>
                <strong>Distance: </strong>
                {result.distance_m.toLocaleString()} meters
              </div>
              <div>
                <strong>Launch Bearing: </strong>
                {result.launch_bearing_deg.toFixed(2)}&deg;
              </div>
              <div>
                <strong>Launch Azimuth: </strong>
                {result.launch_azimuth_mils.toFixed(2)} mils
              </div>
              <div>
                <strong>Impact Bearing: </strong>
                {result.impact_bearing_deg.toFixed(2)}&deg;
              </div>
              <div>
                <strong>Impact Azimuth: </strong>
                {result.impact_azimuth_mils.toFixed(2)} mils
              </div>
            </div>
          ) : (
            <div className="text-muted">Calculating...</div>
          )}
        </div>
      </div>
    </div>
  );
}
