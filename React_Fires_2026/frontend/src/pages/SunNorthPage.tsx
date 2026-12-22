import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { SunNorthResponse } from '../types';

export function SunNorthPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, startMapPick } = useWorkspace();

  const [utc, setUtc] = useState<UtcState>({
    date: '2022-04-09',
    hour: 22,
    minute: 40,
    second: 0,
  });
  const [mgrs, setMgrs] = useState('32TPR9792346676');

  const [result, setResult] = useState<SunNorthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dUtc = useDebouncedValue(utc, 200);
  const dMgrs = useDebouncedValue(mgrs, 250);

  useEffect(() => {
    if (!dMgrs.trim() || !dUtc.date) {
      setResult(null);
      setError('Enter a location and UTC date/time.');
      return;
    }

    const controller = new AbortController();
    apiPost<SunNorthResponse>(
      '/api/sun-north',
      {
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        mgrs: dMgrs.trim(),
      },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
        const styled = styleGeoJSON(data.map.geojson, 'sun-north', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'bearing') {
            return {
              strokeColor: '#fbbf24',
              strokeWidth: 3,
              popup: String(f.properties?.popup ?? ''),
            };
          }
          return {
            pointColor: String(f.properties?.color ?? '#fbbf24'),
            pointRadius: Number(f.properties?.radius ?? 8),
            pointCategory: 'major',
            label: String(f.properties?.label ?? ''),
            popup: String(f.properties?.popup ?? ''),
          };
        });

        upsertLayer(
          'sun-north',
          {
            summary: `Az ${data.azimuth_to_sun_deg.toFixed(1)}° · El ${data.elevation_to_sun_deg.toFixed(1)}°`,
            geojson: styled,
            cameraHint: {
              bounds: data.map.bounds,
              center: data.map.center,
              zoom: data.map.zoom,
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
  }, [dUtc, dMgrs, upsertLayer]);

  return (
    <div className="col-stack">
      <UtcTimeCard title="UTC date and time" utc={utc} onChange={setUtc} />

      <div className="card">
        <div className="card-header">Your location</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="sn-mgrs">Location (MGRS)</label>
            <div className="input-group">
              <input
                id="sn-mgrs"
                type="text"
                className="form-control"
                value={mgrs}
                onChange={(e) => setMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Sun North Observer', (c) => setMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          {result && (
            <div className="text-muted small">
              LL: {result.observer.lat.toFixed(5)}, {result.observer.lon.toFixed(5)}
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">Sun position</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate sun position: {error}</div>
          ) : result ? (
            <div className="metrics-grid">
              <div className="span-full"><strong>UTC:</strong> {result.utc_time}</div>
              <div><strong>Azimuth:</strong> {result.azimuth_to_sun_deg.toFixed(2)}&deg;</div>
              <div><strong>Elevation:</strong> {result.elevation_to_sun_deg.toFixed(2)}&deg;</div>
              <div><strong>Subsolar:</strong> {result.subsolar.lat.toFixed(4)}, {result.subsolar.lon.toFixed(4)}</div>
              <div><strong>Subsolar MGRS:</strong> <code>{result.subsolar.mgrs}</code></div>
              <div className="span-full"><strong>Distance:</strong> {result.distance_m.toLocaleString()} m</div>
            </div>
          ) : (
            <div className="text-muted">Calculating...</div>
          )}
        </div>
      </div>
    </div>
  );
}
