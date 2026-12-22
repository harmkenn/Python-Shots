import { useEffect, useState } from 'react';
import { apiPost, getCurrentUtcParts } from '../api/client';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { CelestialNorthResponse } from '../types';

export function CelestialNorthPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, startMapPick } = useWorkspace();

  const [objectName, setObjectName] = useState('the Sun');
  const [utc, setUtc] = useState<UtcState>(() => getCurrentUtcParts());
  const [mgrs, setMgrs] = useState('32TPR9792346676');

  const [result, setResult] = useState<CelestialNorthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dUtc = useDebouncedValue(utc, 200);
  const dMgrs = useDebouncedValue(mgrs, 250);

  useEffect(() => {
    if (!dMgrs.trim() || !objectName || !dUtc.date) {
      setResult(null);
      setError('Enter a location, celestial object, and UTC date/time.');
      return;
    }

    const controller = new AbortController();
    apiPost<CelestialNorthResponse>(
      '/api/celestial-north',
      {
        object_name: objectName,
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
        const styled = styleGeoJSON(data.map.geojson, 'celestial-north', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'bearing') {
            return {
              strokeColor: '#818cf8',
              strokeWidth: 3,
              popup: String(f.properties?.popup ?? ''),
            };
          }
          return {
            pointColor: kind === 'sub-point' ? '#818cf8' : '#1976d2',
            pointRadius: Number(f.properties?.radius ?? 8),
            pointCategory: 'major',
            label: String(f.properties?.label ?? ''),
            popup: String(f.properties?.popup ?? ''),
          };
        });

        upsertLayer(
          'celestial-north',
          {
            summary: `${data.object_name} · Az ${data.azimuth_deg.toFixed(1)}°`,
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
  }, [objectName, dUtc, dMgrs, upsertLayer]);

  return (
    <div className="col-stack">
      <UtcTimeCard
        title="Celestial object and UTC time"
        utc={utc}
        onChange={setUtc}
        celestialObject={objectName}
        onCelestialObjectChange={setObjectName}
      />

      <div className="card">
        <div className="card-header">Observer location</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="cn-mgrs">Location (MGRS)</label>
            <div className="input-group">
              <input
                id="cn-mgrs"
                type="text"
                className="form-control"
                value={mgrs}
                onChange={(e) => setMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Celestial Observer', (c) => setMgrs(c.mgrs))}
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
        <div className="card-header">Celestial object position</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">
              Could not calculate celestial position: {error}
            </div>
          ) : result ? (
            <div className="metrics-grid">
              <div className="span-full"><strong>UTC:</strong> {result.utc_time}</div>
              <div><strong>Azimuth:</strong> {result.azimuth_deg.toFixed(2)}&deg;</div>
              <div><strong>Altitude:</strong> {result.altitude_deg.toFixed(2)}&deg;</div>
              <div><strong>Sub-point:</strong> {result.sub_celestial.lat.toFixed(4)}, {result.sub_celestial.lon.toFixed(4)}</div>
              <div><strong>Sub MGRS:</strong> <code>{result.sub_celestial.mgrs}</code></div>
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
