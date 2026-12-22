import { useEffect, useState } from 'react';
import { apiPost, getCurrentUtcParts } from '../api/client';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { CelestialGridResponse } from '../types';

export function CelestialGridPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer } = useWorkspace();

  const [objectName, setObjectName] = useState('the Sun');
  const [utc, setUtc] = useState<UtcState>(() => getCurrentUtcParts());
  const [azimuth, setAzimuth] = useState('110');
  const [altitude, setAltitude] = useState('45');

  const [result, setResult] = useState<CelestialGridResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dUtc = useDebouncedValue(utc, 200);
  const dAzimuth = useDebouncedValue(azimuth, 250);
  const dAltitude = useDebouncedValue(altitude, 250);

  useEffect(() => {
    const azVal = Number(dAzimuth);
    const altVal = Number(dAltitude);
    if (!objectName || !dUtc.date || dAzimuth.trim() === '' || dAltitude.trim() === '' || Number.isNaN(azVal) || Number.isNaN(altVal)) {
      setResult(null);
      setError('Enter an object, UTC date/time, azimuth, and altitude.');
      return;
    }

    const controller = new AbortController();
    apiPost<CelestialGridResponse>(
      '/api/celestial-grid',
      {
        object_name: objectName,
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        azimuth: azVal,
        altitude: altVal,
      },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
        const styled = styleGeoJSON(data.map.geojson, 'celestial-grid', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'bearing') {
            return {
              strokeColor: '#c084fc',
              strokeWidth: 3,
              popup: String(f.properties?.popup ?? ''),
            };
          }
          return {
            pointColor: kind === 'sub-point' ? '#c084fc' : '#1976d2',
            pointRadius: Number(f.properties?.radius ?? 8),
            pointCategory: 'major',
            label: String(f.properties?.label ?? ''),
            popup: String(f.properties?.popup ?? ''),
          };
        });

        upsertLayer(
          'celestial-grid',
          {
            summary: `${data.object_name} · ${data.observer.mgrs}`,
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
  }, [objectName, dUtc, dAzimuth, dAltitude, upsertLayer]);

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
        <div className="card-header">Observed direction</div>
        <div className="card-body">
          <div className="row-2">
            <div>
              <label className="form-label" htmlFor="hc-az">Azimuth (&deg;)</label>
              <input
                id="hc-az"
                type="number"
                min={0}
                max={360}
                step="any"
                className="form-control"
                value={azimuth}
                onChange={(e) => setAzimuth(e.target.value)}
              />
            </div>
            <div>
              <label className="form-label" htmlFor="hc-alt">Altitude (&deg;)</label>
              <input
                id="hc-alt"
                type="number"
                min={-90}
                max={90}
                step="any"
                className="form-control"
                value={altitude}
                onChange={(e) => setAltitude(e.target.value)}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Calculated positions</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">
              Could not calculate the observer position: {error}
            </div>
          ) : result ? (
            <div className="metrics-grid">
              <div className="span-full"><strong>UTC:</strong> {result.utc_time}</div>
              <div><strong>Az at 0&deg;,0&deg;:</strong> {result.body_azimuth_deg.toFixed(2)}&deg;</div>
              <div><strong>Alt at 0&deg;,0&deg;:</strong> {result.body_altitude_deg.toFixed(2)}&deg;</div>
              <div><strong>Sub-point:</strong> {result.sub_celestial.lat.toFixed(4)}, {result.sub_celestial.lon.toFixed(4)}</div>
              <div><strong>Sub MGRS:</strong> <code>{result.sub_celestial.mgrs}</code></div>
              <div><strong>Est. Observer:</strong> {result.observer.lat.toFixed(4)}, {result.observer.lon.toFixed(4)}</div>
              <div><strong>Observer MGRS:</strong> <code>{result.observer.mgrs}</code></div>
              <div><strong>Distance:</strong> {result.distance_m.toLocaleString()} m</div>
              <div><strong>Calc Azimuth:</strong> {result.bearing_to_object_deg.toFixed(2)}&deg;</div>
            </div>
          ) : (
            <div className="text-muted">Calculating...</div>
          )}
        </div>
      </div>
    </div>
  );
}
