import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { SunGridResponse } from '../types';

export function SunGridPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer } = useWorkspace();

  const [utc, setUtc] = useState<UtcState>({
    date: '2022-04-09',
    hour: 22,
    minute: 40,
    second: 0,
  });
  const [azimuth, setAzimuth] = useState('110');
  const [verticalAngle, setVerticalAngle] = useState('45');

  const [result, setResult] = useState<SunGridResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dUtc = useDebouncedValue(utc, 200);
  const dAzimuth = useDebouncedValue(azimuth, 250);
  const dVerticalAngle = useDebouncedValue(verticalAngle, 250);

  useEffect(() => {
    const azVal = Number(dAzimuth);
    const vaVal = Number(dVerticalAngle);
    if (!dUtc.date || dAzimuth.trim() === '' || dVerticalAngle.trim() === '' || Number.isNaN(azVal) || Number.isNaN(vaVal)) {
      setResult(null);
      setError('Enter a UTC date/time, sun azimuth, and vertical angle.');
      return;
    }

    const controller = new AbortController();
    apiPost<SunGridResponse>(
      '/api/sun-grid',
      {
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        azimuth: azVal,
        vertical_angle: vaVal,
      },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
        const styled = styleGeoJSON(data.map.geojson, 'sun-grid', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'bearing') {
            return {
              strokeColor: '#f59e0b',
              strokeWidth: 3,
              popup: String(f.properties?.popup ?? ''),
            };
          }
          return {
            pointColor: String(f.properties?.color ?? '#f59e0b'),
            pointRadius: Number(f.properties?.radius ?? 8),
            pointCategory: 'major',
            label: String(f.properties?.label ?? ''),
            popup: String(f.properties?.popup ?? ''),
          };
        });

        upsertLayer(
          'sun-grid',
          {
            summary: `${data.observer.mgrs}`,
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
  }, [dUtc, dAzimuth, dVerticalAngle, upsertLayer]);

  return (
    <div className="col-stack">
      <UtcTimeCard title="UTC date and time" utc={utc} onChange={setUtc} />

      <div className="card">
        <div className="card-header">Sun observation</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="sg-az">Azimuth to the Sun (degrees)</label>
            <input
              id="sg-az"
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
            <label className="form-label" htmlFor="sg-va">Vertical Angle to the Sun (degrees)</label>
            <input
              id="sg-va"
              type="number"
              min={0}
              max={90}
              step="any"
              className="form-control"
              value={verticalAngle}
              onChange={(e) => setVerticalAngle(e.target.value)}
            />
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Calculated coordinates</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate sun position: {error}</div>
          ) : result ? (
            <div className="metrics-grid">
              <div className="span-full"><strong>UTC:</strong> {result.utc_time}</div>
              <div><strong>Subsolar:</strong> {result.subsolar.lat.toFixed(4)}, {result.subsolar.lon.toFixed(4)}</div>
              <div><strong>Subsolar MGRS:</strong> <code>{result.subsolar.mgrs}</code></div>
              <div><strong>Observer:</strong> {result.observer.lat.toFixed(4)}, {result.observer.lon.toFixed(4)}</div>
              <div><strong>Observer MGRS:</strong> <code>{result.observer.mgrs}</code></div>
              <div><strong>Distance:</strong> {result.distance_m.toLocaleString()} m</div>
              <div><strong>Azimuth:</strong> {result.azimuth_to_sun_deg.toFixed(2)}&deg;</div>
            </div>
          ) : (
            <div className="text-muted">Calculating...</div>
          )}
        </div>
      </div>
    </div>
  );
}
