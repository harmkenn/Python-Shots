import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { MGRS2LLResult, PolarResponse } from '../types';

export function PolarShotPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, startMapPick } = useWorkspace();

  const [launchMgrs, setLaunchMgrs] = useState('12RWU1059022575');
  const [azimuth, setAzimuth] = useState('1600');
  const [distance, setDistance] = useState('10000000');

  const [launchLlText, setLaunchLlText] = useState('');
  const [result, setResult] = useState<PolarResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dLaunch = useDebouncedValue(launchMgrs, 250);
  const dAzimuth = useDebouncedValue(azimuth, 250);
  const dDistance = useDebouncedValue(distance, 250);

  useEffect(() => {
    if (!dLaunch.trim()) {
      setLaunchLlText('');
      return;
    }
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dLaunch.trim() }, controller.signal)
      .then((data) => {
        setLaunchLlText(`Launch (LL): ${data.lat.toFixed(5)}, ${data.lon.toFixed(5)}`);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setLaunchLlText(`Invalid MGRS: ${err instanceof Error ? err.message : String(err)}`);
      });
    return () => controller.abort();
  }, [dLaunch]);

  useEffect(() => {
    const azVal = Number(dAzimuth);
    const distVal = Number(dDistance);
    if (!dLaunch.trim() || dAzimuth.trim() === '' || dDistance.trim() === '' || Number.isNaN(azVal) || Number.isNaN(distVal)) {
      setResult(null);
      setError('Enter a launch point, azimuth, and distance.');
      return;
    }

    const controller = new AbortController();
    apiPost<PolarResponse>(
      '/api/polar',
      { launch_mgrs: dLaunch.trim(), azimuth_mils: azVal, distance_meters: distVal },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
        const styled = styleGeoJSON(data.overlays, 'polar', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'trajectory') {
            return {
              strokeColor: '#f97316',
              strokeWidth: 4,
              strokeOpacity: 0.95,
              popup: `Polar Shot\nDistance: ${data.distance_m.toLocaleString()} m\nAzimuth: ${data.launch_azimuth_mils.toFixed(1)} mils`,
            };
          }
          if (kind === 'launch') {
            return {
              pointColor: '#16a34a',
              pointRadius: 8,
              pointCategory: 'major',
              label: 'Polar Launch',
              popup: `Polar Launch\nMGRS: ${dLaunch.trim()}`,
            };
          }
          return {
            pointColor: '#f97316',
            pointRadius: 8,
            pointCategory: 'major',
            label: 'Polar Impact',
            popup: `Polar Impact\nMGRS: ${data.impact.mgrs}`,
          };
        });

        upsertLayer(
          'polar',
          {
            summary: `${(data.distance_m / 1000).toFixed(0)} km · ${data.launch_azimuth_mils.toFixed(0)} mils`,
            geojson: styled,
            cameraHint: {
              center: data.center,
              zoom: data.zoom,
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
  }, [dLaunch, dAzimuth, dDistance, upsertLayer]);

  return (
    <div className="col-stack">
      <div className="card">
        <div className="card-header">Launch parameters</div>
        <div className="card-body">
          <div className="mb-1">
            <label className="form-label" htmlFor="cp-launch">Launch Point (MGRS)</label>
            <div className="input-group">
              <input
                id="cp-launch"
                type="text"
                className="form-control"
                value={launchMgrs}
                onChange={(e) => setLaunchMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Polar Launch Point', (c) => setLaunchMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          {launchLlText && <div className="text-muted small mb-2">{launchLlText}</div>}

          <div className="mb-2">
            <label className="form-label" htmlFor="cp-azimuth">Azimuth (mils)</label>
            <input
              id="cp-azimuth"
              type="number"
              step="any"
              className="form-control"
              value={azimuth}
              onChange={(e) => setAzimuth(e.target.value)}
            />
          </div>

          <div>
            <label className="form-label" htmlFor="cp-distance">Distance (meters)</label>
            <input
              id="cp-distance"
              type="number"
              min={0}
              step="any"
              className="form-control"
              value={distance}
              onChange={(e) => setDistance(e.target.value)}
            />
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Polar shot details</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate polar shot: {error}</div>
          ) : result ? (
            <div className="metrics-grid">
              <div className="span-full">
                <strong>Distance: </strong>
                {result.distance_m.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} m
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
              <div className="span-full">
                <strong>Impact MGRS: </strong>
                <code>{result.impact.mgrs}</code>
              </div>
              <div className="span-full">
                <strong>Impact LL: </strong>
                {result.impact.lat.toFixed(5)}, {result.impact.lon.toFixed(5)}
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
