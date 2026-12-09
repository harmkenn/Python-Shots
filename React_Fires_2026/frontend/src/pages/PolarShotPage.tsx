import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { MGRS2LLResult, PolarResponse } from '../types';

export function PolarShotPage() {
  const [launchMgrs, setLaunchMgrs] = useState('12RWU1059022575');
  const [azimuth, setAzimuth] = useState('1600');
  const [distance, setDistance] = useState('10000000');

  const [launchLlText, setLaunchLlText] = useState('');
  const [result, setResult] = useState<PolarResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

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
        setLaunchLlText(`Launch Point (LL): ${data.lat.toFixed(5)}, ${data.lon.toFixed(5)}`);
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
    setLoading(true);
    apiPost<PolarResponse>(
      '/api/polar',
      { launch_mgrs: dLaunch.trim(), azimuth_mils: azVal, distance_meters: distVal },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [dLaunch, dAzimuth, dDistance]);

  return (
    <div>
      <h2>Polar Shot</h2>
      <div className="page-grid">
        <div className="col-stack">
          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Launch parameters</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="cp-launch">Launch Point (MGRS)</label>
                <input
                  id="cp-launch"
                  type="text"
                  className="form-control"
                  value={launchMgrs}
                  onChange={(e) => setLaunchMgrs(e.target.value)}
                />
              </div>
              {launchLlText && <div className="text-muted mb-3">{launchLlText}</div>}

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
                  <div>
                    <strong>Distance: </strong>
                    {result.distance_m.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} meters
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
                    <strong>Impact Location (MGRS): </strong>
                    {result.impact.mgrs}
                  </div>
                  <div className="span-full">
                    <strong>Impact Point (LL): </strong>
                    {result.impact.lat.toFixed(5)}, {result.impact.lon.toFixed(5)}
                  </div>
                </div>
              ) : (
                <div className="text-muted">Calculating...</div>
              )}
            </div>
          </div>
        </div>

        <div className="col-stack">
          <div className="card">
            <div className="card-header">Trajectory map</div>
            <div className="card-body">
              <TacticalMap
                mode="polar"
                data={result?.overlays ?? null}
                center={result?.center ?? [0, 20]}
                zoom={result?.zoom ?? 2.5}
                pitch={40}
                height="650px"
                loading={loading}
                title="Map showing the polar shot trajectory"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
