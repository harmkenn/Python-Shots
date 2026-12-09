import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { PointToPointResponse } from '../types';

const DEFAULT_LAUNCH_MGRS = '12RWU1059022575';
const DEFAULT_IMPACT_MGRS = '31UDQ5248411718';

export function PointToPointPage() {
  const [launchMgrs, setLaunchMgrs] = useState(DEFAULT_LAUNCH_MGRS);
  const [impactMgrs, setImpactMgrs] = useState(DEFAULT_IMPACT_MGRS);
  const [result, setResult] = useState<PointToPointResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dLaunch = useDebouncedValue(launchMgrs, 250);
  const dImpact = useDebouncedValue(impactMgrs, 250);

  useEffect(() => {
    if (!dLaunch.trim() || !dImpact.trim()) {
      setResult(null);
      setError('Enter both MGRS coordinates.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<PointToPointResponse>(
      '/api/point-to-point',
      { launch_mgrs: dLaunch.trim(), impact_mgrs: dImpact.trim() },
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
  }, [dLaunch, dImpact]);

  return (
    <div>
      <h2>Point to Point</h2>
      <div className="page-grid-wide">
        <div className="col-stack">
          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Point coordinates</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="p2p-launch">Launch Point (MGRS)</label>
                <input
                  id="p2p-launch"
                  type="text"
                  className="form-control"
                  value={launchMgrs}
                  onChange={(e) => setLaunchMgrs(e.target.value)}
                />
              </div>
              <div className="text-muted mb-3">
                {result && `Launch Point (LL): ${result.launch.lat.toFixed(5)}, ${result.launch.lon.toFixed(5)}`}
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="p2p-impact">Impact Point (MGRS)</label>
                <input
                  id="p2p-impact"
                  type="text"
                  className="form-control"
                  value={impactMgrs}
                  onChange={(e) => setImpactMgrs(e.target.value)}
                />
              </div>
              <div className="text-muted">
                {result && `Impact Point (LL): ${result.impact.lat.toFixed(5)}, ${result.impact.lon.toFixed(5)}`}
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

        <div className="col-stack">
          <div className="card">
            <div className="card-header">OpenStreetMap, terrain, and route</div>
            <div className="card-body">
              <TacticalMap
                mode="point-to-point"
                data={result?.overlays ?? null}
                center={[0, 15]}
                zoom={1.35}
                pitch={0}
                height="78vh"
                loading={loading}
                title="Interactive 3D globe and point-to-point route"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
