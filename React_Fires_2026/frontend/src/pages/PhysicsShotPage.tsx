import { useEffect, useMemo, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap, type FlightPath3DConfig } from '../components/TacticalMap';
import { TrajectoryChart } from '../components/TrajectoryChart';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { MGRS2LLResult, PhysicsResponse } from '../types';

export function PhysicsShotPage() {
  const [launchMgrs, setLaunchMgrs] = useState('36SYC6482056356');
  const [launchAlt, setLaunchAlt] = useState('150');
  const [velocity, setVelocity] = useState('810.8');
  const [launchAngle, setLaunchAngle] = useState('357.4');
  const [mass, setMass] = useState('95');
  const [diameter, setDiameter] = useState('155');
  const [gtAzimuth, setGtAzimuth] = useState('5731');
  const [aol, setAol] = useState('1234');

  const [result, setResult] = useState<PhysicsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dLaunchMgrs = useDebouncedValue(launchMgrs, 250);
  const dLaunchAlt = useDebouncedValue(launchAlt, 250);
  const dVelocity = useDebouncedValue(velocity, 250);
  const dLaunchAngle = useDebouncedValue(launchAngle, 250);
  const dMass = useDebouncedValue(mass, 250);
  const dDiameter = useDebouncedValue(diameter, 250);
  const dGtAzimuth = useDebouncedValue(gtAzimuth, 250);
  const dAol = useDebouncedValue(aol, 250);

  useEffect(() => {
    if (!dLaunchMgrs.trim()) return;
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dLaunchMgrs.trim() }, controller.signal)
      .then((data) => setLaunchAlt(String(data.elevation)))
      .catch(() => {});
    return () => controller.abort();
  }, [dLaunchMgrs]);

  useEffect(() => {
    const nums = [
      Number(dLaunchAlt),
      Number(dVelocity),
      Number(dLaunchAngle),
      Number(dMass),
      Number(dDiameter),
      Number(dGtAzimuth),
      Number(dAol),
    ];
    if (!dLaunchMgrs.trim() || nums.some((n) => Number.isNaN(n))) {
      setResult(null);
      setError('Enter all projectile and launch parameters.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<PhysicsResponse>(
      '/api/physics',
      {
        launch_mgrs: dLaunchMgrs.trim(),
        launch_altitude: nums[0],
        velocity: nums[1],
        launch_angle_mils: nums[2],
        mass_lbs: nums[3],
        diameter_mm: nums[4],
        gt_azimuth_mils: nums[5],
        aol_mils: nums[6],
      },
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
  }, [dLaunchMgrs, dLaunchAlt, dVelocity, dLaunchAngle, dMass, dDiameter, dGtAzimuth, dAol]);

  const flightConfig: FlightPath3DConfig | null = useMemo(() => {
    if (!result || result.flight_path.length < 2) return null;
    return {
      points: result.flight_path,
      launchCoordinate: [result.launch.lon, result.launch.lat],
      impactCoordinate: [result.impact.lon, result.impact.lat],
      modeledLaunchAltitude: result.launch.altitude,
      modeledImpactAltitude: result.launch.altitude,
    };
  }, [result]);

  return (
    <div>
      <h2>Physics Shot</h2>
      <div className="page-grid">
        <div className="col-stack">
          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Launch point</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-launch">Launch Point (MGRS)</label>
                <input
                  id="ep-launch"
                  type="text"
                  className="form-control"
                  value={launchMgrs}
                  onChange={(e) => setLaunchMgrs(e.target.value)}
                />
              </div>
              <div>
                <label className="form-label" htmlFor="ep-alt">Launch Altitude (meters)</label>
                <input
                  id="ep-alt"
                  type="number"
                  step="any"
                  className="form-control"
                  value={launchAlt}
                  onChange={(e) => setLaunchAlt(e.target.value)}
                />
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">Projectile parameters</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-vel">Initial Velocity (m/s)</label>
                <input
                  id="ep-vel"
                  type="number"
                  min={0}
                  step="any"
                  className="form-control"
                  value={velocity}
                  onChange={(e) => setVelocity(e.target.value)}
                />
              </div>
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-angle">Launch Angle (mils)</label>
                <input
                  id="ep-angle"
                  type="number"
                  step="any"
                  className="form-control"
                  value={launchAngle}
                  onChange={(e) => setLaunchAngle(e.target.value)}
                />
              </div>
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-mass">Mass (lbs)</label>
                <input
                  id="ep-mass"
                  type="number"
                  min={0}
                  step="any"
                  className="form-control"
                  value={mass}
                  onChange={(e) => setMass(e.target.value)}
                />
              </div>
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-diam">Diameter (mm)</label>
                <input
                  id="ep-diam"
                  type="number"
                  min={0}
                  step="any"
                  className="form-control"
                  value={diameter}
                  onChange={(e) => setDiameter(e.target.value)}
                />
              </div>
              <div className="mb-2">
                <label className="form-label" htmlFor="ep-gtaz">Gun-Target Azimuth (mils)</label>
                <input
                  id="ep-gtaz"
                  type="number"
                  step="any"
                  className="form-control"
                  value={gtAzimuth}
                  onChange={(e) => setGtAzimuth(e.target.value)}
                />
              </div>
              <div>
                <label className="form-label" htmlFor="ep-aol">Azimuth of Lay (mils)</label>
                <input
                  id="ep-aol"
                  type="number"
                  step="any"
                  className="form-control"
                  value={aol}
                  onChange={(e) => setAol(e.target.value)}
                />
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">Physics and model results</div>
            <div className="card-body">
              {error ? (
                <div className="alert alert-danger mb-0">Could not calculate physics shot: {error}</div>
              ) : result ? (
                <div className="metrics-grid">
                  <div>
                    <strong>ML range: </strong>
                    {Math.round(result.model_range_m).toLocaleString()} m
                  </div>
                  <div>
                    <strong>Max ordinate: </strong>
                    {Math.round(result.max_ordinate_m).toLocaleString()} m
                  </div>
                  <div>
                    <strong>Time of flight: </strong>
                    {result.time_of_flight_s.toFixed(1)} s
                  </div>
                  <div>
                    <strong>Launch angle: </strong>
                    {result.launch_angle_deg.toFixed(2)}&deg; ({result.launch_angle_mils.toFixed(2)} mils)
                  </div>
                  <div>
                    <strong>Drift: </strong>
                    {result.drift_mils.toFixed(2)} mils
                  </div>
                  <div>
                    <strong>Deflection: </strong>
                    {result.deflection_mils.toFixed(2)} mils
                  </div>
                  <div>
                    <strong>Drift distance: </strong>
                    {result.drift_distance_m.toFixed(2)} m
                  </div>
                  <div>
                    <strong>Final velocity: </strong>
                    {result.final_velocity_ms.toFixed(2)} m/s
                  </div>
                  <div>
                    <strong>Final QE: </strong>
                    {result.final_qe_mils.toFixed(2)} mils
                  </div>
                  <div className="span-full">
                    <strong>Launch point (LL): </strong>
                    {result.launch.lat.toFixed(5)}, {result.launch.lon.toFixed(5)}, {Math.round(result.launch.altitude)} m
                  </div>
                  <div className="span-full">
                    <strong>Impact location (MGRS): </strong>
                    {result.impact.mgrs}
                  </div>
                  <div className="span-full">
                    <strong>Impact point (LL): </strong>
                    {result.impact.lat.toFixed(5)}, {result.impact.lon.toFixed(5)}
                  </div>
                </div>
              ) : (
                <div className="text-muted">Calculating physics trajectory...</div>
              )}
            </div>
          </div>
        </div>

        <div className="col-stack">
          <div className="card">
            <div className="card-header">Impact map</div>
            <div className="card-body">
              <TacticalMap
                mode="physics"
                data={result?.overlays ?? null}
                center={result ? [result.launch.lon, result.launch.lat] : [35, 32]}
                zoom={9}
                pitch={45}
                height="560px"
                loading={loading}
                flightPath={flightConfig}
                title="Map showing the launch and predicted impact points"
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Projectile trajectory</div>
            <div className="card-body">
              <TrajectoryChart
                title="Drag, varying air density and gravity"
                data={result?.trajectory ?? []}
                height={380}
                equalAspect
                maxDistanceOverride={result?.model_range_m}
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Trajectory samples</div>
            <div className="card-body">
              {result && result.samples.length > 0 ? (
                <div className="table-responsive">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Time (s)</th>
                        <th>Distance (m)</th>
                        <th>Height (m)</th>
                        <th>Drift (m)</th>
                        <th>Velocity (m/s)</th>
                        <th>QE (mils)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.samples.map((row, index) => (
                        <tr key={index}>
                          <td>{row.t2 !== null ? row.t2.toFixed(2) : '—'}</td>
                          <td>{row.x2 !== null ? row.x2.toFixed(2) : '—'}</td>
                          <td>{row.y2 !== null ? row.y2.toFixed(2) : '—'}</td>
                          <td>{row.z2 !== null ? row.z2.toFixed(2) : '—'}</td>
                          <td>{row.v2 !== null ? row.v2.toFixed(2) : '—'}</td>
                          <td>{row.qe2 !== null ? row.qe2.toFixed(2) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-muted">No trajectory samples yet.</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
