import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { styleGeoJSON } from '../utils/mapLayers';
import type { MGRS2LLResult, PhysicsResponse } from '../types';

export function PhysicsShotPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, setBottomPanel, setBottomDrawerOpen, setActiveBottomTab, startMapPick } =
    useWorkspace();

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

        const styled = styleGeoJSON(data.overlays, 'physics', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'ground-track') {
            return {
              strokeColor: '#a78bfa',
              strokeWidth: 2.5,
              dashed: true,
              popup: `Physics Ground Track\nML Range: ${Math.round(data.model_range_m).toLocaleString()} m\nTOF: ${data.time_of_flight_s.toFixed(1)} s`,
            };
          }
          if (kind === 'launch') {
            return {
              pointColor: '#16803c',
              pointRadius: 8,
              pointCategory: 'major',
              label: `Physics Launch`,
              popup: `Physics Launch\nMGRS: ${dLaunchMgrs.trim()}`,
            };
          }
          return {
            pointColor: '#a78bfa',
            pointRadius: 8,
            pointCategory: 'major',
            label: `Physics Impact`,
            popup: `Physics Impact\nMGRS: ${data.impact.mgrs}`,
          };
        });

        upsertLayer(
          'physics',
          {
            summary: `${Math.round(data.model_range_m).toLocaleString()} m · ${data.time_of_flight_s.toFixed(1)}s`,
            geojson: styled,
            flightPath:
              data.flight_path.length > 1
                ? {
                    id: 'physics-flight',
                    points: data.flight_path,
                    launchCoordinate: [data.launch.lon, data.launch.lat],
                    impactCoordinate: [data.impact.lon, data.impact.lat],
                    modeledLaunchAltitude: data.launch.altitude,
                    modeledImpactAltitude: data.launch.altitude,
                    haloColor: [0.85, 0.75, 1, 1],
                    coreColor: [0.22, 0.08, 0.45, 1],
                  }
                : null,
            cameraHint: {
              bounds: [
                [data.launch.lon, data.launch.lat],
                [data.impact.lon, data.impact.lat],
              ],
              anchorLon: data.launch.lon,
              maxZoom: 13,
              pitch: 50,
            },
          },
          isActive,
        );

        setBottomPanel(
          'physics',
          {
            title: 'Drag, varying air density and gravity',
            summary: `Range ${Math.round(data.model_range_m).toLocaleString()} m · Max Ord ${Math.round(data.max_ordinate_m).toLocaleString()} m`,
            trajectory: data.trajectory,
            samples: data.samples,
            modelRange: data.model_range_m,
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
  }, [dLaunchMgrs, dLaunchAlt, dVelocity, dLaunchAngle, dMass, dDiameter, dGtAzimuth, dAol, upsertLayer, setBottomPanel]);

  return (
    <div className="col-stack">
      <div className="card">
        <div className="card-header">Launch point</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="ep-launch">Launch Point (MGRS)</label>
            <div className="input-group">
              <input
                id="ep-launch"
                type="text"
                className="form-control"
                value={launchMgrs}
                onChange={(e) => setLaunchMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('Physics Launch Point', (c) => setLaunchMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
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
          <div className="row-2 mb-2">
            <div>
              <label className="form-label" htmlFor="ep-vel">Velocity (m/s)</label>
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
            <div>
              <label className="form-label" htmlFor="ep-angle">Angle (mils)</label>
              <input
                id="ep-angle"
                type="number"
                step="any"
                className="form-control"
                value={launchAngle}
                onChange={(e) => setLaunchAngle(e.target.value)}
              />
            </div>
          </div>

          <div className="row-2 mb-2">
            <div>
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
            <div>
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
          </div>

          <div className="row-2">
            <div>
              <label className="form-label" htmlFor="ep-gtaz">GT Azimuth (mils)</label>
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
      </div>

      <div className="card">
        <div className="card-header">Physics and model results</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate physics shot: {error}</div>
          ) : result ? (
            <>
              <div className="metrics-grid mb-2">
                <div><strong>ML range:</strong> {Math.round(result.model_range_m).toLocaleString()} m</div>
                <div><strong>Max ord:</strong> {Math.round(result.max_ordinate_m).toLocaleString()} m</div>
                <div><strong>TOF:</strong> {result.time_of_flight_s.toFixed(1)} s</div>
                <div><strong>Angle:</strong> {result.launch_angle_deg.toFixed(2)}&deg;</div>
                <div><strong>Drift:</strong> {result.drift_mils.toFixed(2)} mils</div>
                <div><strong>Deflection:</strong> {result.deflection_mils.toFixed(2)} mils</div>
                <div><strong>Drift dist:</strong> {result.drift_distance_m.toFixed(1)} m</div>
                <div><strong>Final vel:</strong> {result.final_velocity_ms.toFixed(1)} m/s</div>
                <div><strong>Final QE:</strong> {result.final_qe_mils.toFixed(1)} mils</div>
                <div className="span-full">
                  <strong>Impact MGRS: </strong>
                  <code>{result.impact.mgrs}</code>
                </div>
                <div className="span-full">
                  <strong>Impact LL: </strong>
                  {result.impact.lat.toFixed(5)}, {result.impact.lon.toFixed(5)}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-xs"
                onClick={() => {
                  setActiveBottomTab('physics');
                  setBottomDrawerOpen(true);
                }}
              >
                Open Trajectory &amp; Samples ▴
              </button>
            </>
          ) : (
            <div className="text-muted">Calculating physics trajectory...</div>
          )}
        </div>
      </div>
    </div>
  );
}
