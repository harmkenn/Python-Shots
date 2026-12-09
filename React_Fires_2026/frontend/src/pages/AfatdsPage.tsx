import { useEffect, useMemo, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap, type FlightPath3DConfig } from '../components/TacticalMap';
import { TrajectoryChart } from '../components/TrajectoryChart';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { AfatdsResponse, MGRS2LLResult } from '../types';

export function AfatdsPage() {
  const [pasteText, setPasteText] = useState('');
  const [pasteDestination, setPasteDestination] = useState<'launch' | 'impact'>('launch');
  const [convertNotice, setConvertNotice] = useState<{ type: 'info' | 'warning' | 'danger'; text: string } | null>(null);

  const [launchMgrs, setLaunchMgrs] = useState('36SYC6482056356');
  const [launchAlt, setLaunchAlt] = useState('150');
  const [impactMgrs, setImpactMgrs] = useState('36SYC6482066356');
  const [impactAlt, setImpactAlt] = useState('150');

  const [mass, setMass] = useState('103.5');
  const [velocity, setVelocity] = useState('568');
  const [aol, setAol] = useState('2200');
  const [angleMode, setAngleMode] = useState<'high' | 'low'>('high');

  const [rangeText, setRangeText] = useState('');
  const [result, setResult] = useState<AfatdsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dLaunchMgrs = useDebouncedValue(launchMgrs, 250);
  const dImpactMgrs = useDebouncedValue(impactMgrs, 250);
  const dLaunchAlt = useDebouncedValue(launchAlt, 250);
  const dImpactAlt = useDebouncedValue(impactAlt, 250);
  const dMass = useDebouncedValue(mass, 250);
  const dVelocity = useDebouncedValue(velocity, 250);
  const dAol = useDebouncedValue(aol, 250);

  // Auto-set default launch altitude when launch MGRS changes
  useEffect(() => {
    if (!dLaunchMgrs.trim()) return;
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dLaunchMgrs.trim() }, controller.signal)
      .then((data) => setLaunchAlt(String(data.elevation)))
      .catch(() => {});
    return () => controller.abort();
  }, [dLaunchMgrs]);

  // Auto-set default impact altitude when impact MGRS changes
  useEffect(() => {
    if (!dImpactMgrs.trim()) return;
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dImpactMgrs.trim() }, controller.signal)
      .then((data) => setImpactAlt(String(data.elevation)))
      .catch(() => {});
    return () => controller.abort();
  }, [dImpactMgrs]);

  // Auto-suggest initial velocity & display range when launch/impact/mass change
  useEffect(() => {
    const massVal = Number(dMass);
    if (!dLaunchMgrs.trim() || !dImpactMgrs.trim() || dMass.trim() === '' || Number.isNaN(massVal)) {
      return;
    }
    const controller = new AbortController();
    apiPost<{ distance_m: number; velocity: number }>(
      '/api/afatds/suggest-velocity',
      { launch_mgrs: dLaunchMgrs.trim(), impact_mgrs: dImpactMgrs.trim(), mass: massVal },
      controller.signal,
    )
      .then((data) => {
        setRangeText(`Range: ${Math.round(data.distance_m).toLocaleString()} m`);
        setVelocity(String(data.velocity));
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setRangeText(`Range unavailable: ${err instanceof Error ? err.message : String(err)}`);
      });
    return () => controller.abort();
  }, [dLaunchMgrs, dImpactMgrs, dMass]);

  // Compute full AFATDS ML + physics shot solution
  useEffect(() => {
    const lAlt = Number(dLaunchAlt);
    const iAlt = Number(dImpactAlt);
    const mVal = Number(dMass);
    const vVal = Number(dVelocity);
    const aolVal = Number(dAol);

    if (
      !dLaunchMgrs.trim() ||
      !dImpactMgrs.trim() ||
      [lAlt, iAlt, mVal, vVal, aolVal].some((v) => Number.isNaN(v))
    ) {
      setResult(null);
      setError('Enter valid coordinates and projectile parameters.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<AfatdsResponse>(
      '/api/afatds',
      {
        launch_mgrs: dLaunchMgrs.trim(),
        impact_mgrs: dImpactMgrs.trim(),
        launch_altitude: lAlt,
        impact_altitude: iAlt,
        mass: mVal,
        velocity: vVal,
        aol: aolVal,
        angle_mode: angleMode,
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
  }, [dLaunchMgrs, dImpactMgrs, dLaunchAlt, dImpactAlt, dMass, dVelocity, dAol, angleMode]);

  async function handleConvertPasted() {
    if (!pasteText.trim()) {
      setConvertNotice({ type: 'warning', text: 'Paste latitude and longitude first.' });
      return;
    }
    try {
      const data = await apiPost<{ lat: number; lon: number; mgrs: string }>(
        '/api/afatds/parse-coords',
        { pasted: pasteText },
      );
      if (pasteDestination === 'impact') {
        setImpactMgrs(data.mgrs);
        setConvertNotice({ type: 'info', text: `Impact point converted to ${data.mgrs}.` });
      } else {
        setLaunchMgrs(data.mgrs);
        setConvertNotice({ type: 'info', text: `Launch point converted to ${data.mgrs}.` });
      }
    } catch (err) {
      setConvertNotice({
        type: 'danger',
        text: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const flightConfig: FlightPath3DConfig | null = useMemo(() => {
    if (!result || result.flight_path.length < 2) return null;
    return {
      points: result.flight_path,
      launchCoordinate: result.launch,
      impactCoordinate: result.impact,
      modeledLaunchAltitude: result.launch_altitude,
      modeledImpactAltitude: result.impact_altitude,
    };
  }, [result]);

  return (
    <div>
      <h2>AFATDS Shot Planning</h2>
      <div className="page-grid">
        <div className="col-stack">
          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Shot coordinates</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="af-paste">Paste point coordinates</label>
                <textarea
                  id="af-paste"
                  className="form-control"
                  placeholder={'Latitude: 00.0000\nLongitude: 00.0000'}
                  value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                />
              </div>

              <div className="radio-row mb-2">
                <label className="radio-option">
                  <input
                    type="radio"
                    name="af-paste-dest"
                    checked={pasteDestination === 'launch'}
                    onChange={() => setPasteDestination('launch')}
                  />
                  Convert to launch point
                </label>
                <label className="radio-option">
                  <input
                    type="radio"
                    name="af-paste-dest"
                    checked={pasteDestination === 'impact'}
                    onChange={() => setPasteDestination('impact')}
                  />
                  Convert to impact point
                </label>
              </div>

              <button
                type="button"
                className="btn btn-secondary mb-3"
                onClick={handleConvertPasted}
              >
                Convert coordinates
              </button>

              {convertNotice && (
                <div
                  className={
                    convertNotice.type === 'info'
                      ? 'text-info mb-2'
                      : `alert alert-${convertNotice.type} mb-2`
                  }
                >
                  {convertNotice.text}
                </div>
              )}

              <div className="mb-2">
                <label className="form-label" htmlFor="af-launch-mgrs">Launch Point (MGRS)</label>
                <input
                  id="af-launch-mgrs"
                  type="text"
                  className="form-control"
                  value={launchMgrs}
                  onChange={(e) => setLaunchMgrs(e.target.value)}
                />
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="af-launch-alt">Launch Altitude (meters)</label>
                <input
                  id="af-launch-alt"
                  type="number"
                  step="any"
                  className="form-control"
                  value={launchAlt}
                  onChange={(e) => setLaunchAlt(e.target.value)}
                />
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="af-impact-mgrs">Impact Point (MGRS)</label>
                <input
                  id="af-impact-mgrs"
                  type="text"
                  className="form-control"
                  value={impactMgrs}
                  onChange={(e) => setImpactMgrs(e.target.value)}
                />
              </div>

              <div>
                <label className="form-label" htmlFor="af-impact-alt">Impact Altitude (meters)</label>
                <input
                  id="af-impact-alt"
                  type="number"
                  step="any"
                  className="form-control"
                  value={impactAlt}
                  onChange={(e) => setImpactAlt(e.target.value)}
                />
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">Projectile parameters</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="af-mass">Mass (lbs)</label>
                <input
                  id="af-mass"
                  type="number"
                  min={0}
                  step="any"
                  className="form-control"
                  value={mass}
                  onChange={(e) => setMass(e.target.value)}
                />
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="af-vel">Initial Velocity (m/s)</label>
                <input
                  id="af-vel"
                  type="number"
                  min={0}
                  step="any"
                  className="form-control"
                  value={velocity}
                  onChange={(e) => setVelocity(e.target.value)}
                />
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="af-aol">Azimuth of Lay (mils)</label>
                <input
                  id="af-aol"
                  type="number"
                  step="any"
                  className="form-control"
                  value={aol}
                  onChange={(e) => setAol(e.target.value)}
                />
              </div>

              <label className="form-label">Trajectory</label>
              <div className="radio-row">
                <label className="radio-option">
                  <input
                    type="radio"
                    name="af-angle-mode"
                    checked={angleMode === 'high'}
                    onChange={() => setAngleMode('high')}
                  />
                  High angle
                </label>
                <label className="radio-option">
                  <input
                    type="radio"
                    name="af-angle-mode"
                    checked={angleMode === 'low'}
                    onChange={() => setAngleMode('low')}
                  />
                  Low angle
                </label>
              </div>

              {rangeText && <div className="mt-3 fw-bold">{rangeText}</div>}
            </div>
          </div>

          <div className="card">
            <div className="card-header">Shot solution</div>
            <div className="card-body">
              {error ? (
                <div className="alert alert-danger mb-0">Could not calculate shot: {error}</div>
              ) : result ? (
                <div>
                  <div className="mb-2">
                    <p className="mb-1">Range: {Math.round(result.range_m).toLocaleString()} m</p>
                    <p className="mb-1">Launch Bearing: {result.launch_bearing_deg.toFixed(2)}&deg;</p>
                    <p className="mb-1">Launch Azimuth: {result.launch_azimuth_mils.toFixed(2)} mils</p>
                  </div>
                  <p className="mb-1">Max Ord: {result.max_ord_m} m</p>
                  <p className="mb-1">Time of Flight: {result.time_of_flight_s} s</p>
                  <p className="mb-1">QE: {result.qe_mils} mils</p>
                  <p className="mb-1">Deflection: {result.deflection_mils} mils</p>
                  <p className="mb-1">Drift: {result.drift_mils} mils</p>
                  <p className="mb-1">Final Velocity: {result.final_velocity_ms} m/s</p>
                  <p className="mb-0">Final QE: {result.final_qe_mils} mils</p>
                </div>
              ) : (
                <div className="text-muted">Calculating ballistic solution...</div>
              )}
            </div>
          </div>
        </div>

        <div className="col-stack">
          <div className="card">
            <div className="card-header">Shot map</div>
            <div className="card-body">
              <TacticalMap
                mode="afatds"
                data={result?.overlays ?? null}
                center={result?.launch ?? [35, 32]}
                zoom={9}
                pitch={40}
                height="560px"
                loading={loading}
                flightPath={flightConfig}
                title="Map showing the launch point, impact point, and azimuth of lay"
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Projectile trajectory</div>
            <div className="card-body">
              <TrajectoryChart
                title="Projectile trajectory"
                data={result?.trajectory ?? []}
                height={350}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
