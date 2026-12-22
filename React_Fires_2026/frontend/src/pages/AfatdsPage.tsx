import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { extractBounds, styleGeoJSON } from '../utils/mapLayers';
import type { AfatdsResponse, MGRS2LLResult } from '../types';

export function AfatdsPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, setBottomPanel, setBottomDrawerOpen, setActiveBottomTab, startMapPick } =
    useWorkspace();

  const [pasteText, setPasteText] = useState('');
  const [pasteDestination, setPasteDestination] = useState<'launch' | 'impact'>('launch');
  const [convertNotice, setConvertNotice] = useState<{
    type: 'info' | 'warning' | 'danger';
    text: string;
  } | null>(null);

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

  const dLaunchMgrs = useDebouncedValue(launchMgrs, 250);
  const dImpactMgrs = useDebouncedValue(impactMgrs, 250);
  const dLaunchAlt = useDebouncedValue(launchAlt, 250);
  const dImpactAlt = useDebouncedValue(impactAlt, 250);
  const dMass = useDebouncedValue(mass, 250);
  const dVelocity = useDebouncedValue(velocity, 250);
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
    if (!dImpactMgrs.trim()) return;
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dImpactMgrs.trim() }, controller.signal)
      .then((data) => setImpactAlt(String(data.elevation)))
      .catch(() => {});
    return () => controller.abort();
  }, [dImpactMgrs]);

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

        const styled = styleGeoJSON(data.overlays, 'afatds', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'range') {
            return { strokeColor: '#dc2626', strokeWidth: 2, strokeOpacity: 0.72, popup: 'AFATDS 20 km Range Ring' };
          }
          if (kind === 'lay') {
            return { strokeColor: '#1976d2', strokeWidth: 3, popup: `Azimuth of Lay: ${aolVal} mils` };
          }
          if (kind === 'gtl') {
            return {
              strokeColor: '#38bdf8',
              strokeWidth: 3,
              popup: `AFATDS GTL\nRange: ${Math.round(data.range_m).toLocaleString()} m\nQE: ${data.qe_mils} mils | TOF: ${data.time_of_flight_s} s`,
            };
          }
          if (kind === 'launch') {
            return {
              pointColor: '#16803c',
              pointRadius: 8,
              pointCategory: 'major',
              label: 'AFATDS Launch',
              popup: `AFATDS Launch\nMGRS: ${dLaunchMgrs.trim()}`,
            };
          }
          return {
            pointColor: '#d62828',
            pointRadius: 8,
            pointCategory: 'major',
            label: 'AFATDS Impact',
            popup: `AFATDS Impact\nMGRS: ${dImpactMgrs.trim()}`,
          };
        });

        upsertLayer(
          'afatds',
          {
            summary: `QE ${data.qe_mils} · TOF ${data.time_of_flight_s}s`,
            geojson: styled,
            flightPath:
              data.flight_path.length > 1
                ? {
                    id: 'afatds-flight',
                    points: data.flight_path,
                    launchCoordinate: data.launch,
                    impactCoordinate: data.impact,
                    modeledLaunchAltitude: data.launch_altitude,
                    modeledImpactAltitude: data.impact_altitude,
                    haloColor: [1, 1, 1, 1],
                    coreColor: [0.05, 0.08, 0.14, 1],
                  }
                : null,
            cameraHint: {
              bounds: extractBounds(styled),
              anchorLon: data.launch[0],
              maxZoom: 12,
              pitch: 50,
            },
          },
          isActive,
        );

        setBottomPanel(
          'afatds',
          {
            title: `AFATDS Projectile Trajectory (${angleMode === 'high' ? 'High' : 'Low'} Angle)`,
            summary: `QE ${data.qe_mils} · Max Ord ${data.max_ord_m} m`,
            trajectory: data.trajectory,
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
  }, [dLaunchMgrs, dImpactMgrs, dLaunchAlt, dImpactAlt, dMass, dVelocity, dAol, angleMode, upsertLayer, setBottomPanel]);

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

  return (
    <div className="col-stack">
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
              Launch
            </label>
            <label className="radio-option">
              <input
                type="radio"
                name="af-paste-dest"
                checked={pasteDestination === 'impact'}
                onChange={() => setPasteDestination('impact')}
              />
              Impact
            </label>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={handleConvertPasted}
            >
              Convert
            </button>
          </div>

          {convertNotice && (
            <div
              className={
                convertNotice.type === 'info'
                  ? 'text-info small mb-2'
                  : `alert alert-${convertNotice.type} mb-2`
              }
            >
              {convertNotice.text}
            </div>
          )}

          <div className="mb-2">
            <label className="form-label" htmlFor="af-launch-mgrs">Launch Point (MGRS)</label>
            <div className="input-group">
              <input
                id="af-launch-mgrs"
                type="text"
                className="form-control"
                value={launchMgrs}
                onChange={(e) => setLaunchMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('AFATDS Launch Point', (c) => setLaunchMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>

          <div className="mb-2">
            <label className="form-label" htmlFor="af-impact-mgrs">Impact Point (MGRS)</label>
            <div className="input-group">
              <input
                id="af-impact-mgrs"
                type="text"
                className="form-control"
                value={impactMgrs}
                onChange={(e) => setImpactMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('AFATDS Impact Point', (c) => setImpactMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>

          <div className="row-2">
            <div>
              <label className="form-label" htmlFor="af-launch-alt">Launch Alt (m)</label>
              <input
                id="af-launch-alt"
                type="number"
                step="any"
                className="form-control"
                value={launchAlt}
                onChange={(e) => setLaunchAlt(e.target.value)}
              />
            </div>
            <div>
              <label className="form-label" htmlFor="af-impact-alt">Impact Alt (m)</label>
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
      </div>

      <div className="card">
        <div className="card-header">Projectile parameters</div>
        <div className="card-body">
          <div className="row-2 mb-2">
            <div>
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
            <div>
              <label className="form-label" htmlFor="af-vel">Velocity (m/s)</label>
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

          {rangeText && <div className="mt-2 fw-bold">{rangeText}</div>}
        </div>
      </div>

      <div className="card">
        <div className="card-header">Shot solution</div>
        <div className="card-body">
          {error ? (
            <div className="alert alert-danger mb-0">Could not calculate shot: {error}</div>
          ) : result ? (
            <>
              <div className="metrics-grid mb-2">
                <div><strong>Range:</strong> {Math.round(result.range_m).toLocaleString()} m</div>
                <div><strong>Bearing:</strong> {result.launch_bearing_deg.toFixed(2)}&deg;</div>
                <div><strong>Azimuth:</strong> {result.launch_azimuth_mils.toFixed(1)} mils</div>
                <div><strong>Max Ord:</strong> {result.max_ord_m} m</div>
                <div><strong>TOF:</strong> {result.time_of_flight_s} s</div>
                <div><strong>QE:</strong> {result.qe_mils} mils</div>
                <div><strong>Deflection:</strong> {result.deflection_mils} mils</div>
                <div><strong>Drift:</strong> {result.drift_mils} mils</div>
                <div><strong>Final Vel:</strong> {result.final_velocity_ms} m/s</div>
                <div><strong>Final QE:</strong> {result.final_qe_mils} mils</div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-xs"
                onClick={() => {
                  setActiveBottomTab('afatds');
                  setBottomDrawerOpen(true);
                }}
              >
                Open Trajectory Chart ▴
              </button>
            </>
          ) : (
            <div className="text-muted">Calculating ballistic solution...</div>
          )}
        </div>
      </div>
    </div>
  );
}
