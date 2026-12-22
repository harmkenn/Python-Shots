import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { extractBounds, styleGeoJSON } from '../utils/mapLayers';
import type { DeflectionResponse, LL2MGRSResult, MGRS2LLResult } from '../types';

export function DeflectionPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, startMapPick } = useWorkspace();

  const [lat, setLat] = useState<string>('-30');
  const [lon, setLon] = useState<string>('30');
  const [llInfo, setLlInfo] = useState<{ utm: string; mgrs: string } | null>(null);
  const [llError, setLlError] = useState<string | null>(null);

  const [aof, setAof] = useState<string>('2000');
  const [lpMgrs, setLpMgrs] = useState<string>('');
  const [ipMgrs, setIpMgrs] = useState<string>('');
  const [startLlText, setStartLlText] = useState<string>('');

  const [result, setResult] = useState<DeflectionResponse | null>(null);
  const [calcError, setCalcError] = useState<string | null>(null);

  const dLat = useDebouncedValue(lat, 200);
  const dLon = useDebouncedValue(lon, 200);
  const dAof = useDebouncedValue(aof, 250);
  const dLpMgrs = useDebouncedValue(lpMgrs, 250);
  const dIpMgrs = useDebouncedValue(ipMgrs, 250);

  useEffect(() => {
    const parsedLat = Number(dLat);
    const parsedLon = Number(dLon);
    if (dLat.trim() === '' || dLon.trim() === '' || Number.isNaN(parsedLat) || Number.isNaN(parsedLon)) {
      setLlInfo(null);
      setLlError(null);
      return;
    }

    const controller = new AbortController();
    apiPost<LL2MGRSResult>('/api/convert/ll2mgrs', { lat: parsedLat, lon: parsedLon }, controller.signal)
      .then((data) => {
        setLlInfo({ utm: data.utm, mgrs: data.mgrs });
        setLlError(null);
        setLpMgrs(data.mgrs);
        setIpMgrs(data.impact_mgrs);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setLlInfo(null);
        setLlError(`Conversion error: ${err instanceof Error ? err.message : String(err)}`);
      });

    return () => controller.abort();
  }, [dLat, dLon]);

  useEffect(() => {
    if (!dLpMgrs.trim()) {
      setStartLlText('');
      return;
    }
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dLpMgrs.trim() }, controller.signal)
      .then((data) => {
        setStartLlText(`Start Point (LL): ${data.lat.toFixed(5)}, ${data.lon.toFixed(5)}`);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setStartLlText(`Invalid MGRS: ${err instanceof Error ? err.message : String(err)}`);
      });
    return () => controller.abort();
  }, [dLpMgrs]);

  useEffect(() => {
    const parsedAof = Number(dAof);
    if (!dLpMgrs.trim() || !dIpMgrs.trim() || dAof.trim() === '' || Number.isNaN(parsedAof)) {
      setResult(null);
      setCalcError(null);
      return;
    }

    const controller = new AbortController();
    apiPost<DeflectionResponse>(
      '/api/deflection',
      { aof: parsedAof, lpmgrs: dLpMgrs.trim(), ipmgrs: dIpMgrs.trim() },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setCalcError(null);
        const styled = styleGeoJSON(data.overlays, 'deflection', (f) => {
          const kind = String(f.properties?.kind ?? '');
          if (kind === 'range') {
            return { strokeColor: '#14833b', strokeWidth: 2, strokeOpacity: 0.8, popup: '30 km Range Ring' };
          }
          if (kind === 'azimuth') {
            return { strokeColor: '#1976d2', strokeWidth: 3, popup: `Azimuth of Fire: ${parsedAof} mils` };
          }
          if (kind === 'gtl') {
            return { strokeColor: '#e32636', strokeWidth: 3, popup: `GTL: ${data.distance_m} m | Defl: ${data.deflection_mils} mils` };
          }
          if (kind === 'start') {
            return {
              pointColor: '#16803c',
              pointRadius: 8,
              pointCategory: 'major',
              label: 'Start Point',
              popup: `Deflection Start\nMGRS: ${dLpMgrs.trim()}`,
            };
          }
          return {
            pointColor: '#d62828',
            pointRadius: 8,
            pointCategory: 'major',
            label: 'End Point',
            popup: `Deflection End\nMGRS: ${dIpMgrs.trim()}`,
          };
        });

        upsertLayer(
          'deflection',
          {
            summary: `${data.deflection_mils} mils · ${data.distance_m.toLocaleString()} m`,
            geojson: styled,
            cameraHint: {
              bounds: extractBounds(styled),
              anchorLon: data.start.lon,
              maxZoom: 12,
              pitch: 45,
            },
          },
          isActive,
        );
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setCalcError(`Error computing metrics: ${err instanceof Error ? err.message : String(err)}`);
      });

    return () => controller.abort();
  }, [dAof, dLpMgrs, dIpMgrs, upsertLayer]);

  return (
    <div className="col-stack">
      <div className="card">
        <div className="card-header">Coordinates Conversion</div>
        <div className="card-body">
          <div className="row-2 mb-2">
            <div>
              <label className="form-label" htmlFor="def-lat">Latitude</label>
              <input
                id="def-lat"
                type="number"
                step="any"
                className="form-control"
                value={lat}
                onChange={(e) => setLat(e.target.value)}
              />
            </div>
            <div>
              <label className="form-label" htmlFor="def-lon">Longitude</label>
              <input
                id="def-lon"
                type="number"
                step="any"
                className="form-control"
                value={lon}
                onChange={(e) => setLon(e.target.value)}
              />
            </div>
          </div>
          <div className="text-muted small">
            {llError && <div>{llError}</div>}
            {llInfo && (
              <>
                <p className="mb-1">UTM: {llInfo.utm}</p>
                <p className="mb-0">MGRS: {llInfo.mgrs}</p>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Tactical Parameters</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="def-aof">Azimuth of Fire (mils)</label>
            <input
              id="def-aof"
              type="number"
              step="any"
              className="form-control"
              value={aof}
              onChange={(e) => setAof(e.target.value)}
            />
          </div>

          <div className="mb-1">
            <label className="form-label" htmlFor="def-lpmgrs">Start Point (MGRS)</label>
            <div className="input-group">
              <input
                id="def-lpmgrs"
                type="text"
                className="form-control"
                value={lpMgrs}
                onChange={(e) => setLpMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                title="Pick Start Point on the 3D Globe"
                onClick={() => startMapPick('Deflection Start Point', (c) => setLpMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          {startLlText && <div className="text-muted small mb-2">{startLlText}</div>}

          <div className="mb-2">
            <label className="form-label" htmlFor="def-ipmgrs">End Point (MGRS)</label>
            <div className="input-group">
              <input
                id="def-ipmgrs"
                type="text"
                className="form-control"
                value={ipMgrs}
                onChange={(e) => setIpMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                title="Pick End Point on the 3D Globe"
                onClick={() => startMapPick('Deflection End Point', (c) => setIpMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>

          <div className="text-muted small">
            {calcError && <div className="text-danger">{calcError}</div>}
            {result && (
              <>
                <p className="mb-1">UTM: {result.end.utm}</p>
                <p className="mb-0">
                  End Point (LL): {result.end.lat.toFixed(5)}, {result.end.lon.toFixed(5)}
                </p>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Fire Control Calculations</div>
        <div className="card-body">
          {result ? (
            <div className="metrics-grid">
              <div>
                <strong>Distance:</strong> {result.distance_m.toLocaleString()} m
              </div>
              <div>
                <strong>Bearing:</strong> {result.bearing_deg}&deg;
              </div>
              <div>
                <strong>Azimuth:</strong> {result.azimuth_mils} mils
              </div>
              <div>
                <strong>Deflection:</strong>{' '}
                <span className="text-danger fw-bold">{result.deflection_mils} mils</span>
              </div>
            </div>
          ) : (
            <div className="text-muted">Enter valid start and end MGRS points to calculate.</div>
          )}
        </div>
      </div>
    </div>
  );
}
