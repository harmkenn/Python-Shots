import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { DeflectionResponse, LL2MGRSResult, MGRS2LLResult } from '../types';

export function DeflectionPage() {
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
  const [loading, setLoading] = useState(false);

  const dLat = useDebouncedValue(lat, 200);
  const dLon = useDebouncedValue(lon, 200);
  const dAof = useDebouncedValue(aof, 250);
  const dLpMgrs = useDebouncedValue(lpMgrs, 250);
  const dIpMgrs = useDebouncedValue(ipMgrs, 250);

  // Convert Lat/Lon -> UTM & MGRS and auto-populate Start & End MGRS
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

  // Display Start Point LL whenever Start MGRS changes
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

  // Calculate deflection metrics & map overlays
  useEffect(() => {
    const parsedAof = Number(dAof);
    if (!dLpMgrs.trim() || !dIpMgrs.trim() || dAof.trim() === '' || Number.isNaN(parsedAof)) {
      setResult(null);
      setCalcError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<DeflectionResponse>(
      '/api/deflection',
      { aof: parsedAof, lpmgrs: dLpMgrs.trim(), ipmgrs: dIpMgrs.trim() },
      controller.signal,
    )
      .then((data) => {
        setResult(data);
        setCalcError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setCalcError(`Error computing metrics: ${err instanceof Error ? err.message : String(err)}`);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [dAof, dLpMgrs, dIpMgrs]);

  return (
    <div>
      <h2>Deflection</h2>
      <div className="page-grid">
        <div className="col-stack">
          <div className="card">
            <div className="card-header">Coordinates Lookup &amp; Conversion</div>
            <div className="card-body">
              <div className="row-2 mb-3">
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

              <div className="mb-3 text-muted">
                {llError && <div>{llError}</div>}
                {llInfo && (
                  <>
                    <p className="mb-1">UTM: {llInfo.utm}</p>
                    <p className="mb-0">MGRS: {llInfo.mgrs}</p>
                  </>
                )}
              </div>

              <hr />

              <label className="form-label">Lookup Identifier</label>
              <LocationLookupCard
                embedded
                buttonLabel="Search"
                placeholder="Enter a place or address..."
                minChars={1}
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Tactical Parameters</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="def-aof">Azimuth of Fire (mils):</label>
                <input
                  id="def-aof"
                  type="number"
                  step="any"
                  className="form-control"
                  value={aof}
                  onChange={(e) => setAof(e.target.value)}
                />
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="def-lpmgrs">Start Point (MGRS):</label>
                <input
                  id="def-lpmgrs"
                  type="text"
                  className="form-control"
                  value={lpMgrs}
                  onChange={(e) => setLpMgrs(e.target.value)}
                />
              </div>
              {startLlText && <div className="text-muted mb-3">{startLlText}</div>}

              <div className="mb-3">
                <label className="form-label" htmlFor="def-ipmgrs">End Point (MGRS):</label>
                <input
                  id="def-ipmgrs"
                  type="text"
                  className="form-control"
                  value={ipMgrs}
                  onChange={(e) => setIpMgrs(e.target.value)}
                />
              </div>

              <div className="text-muted">
                {calcError && <div>{calcError}</div>}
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
        </div>

        <div className="col-stack">
          <div className="card">
            <div className="card-header">Interactive Tactical Map</div>
            <div className="card-body">
              <TacticalMap
                mode="deflection"
                data={result?.overlays ?? null}
                center={result?.center ?? [30, -30]}
                zoom={9}
                pitch={45}
                height="500px"
                loading={loading}
                title="OpenStreetMap tactical map with terrain"
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Fire Control Calculations</div>
            <div className="card-body">
              {result ? (
                <div className="metrics-grid">
                  <div>
                    <strong>Distance:</strong> {result.distance_m} meters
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
      </div>
    </div>
  );
}
