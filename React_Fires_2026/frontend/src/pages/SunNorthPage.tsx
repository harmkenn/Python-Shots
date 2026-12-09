import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { SunNorthResponse } from '../types';

export function SunNorthPage() {
  const [utc, setUtc] = useState<UtcState>({
    date: '2022-04-09',
    hour: 22,
    minute: 40,
    second: 0,
  });
  const [mgrs, setMgrs] = useState('32TPR9792346676');

  const [result, setResult] = useState<SunNorthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dUtc = useDebouncedValue(utc, 200);
  const dMgrs = useDebouncedValue(mgrs, 250);

  useEffect(() => {
    if (!dMgrs.trim() || !dUtc.date) {
      setResult(null);
      setError('Enter a location and UTC date/time.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<SunNorthResponse>(
      '/api/sun-north',
      {
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        mgrs: dMgrs.trim(),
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
  }, [dUtc, dMgrs]);

  return (
    <div>
      <h2>Get Your Position from the Location of the Sun</h2>
      <div className="page-grid">
        <div className="col-stack">
          <UtcTimeCard title="UTC date and time" utc={utc} onChange={setUtc} />

          <div className="card">
            <div className="card-header">Your location</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="sn-mgrs">Location (MGRS)</label>
                <input
                  id="sn-mgrs"
                  type="text"
                  className="form-control"
                  value={mgrs}
                  onChange={(e) => setMgrs(e.target.value)}
                />
              </div>
              {result ? (
                <div>
                  <p className="mb-1">
                    Latitude: {result.observer.lat.toFixed(5)} | Longitude: {result.observer.lon.toFixed(5)}
                  </p>
                  <p className="mb-0">MGRS: {mgrs.trim()}</p>
                </div>
              ) : error ? (
                <div className="text-muted">Could not decode the MGRS location.</div>
              ) : null}
            </div>
          </div>

          <LocationLookupCard onResult={(place) => setMgrs(place.mgrs)} />

          <div className="card">
            <div className="card-header">Sun position</div>
            <div className="card-body">
              {error ? (
                <div className="alert alert-danger mb-0">Could not calculate sun position: {error}</div>
              ) : result ? (
                <div className="metrics-grid">
                  <div className="span-full">
                    <strong>UTC time: </strong>
                    {result.utc_time}
                  </div>
                  <div>
                    <strong>Subsolar Point: </strong>
                    {result.subsolar.lat.toFixed(5)}, {result.subsolar.lon.toFixed(5)}
                  </div>
                  <div>
                    <strong>Subsolar MGRS: </strong>
                    {result.subsolar.mgrs}
                  </div>
                  <div>
                    <strong>Observer MGRS: </strong>
                    {result.observer.mgrs}
                  </div>
                  <div>
                    <strong>Distance to Subsolar Point: </strong>
                    {result.distance_m.toLocaleString()} meters
                  </div>
                  <div>
                    <strong>Azimuth to the Sun: </strong>
                    {result.azimuth_to_sun_deg.toFixed(2)}&deg;
                  </div>
                  <div>
                    <strong>Elevation to the Sun: </strong>
                    {result.elevation_to_sun_deg.toFixed(2)}&deg;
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
            <div className="card-header">Subsolar point and observer location</div>
            <div className="card-body">
              <TacticalMap
                mode="geojson"
                data={result?.map.geojson ?? null}
                center={result?.map.center ?? [0, 15]}
                bounds={result?.map.bounds}
                zoom={result?.map.zoom ?? 3}
                pitch={40}
                height="700px"
                loading={loading}
                title="Map showing the subsolar point, observer, and direction to the Sun"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
