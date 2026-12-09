import { useEffect, useState } from 'react';
import { apiPost, getCurrentUtcParts } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { CelestialNorthResponse } from '../types';

export function CelestialNorthPage() {
  const [objectName, setObjectName] = useState('the Sun');
  const [utc, setUtc] = useState<UtcState>(() => getCurrentUtcParts());
  const [mgrs, setMgrs] = useState('32TPR9792346676');

  const [result, setResult] = useState<CelestialNorthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dUtc = useDebouncedValue(utc, 200);
  const dMgrs = useDebouncedValue(mgrs, 250);

  useEffect(() => {
    if (!dMgrs.trim() || !objectName || !dUtc.date) {
      setResult(null);
      setError('Enter a location, celestial object, and UTC date/time.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<CelestialNorthResponse>(
      '/api/celestial-north',
      {
        object_name: objectName,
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
  }, [objectName, dUtc, dMgrs]);

  return (
    <div>
      <h2 className="mb-2">Celestial North</h2>
      <p className="text-muted mb-3">
        Find the azimuth and altitude of a celestial object from your location.
      </p>
      <div className="page-grid">
        <div className="col-stack">
          <UtcTimeCard
            title="Celestial object and UTC time"
            utc={utc}
            onChange={setUtc}
            celestialObject={objectName}
            onCelestialObjectChange={setObjectName}
          />

          <div className="card">
            <div className="card-header">Observer location</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="cn-mgrs">Location (MGRS)</label>
                <input
                  id="cn-mgrs"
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
            <div className="card-header">Celestial object position</div>
            <div className="card-body">
              {error ? (
                <div className="alert alert-danger mb-0">
                  Could not calculate celestial position: {error}
                </div>
              ) : result ? (
                <div className="metrics-grid">
                  <div className="span-full">
                    <strong>UTC time: </strong>
                    {result.utc_time}
                  </div>
                  <div>
                    <strong>Azimuth to {result.object_name}: </strong>
                    {result.azimuth_deg.toFixed(2)}&deg;
                  </div>
                  <div>
                    <strong>Altitude to {result.object_name}: </strong>
                    {result.altitude_deg.toFixed(2)}&deg;
                  </div>
                  <div>
                    <strong>Observer MGRS: </strong>
                    {result.observer.mgrs}
                  </div>
                  <div>
                    <strong>Sub-celestial coordinates: </strong>
                    {result.sub_celestial.lat.toFixed(5)}, {result.sub_celestial.lon.toFixed(5)}
                  </div>
                  <div>
                    <strong>Sub-celestial MGRS: </strong>
                    {result.sub_celestial.mgrs}
                  </div>
                  <div>
                    <strong>Distance to sub-celestial point: </strong>
                    {result.distance_m.toLocaleString()} meters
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
            <div className="card-header">Sub-celestial point and observer</div>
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
                title="Map showing the sub-celestial point, observer, and direction to the object"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
