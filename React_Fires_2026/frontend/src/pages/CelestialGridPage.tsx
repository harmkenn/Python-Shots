import { useEffect, useState } from 'react';
import { apiPost, getCurrentUtcParts } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { CelestialGridResponse } from '../types';

export function CelestialGridPage() {
  const [objectName, setObjectName] = useState('the Sun');
  const [utc, setUtc] = useState<UtcState>(() => getCurrentUtcParts());
  const [azimuth, setAzimuth] = useState('110');
  const [altitude, setAltitude] = useState('45');

  const [result, setResult] = useState<CelestialGridResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dUtc = useDebouncedValue(utc, 200);
  const dAzimuth = useDebouncedValue(azimuth, 250);
  const dAltitude = useDebouncedValue(altitude, 250);

  useEffect(() => {
    const azVal = Number(dAzimuth);
    const altVal = Number(dAltitude);
    if (!objectName || !dUtc.date || dAzimuth.trim() === '' || dAltitude.trim() === '' || Number.isNaN(azVal) || Number.isNaN(altVal)) {
      setResult(null);
      setError('Enter an object, UTC date/time, azimuth, and altitude.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<CelestialGridResponse>(
      '/api/celestial-grid',
      {
        object_name: objectName,
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        azimuth: azVal,
        altitude: altVal,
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
  }, [objectName, dUtc, dAzimuth, dAltitude]);

  return (
    <div>
      <h2 className="mb-2">Celestial Grid</h2>
      <p className="text-muted mb-3">
        Estimate your location from the direction and altitude of a celestial object.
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
            <div className="card-header">Observed direction</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="hc-az">Azimuth to object (degrees)</label>
                <input
                  id="hc-az"
                  type="number"
                  min={0}
                  max={360}
                  step="any"
                  className="form-control"
                  value={azimuth}
                  onChange={(e) => setAzimuth(e.target.value)}
                />
              </div>
              <div>
                <label className="form-label" htmlFor="hc-alt">Altitude to object (degrees)</label>
                <input
                  id="hc-alt"
                  type="number"
                  min={-90}
                  max={90}
                  step="any"
                  className="form-control"
                  value={altitude}
                  onChange={(e) => setAltitude(e.target.value)}
                />
              </div>
            </div>
          </div>

          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Calculated positions</div>
            <div className="card-body">
              {error ? (
                <div className="alert alert-danger mb-0">
                  Could not calculate the observer position: {error}
                </div>
              ) : result ? (
                <div className="metrics-grid">
                  <div className="span-full">
                    <strong>UTC time: </strong>
                    {result.utc_time}
                  </div>
                  <div>
                    <strong>{result.object_name} azimuth at 0&deg;, 0&deg;: </strong>
                    {result.body_azimuth_deg.toFixed(2)}&deg;
                  </div>
                  <div>
                    <strong>{result.object_name} altitude at 0&deg;, 0&deg;: </strong>
                    {result.body_altitude_deg.toFixed(2)}&deg;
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
                    <strong>Estimated observer coordinates: </strong>
                    {result.observer.lat.toFixed(5)}, {result.observer.lon.toFixed(5)}
                  </div>
                  <div>
                    <strong>Estimated observer MGRS: </strong>
                    {result.observer.mgrs}
                  </div>
                  <div>
                    <strong>Distance to {result.object_name}&apos;s sub-point: </strong>
                    {result.distance_m.toLocaleString()} meters
                  </div>
                  <div>
                    <strong>Calculated azimuth to {result.object_name}: </strong>
                    {result.bearing_to_object_deg.toFixed(2)}&deg;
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
            <div className="card-header">Sub-celestial point and estimated observer</div>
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
                title="Map showing the sub-celestial point and estimated observer location"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
