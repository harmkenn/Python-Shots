import { useEffect, useState } from 'react';
import { apiPost } from '../api/client';
import { LocationLookupCard } from '../components/LocationLookupCard';
import { TacticalMap } from '../components/TacticalMap';
import { UtcTimeCard, type UtcState } from '../components/UtcTimeCard';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type { SunGridResponse } from '../types';

export function SunGridPage() {
  const [utc, setUtc] = useState<UtcState>({
    date: '2022-04-09',
    hour: 22,
    minute: 40,
    second: 0,
  });
  const [azimuth, setAzimuth] = useState('110');
  const [verticalAngle, setVerticalAngle] = useState('45');

  const [result, setResult] = useState<SunGridResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const dUtc = useDebouncedValue(utc, 200);
  const dAzimuth = useDebouncedValue(azimuth, 250);
  const dVerticalAngle = useDebouncedValue(verticalAngle, 250);

  useEffect(() => {
    const azVal = Number(dAzimuth);
    const vaVal = Number(dVerticalAngle);
    if (!dUtc.date || dAzimuth.trim() === '' || dVerticalAngle.trim() === '' || Number.isNaN(azVal) || Number.isNaN(vaVal)) {
      setResult(null);
      setError('Enter a UTC date/time, sun azimuth, and vertical angle.');
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    apiPost<SunGridResponse>(
      '/api/sun-grid',
      {
        date: dUtc.date,
        hour: dUtc.hour,
        minute: dUtc.minute,
        second: dUtc.second,
        azimuth: azVal,
        vertical_angle: vaVal,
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
  }, [dUtc, dAzimuth, dVerticalAngle]);

  return (
    <div>
      <h2>Get Your Position from the Sun</h2>
      <div className="page-grid">
        <div className="col-stack">
          <UtcTimeCard title="UTC date and time" utc={utc} onChange={setUtc} />

          <div className="card">
            <div className="card-header">Sun observation</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="sg-az">Azimuth to the Sun (degrees)</label>
                <input
                  id="sg-az"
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
                <label className="form-label" htmlFor="sg-va">Vertical Angle to the Sun (degrees)</label>
                <input
                  id="sg-va"
                  type="number"
                  min={0}
                  max={90}
                  step="any"
                  className="form-control"
                  value={verticalAngle}
                  onChange={(e) => setVerticalAngle(e.target.value)}
                />
              </div>
            </div>
          </div>

          <LocationLookupCard />

          <div className="card">
            <div className="card-header">Calculated coordinates</div>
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
                    <strong>Observer Location: </strong>
                    {result.observer.lat.toFixed(5)}, {result.observer.lon.toFixed(5)}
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
                    <strong>Azimuth to Sun: </strong>
                    {result.azimuth_to_sun_deg.toFixed(2)}&deg;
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
                title="Map showing the subsolar point and observer location"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
