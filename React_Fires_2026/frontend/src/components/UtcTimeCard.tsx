import { getCurrentUtcParts } from '../api/client';
import { CELESTIAL_OBJECTS } from '../types';

export interface UtcState {
  date: string;
  hour: number;
  minute: number;
  second: number;
}

interface UtcTimeCardProps {
  title: string;
  utc: UtcState;
  onChange: (next: UtcState) => void;
  celestialObject?: string;
  onCelestialObjectChange?: (obj: string) => void;
}

export function UtcTimeCard({
  title,
  utc,
  onChange,
  celestialObject,
  onCelestialObjectChange,
}: UtcTimeCardProps) {
  function handleUseCurrentUtc() {
    onChange(getCurrentUtcParts());
  }

  return (
    <div className="card">
      <div className="card-header">{title}</div>
      <div className="card-body">
        {celestialObject !== undefined && onCelestialObjectChange && (
          <div className="mb-2">
            <label className="form-label">Celestial Object</label>
            <select
              className="form-select"
              value={celestialObject}
              onChange={(e) => onCelestialObjectChange(e.target.value)}
            >
              {CELESTIAL_OBJECTS.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="mb-2">
          <label className="form-label">Date (UTC)</label>
          <input
            type="date"
            className="form-control"
            value={utc.date}
            onChange={(e) => onChange({ ...utc, date: e.target.value })}
          />
        </div>

        <div className="row-3 mb-2">
          <div>
            <label className="form-label">Hour</label>
            <input
              type="number"
              className="form-control"
              min={0}
              max={23}
              value={utc.hour}
              onChange={(e) => onChange({ ...utc, hour: Number(e.target.value) })}
            />
          </div>
          <div>
            <label className="form-label">Minute</label>
            <input
              type="number"
              className="form-control"
              min={0}
              max={59}
              value={utc.minute}
              onChange={(e) => onChange({ ...utc, minute: Number(e.target.value) })}
            />
          </div>
          <div>
            <label className="form-label">Second</label>
            <input
              type="number"
              className="form-control"
              min={0}
              max={59}
              value={utc.second}
              onChange={(e) => onChange({ ...utc, second: Number(e.target.value) })}
            />
          </div>
        </div>

        <button type="button" className="btn btn-secondary" onClick={handleUseCurrentUtc}>
          Use current UTC time
        </button>
      </div>
    </div>
  );
}
