import { useState, type FormEvent } from 'react';
import { apiPost } from '../api/client';
import type { LookupResult } from '../types';

interface LocationLookupCardProps {
  title?: string;
  buttonLabel?: string;
  placeholder?: string;
  minChars?: number;
  embedded?: boolean;
  onResult?: (result: LookupResult) => void;
}

export function LocationLookupCard({
  title = 'Location lookup',
  buttonLabel = 'Lookup',
  placeholder = 'Place or address (3+ characters)',
  minChars = 3,
  embedded = false,
  onResult,
}: LocationLookupCardProps) {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<LookupResult | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = query.trim();
    if (trimmed.length < minChars) {
      setResult(null);
      setError(null);
      setNotice(
        minChars > 1
          ? 'Enter at least three characters to search.'
          : 'Enter a place or address to search.',
      );
      return;
    }

    setLoading(true);
    setNotice(null);
    setError(null);
    try {
      const data = await apiPost<LookupResult>('/api/lookup', { query: trimmed });
      setResult(data);
      onResult?.(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  const content = (
    <>
      <form onSubmit={handleSubmit}>
        <div className="input-group mb-2">
          <input
            type="text"
            className="form-control"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={placeholder}
          />
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? '...' : buttonLabel}
          </button>
        </div>
      </form>
      {notice && <div className="text-muted">{notice}</div>}
      {error && <div className="alert alert-danger mb-0">Lookup error: {error}</div>}
      {result && (
        <div className={embedded ? 'mt-2 text-info' : ''}>
          <p className="mb-1 fw-bold">{result.address}</p>
          <p className="mb-1">
            Lat: {result.lat} | Lon: {result.lon}
          </p>
          <p className="mb-1">MGRS: {result.mgrs}</p>
          <p className="mb-0">Alt: {result.altitude.toFixed(2)} meters</p>
        </div>
      )}
    </>
  );

  if (embedded) {
    return content;
  }

  return (
    <div className="card">
      <div className="card-header">{title}</div>
      <div className="card-body">{content}</div>
    </div>
  );
}
