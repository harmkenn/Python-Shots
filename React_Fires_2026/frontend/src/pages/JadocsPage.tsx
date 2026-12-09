import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import { apiPost } from '../api/client';
import { TacticalMap } from '../components/TacticalMap';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import type {
  GeoJSONFeatureCollection,
  JadocsProcessResponse,
  JadocsUploadResponse,
  MGRS2LLResult,
} from '../types';

const DEFAULT_IMPACT_MGRS = '29RPR6518104660';
const PAGE_SIZE = 15;

export function JadocsPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [impactMgrs, setImpactMgrs] = useState(DEFAULT_IMPACT_MGRS);
  const [impactInfo, setImpactInfo] = useState<MGRS2LLResult | null>(null);
  const [impactError, setImpactError] = useState<string | null>(null);

  const [fileContents, setFileContents] = useState<string | null>(null);
  const [filename, setFilename] = useState<string>('');
  const [uploadMeta, setUploadMeta] = useState<JadocsUploadResponse | null>(null);
  const [uploadStatus, setUploadStatus] = useState<{ kind: 'text' | 'warning' | 'danger'; text: string }>({
    kind: 'text',
    text: 'Upload an Excel or CSV file.',
  });
  const [dragOver, setDragOver] = useState(false);

  const [sheet, setSheet] = useState<string>('');
  const [nameCol, setNameCol] = useState<string>('');
  const [descriptionCol, setDescriptionCol] = useState<string>('');
  const [typeCol, setTypeCol] = useState<string>('');
  const [latCol, setLatCol] = useState<string>('');
  const [lonCol, setLonCol] = useState<string>('');

  const [processed, setProcessed] = useState<JadocsProcessResponse | null>(null);
  const [processing, setProcessing] = useState(false);

  // Table state (sorting, filtering, pagination)
  const [sortCol, setSortCol] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [page, setPage] = useState(1);

  const dImpactMgrs = useDebouncedValue(impactMgrs, 250);

  // Decode impact MGRS for preview map and lat/lon display
  useEffect(() => {
    if (!dImpactMgrs.trim()) {
      setImpactInfo(null);
      setImpactError('Enter an impact point MGRS coordinate.');
      return;
    }
    const controller = new AbortController();
    apiPost<MGRS2LLResult>('/api/convert/mgrs2ll', { mgrs: dImpactMgrs.trim() }, controller.signal)
      .then((data) => {
        setImpactInfo(data);
        setImpactError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setImpactInfo(null);
        setImpactError(`Invalid MGRS coordinate: ${err instanceof Error ? err.message : String(err)}`);
      });
    return () => controller.abort();
  }, [dImpactMgrs]);

  const currentColumns = useMemo(() => {
    if (!uploadMeta) return [];
    const key = uploadMeta.sheets.length > 0 ? sheet || uploadMeta.sheets[0] : 'CSV';
    return uploadMeta.columns_by_sheet[key] ?? [];
  }, [uploadMeta, sheet]);

  function guessColumn(cols: string[], terms: string[]): string {
    const found = cols.find((c) => terms.some((t) => c.toLowerCase().includes(t)));
    return found ?? cols[0] ?? '';
  }

  function handleSheetChange(nextSheet: string) {
    setSheet(nextSheet);
    if (!uploadMeta) return;
    const cols = uploadMeta.columns_by_sheet[nextSheet] ?? [];
    setNameCol(guessColumn(cols, ['name', 'location', 'site']));
    setDescriptionCol(guessColumn(cols, ['description', 'desc', 'details']));
    setTypeCol(guessColumn(cols, ['type', 'category']));
    setLatCol(guessColumn(cols, ['latitude', 'lat']));
    setLonCol(guessColumn(cols, ['longitude', 'lon', 'lng']));
  }

  function loadFile(file: File) {
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = String(reader.result ?? '');
      setFileContents(dataUrl);
      setFilename(file.name);
      setUploadStatus({ kind: 'text', text: `Reading ${file.name}...` });
      try {
        const meta = await apiPost<JadocsUploadResponse>('/api/jadocs/upload', {
          contents: dataUrl,
          filename: file.name,
        });
        setUploadMeta(meta);
        setSheet(meta.selected_sheet ?? '');
        setNameCol(meta.guessed.name_col ?? '');
        setDescriptionCol(meta.guessed.description_col ?? '');
        setTypeCol(meta.guessed.type_col ?? '');
        setLatCol(meta.guessed.lat_col ?? '');
        setLonCol(meta.guessed.lon_col ?? '');
        setUploadStatus({
          kind: 'text',
          text: `Loaded ${meta.filename} (${meta.row_count} rows). Select columns and process.`,
        });
      } catch (err) {
        setUploadMeta(null);
        setUploadStatus({
          kind: 'danger',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    };
    reader.readAsDataURL(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
    const file = event.dataTransfer.files?.[0];
    if (file) loadFile(file);
  }

  async function handleProcess() {
    if (!fileContents) {
      setUploadStatus({ kind: 'warning', text: 'Upload a spreadsheet first.' });
      return;
    }
    setProcessing(true);
    try {
      const data = await apiPost<JadocsProcessResponse>('/api/jadocs/process', {
        contents: fileContents,
        filename,
        sheet: sheet || null,
        impact_mgrs: impactMgrs.trim(),
        name_col: nameCol,
        description_col: descriptionCol,
        type_col: typeCol,
        lat_col: latCol,
        lon_col: lonCol,
      });
      setProcessed(data);
      setSortCol(null);
      setSortAsc(true);
      setFilters({});
      setPage(1);
      setUploadStatus({ kind: 'text', text: data.message });
    } catch (err) {
      setProcessed(null);
      setUploadStatus({
        kind: 'danger',
        text: `Could not process locations: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      setProcessing(false);
    }
  }

  // Preview GeoJSON before spreadsheet is processed
  const mapGeoJson: GeoJSONFeatureCollection | null = useMemo(() => {
    if (processed) return processed.geojson;
    if (!impactInfo) return null;
    return {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'impact', label: 'Impact Point', details: 'Impact Point' },
          geometry: { type: 'Point', coordinates: [impactInfo.lon, impactInfo.lat] },
        },
      ],
    };
  }, [processed, impactInfo]);

  const mapCenter: [number, number] = processed
    ? processed.impact
    : impactInfo
      ? [impactInfo.lon, impactInfo.lat]
      : [-8, 30];

  // Filtered and sorted rows
  const filteredRows = useMemo(() => {
    if (!processed) return [];
    let list = processed.rows;
    const activeFilters = Object.entries(filters).filter(([, val]) => val.trim() !== '');
    if (activeFilters.length > 0) {
      list = list.filter((row) =>
        activeFilters.every(([col, query]) =>
          String(row[col] ?? '')
            .toLowerCase()
            .includes(query.trim().toLowerCase()),
        ),
      );
    }
    if (sortCol) {
      list = [...list].sort((a, b) => {
        const va = a[sortCol];
        const vb = b[sortCol];
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        if (typeof va === 'number' && typeof vb === 'number') {
          return sortAsc ? va - vb : vb - va;
        }
        return sortAsc
          ? String(va).localeCompare(String(vb))
          : String(vb).localeCompare(String(va));
      });
    }
    return list;
  }, [processed, filters, sortCol, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pagedRows = filteredRows.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  function toggleSort(col: string) {
    if (sortCol === col) {
      setSortAsc((prev) => !prev);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  }

  return (
    <div>
      <h2 className="mb-2">JADOCS Location Mapper</h2>
      <p className="text-muted mb-3">
        Upload a spreadsheet of locations, choose its name and coordinate columns, and sort them by
        distance from an impact point.
      </p>

      <div className="page-grid">
        <div className="col-stack">
          <div className="card">
            <div className="card-header">Impact point</div>
            <div className="card-body">
              <div className="mb-2">
                <label className="form-label" htmlFor="jd-impact">Impact Point (MGRS)</label>
                <input
                  id="jd-impact"
                  type="text"
                  className="form-control"
                  value={impactMgrs}
                  onChange={(e) => setImpactMgrs(e.target.value)}
                />
              </div>
              {impactError ? (
                <div className="alert alert-danger mb-0">{impactError}</div>
              ) : impactInfo ? (
                <div>
                  <p className="mb-1">
                    Latitude: {impactInfo.lat.toFixed(5)} | Longitude: {impactInfo.lon.toFixed(5)}
                  </p>
                  <p className="mb-0">Elevation: {impactInfo.elevation.toFixed(1)} meters</p>
                </div>
              ) : null}
            </div>
          </div>

          <div className="card">
            <div className="card-header">Location spreadsheet</div>
            <div className="card-body">
              <div
                className={`dropzone${dragOver ? ' drag-over' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
              >
                Drop an Excel or CSV file here, or <span style={{ color: '#78b4ff', textDecoration: 'underline' }}>browse</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".xlsx,.xls,.csv"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) loadFile(file);
                  }}
                />
              </div>

              <div className="mt-2 mb-3">
                {uploadStatus.kind === 'text' ? (
                  <div className="text-muted">{uploadStatus.text}</div>
                ) : (
                  <div className={`alert alert-${uploadStatus.kind} mb-0`}>{uploadStatus.text}</div>
                )}
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="jd-sheet">Sheet (Excel files)</label>
                <select
                  id="jd-sheet"
                  className="form-select"
                  value={sheet}
                  disabled={!uploadMeta || uploadMeta.sheets.length === 0}
                  onChange={(e) => handleSheetChange(e.target.value)}
                >
                  {(uploadMeta?.sheets ?? []).map((s) => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </select>
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="jd-name-col">Name column</label>
                <select
                  id="jd-name-col"
                  className="form-select"
                  value={nameCol}
                  disabled={currentColumns.length === 0}
                  onChange={(e) => setNameCol(e.target.value)}
                >
                  {currentColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="jd-desc-col">Description column</label>
                <select
                  id="jd-desc-col"
                  className="form-select"
                  value={descriptionCol}
                  disabled={currentColumns.length === 0}
                  onChange={(e) => setDescriptionCol(e.target.value)}
                >
                  {currentColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="jd-type-col">Type column</label>
                <select
                  id="jd-type-col"
                  className="form-select"
                  value={typeCol}
                  disabled={currentColumns.length === 0}
                  onChange={(e) => setTypeCol(e.target.value)}
                >
                  {currentColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>

              <div className="mb-2">
                <label className="form-label" htmlFor="jd-lat-col">Latitude column</label>
                <select
                  id="jd-lat-col"
                  className="form-select"
                  value={latCol}
                  disabled={currentColumns.length === 0}
                  onChange={(e) => setLatCol(e.target.value)}
                >
                  {currentColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>

              <div className="mb-3">
                <label className="form-label" htmlFor="jd-lon-col">Longitude column</label>
                <select
                  id="jd-lon-col"
                  className="form-select"
                  value={lonCol}
                  disabled={currentColumns.length === 0}
                  onChange={(e) => setLonCol(e.target.value)}
                >
                  {currentColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>

              <button
                type="button"
                className="btn btn-primary"
                disabled={processing}
                onClick={handleProcess}
              >
                {processing ? 'Processing...' : 'Process locations'}
              </button>
            </div>
          </div>
        </div>

        <div className="col-stack">
          <div className="card">
            <div className="card-header">Impact point and uploaded locations</div>
            <div className="card-body">
              <TacticalMap
                mode="jadocs"
                data={mapGeoJson}
                center={mapCenter}
                zoom={processed ? 5 : 8}
                pitch={processed ? 40 : 30}
                preview={!processed}
                height="650px"
                loading={processing}
                title="Map of impact point and uploaded locations"
              />
            </div>
          </div>

          <div className="card">
            <div className="card-header">Locations sorted by distance</div>
            <div className="card-body">
              {processed ? (
                <>
                  <div className="table-responsive">
                    <table className="data-table">
                      <thead>
                        <tr>
                          {processed.columns.map((col) => (
                            <th key={col} className="sortable" onClick={() => toggleSort(col)}>
                              <div>
                                {col}
                                {sortCol === col ? (sortAsc ? ' ▲' : ' ▼') : ''}
                              </div>
                              <input
                                type="text"
                                className="table-filter-input"
                                placeholder="Filter..."
                                value={filters[col] ?? ''}
                                onClick={(e) => e.stopPropagation()}
                                onChange={(e) => {
                                  setFilters((prev) => ({ ...prev, [col]: e.target.value }));
                                  setPage(1);
                                }}
                              />
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {pagedRows.map((row, idx) => (
                          <tr key={idx}>
                            {processed.columns.map((col) => (
                              <td key={col}>
                                {row[col] !== null && row[col] !== undefined ? String(row[col]) : ''}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="pagination-bar">
                    <span>
                      Showing {filteredRows.length === 0 ? 0 : (safePage - 1) * PAGE_SIZE + 1}–
                      {Math.min(safePage * PAGE_SIZE, filteredRows.length)} of {filteredRows.length} rows
                    </span>
                    <div className="pagination-controls">
                      <button
                        type="button"
                        className="btn btn-secondary"
                        disabled={safePage <= 1}
                        onClick={() => setPage((p) => Math.max(1, p - 1))}
                      >
                        Prev
                      </button>
                      <span>
                        Page {safePage} / {totalPages}
                      </span>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        disabled={safePage >= totalPages}
                        onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                      >
                        Next
                      </button>
                    </div>
                  </div>
                </>
              ) : (
                <div className="text-muted">
                  Upload and process a spreadsheet to view locations sorted by distance.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
