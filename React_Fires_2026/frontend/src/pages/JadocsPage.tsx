import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import { apiPost } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { extractBounds, styleGeoJSON } from '../utils/mapLayers';
import type {
  GeoJSONFeatureCollection,
  JadocsProcessResponse,
  JadocsUploadResponse,
  MGRS2LLResult,
} from '../types';

const DEFAULT_IMPACT_MGRS = '29RPR6518104660';

export function JadocsPage({ isActive }: { isActive: boolean }) {
  const { upsertLayer, setBottomPanel, setBottomDrawerOpen, setActiveBottomTab, startMapPick } =
    useWorkspace();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [impactMgrs, setImpactMgrs] = useState(DEFAULT_IMPACT_MGRS);
  const [impactInfo, setImpactInfo] = useState<MGRS2LLResult | null>(null);
  const [impactError, setImpactError] = useState<string | null>(null);

  const [fileContents, setFileContents] = useState<string | null>(null);
  const [filename, setFilename] = useState<string>('');
  const [uploadMeta, setUploadMeta] = useState<JadocsUploadResponse | null>(null);
  const [uploadStatus, setUploadStatus] = useState<{
    kind: 'text' | 'warning' | 'danger';
    text: string;
  }>({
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

  const dImpactMgrs = useDebouncedValue(impactMgrs, 250);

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
        // If no spreadsheet processed yet, show preview impact point on the main globe
        if (!processed) {
          const previewFc: GeoJSONFeatureCollection = {
            type: 'FeatureCollection',
            features: [
              {
                type: 'Feature',
                properties: {
                  toolId: 'jadocs',
                  kind: 'impact',
                  pointColor: '#d62828',
                  pointRadius: 9,
                  pointCategory: 'major',
                  label: 'JADOCS Impact',
                  popup: `JADOCS Impact Point\nMGRS: ${dImpactMgrs.trim()}`,
                },
                geometry: { type: 'Point', coordinates: [data.lon, data.lat] },
              },
            ],
          };
          upsertLayer(
            'jadocs',
            {
              summary: 'Impact preview',
              geojson: previewFc,
              cameraHint: { center: [data.lon, data.lat], zoom: 8, pitch: 30 },
            },
            isActive,
          );
        }
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setImpactInfo(null);
        setImpactError(`Invalid MGRS coordinate: ${err instanceof Error ? err.message : String(err)}`);
      });
    return () => controller.abort();
  }, [dImpactMgrs, processed, upsertLayer]);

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
      setUploadStatus({ kind: 'text', text: data.message });

      const styled = styleGeoJSON(data.geojson, 'jadocs', (f) => {
        const kind = String(f.properties?.kind ?? '');
        if (kind === 'impact') {
          return {
            pointColor: '#d62828',
            pointRadius: 9,
            pointCategory: 'major',
            label: 'JADOCS Impact',
            popup: `JADOCS Impact Point\nMGRS: ${impactMgrs.trim()}`,
          };
        }
        return {
          pointColor: '#3b82f6',
          pointRadius: 5.5,
          pointCategory: 'small',
          hoverLabel: String(f.properties?.label ?? 'Location'),
          popup: String(f.properties?.details ?? f.properties?.label ?? 'Location'),
        };
      });

      upsertLayer(
        'jadocs',
        {
          summary: `${data.rows.length} points (${filename})`,
          geojson: styled,
          cameraHint: {
            bounds: extractBounds(styled),
            anchorLon: data.impact[0],
            maxZoom: 14,
            pitch: 40,
          },
        },
        true,
      );

      setBottomPanel(
        'jadocs',
        {
          message: data.message,
          columns: data.columns,
          rows: data.rows,
        },
        true,
      );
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

  return (
    <div className="col-stack">
      <div className="card">
        <div className="card-header">Impact point</div>
        <div className="card-body">
          <div className="mb-2">
            <label className="form-label" htmlFor="jd-impact">Impact Point (MGRS)</label>
            <div className="input-group">
              <input
                id="jd-impact"
                type="text"
                className="form-control"
                value={impactMgrs}
                onChange={(e) => setImpactMgrs(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => startMapPick('JADOCS Impact Point', (c) => setImpactMgrs(c.mgrs))}
              >
                Pick
              </button>
            </div>
          </div>
          {impactError ? (
            <div className="alert alert-danger mb-0">{impactError}</div>
          ) : impactInfo ? (
            <div className="text-muted small">
              LL: {impactInfo.lat.toFixed(5)}, {impactInfo.lon.toFixed(5)} | Elev:{' '}
              {impactInfo.elevation.toFixed(1)} m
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
            Drop an Excel or CSV file here, or{' '}
            <span style={{ color: '#78b4ff', textDecoration: 'underline' }}>browse</span>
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

          <div className="mt-2 mb-2">
            {uploadStatus.kind === 'text' ? (
              <div className="text-muted small">{uploadStatus.text}</div>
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

          <div className="row-2 mb-3">
            <div>
              <label className="form-label" htmlFor="jd-lat-col">Latitude col</label>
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
            <div>
              <label className="form-label" htmlFor="jd-lon-col">Longitude col</label>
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
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={processing}
              onClick={handleProcess}
            >
              {processing ? 'Processing...' : 'Process locations'}
            </button>
            {processed && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setActiveBottomTab('jadocs');
                  setBottomDrawerOpen(true);
                }}
              >
                Open Table ({processed.rows.length}) ▴
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
