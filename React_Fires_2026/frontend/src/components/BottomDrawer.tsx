import { useMemo, useState } from 'react';
import { useWorkspace, type BottomTabId } from '../context/WorkspaceContext';
import { TrajectoryChart } from './TrajectoryChart';

const PAGE_SIZE = 15;

export function BottomDrawer() {
  const {
    bottomPanels,
    bottomDrawerOpen,
    setBottomDrawerOpen,
    activeBottomTab,
    setActiveBottomTab,
  } = useWorkspace();

  const [tall, setTall] = useState(false);

  // JADOCS table controls
  const [sortCol, setSortCol] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [page, setPage] = useState(1);

  const availableTabs = useMemo(() => {
    const tabs: { id: BottomTabId; label: string; badge?: string }[] = [];
    if (bottomPanels.afatds) {
      tabs.push({ id: 'afatds', label: 'AFATDS Trajectory', badge: bottomPanels.afatds.summary });
    }
    if (bottomPanels.physics) {
      tabs.push({ id: 'physics', label: 'Physics Trajectory & Samples', badge: bottomPanels.physics.summary });
    }
    if (bottomPanels.jadocs) {
      tabs.push({
        id: 'jadocs',
        label: 'JADOCS Locations',
        badge: `${bottomPanels.jadocs.rows.length} rows`,
      });
    }
    return tabs;
  }, [bottomPanels]);

  const currentTab: BottomTabId | null = useMemo(() => {
    if (activeBottomTab && availableTabs.some((t) => t.id === activeBottomTab)) {
      return activeBottomTab;
    }
    return availableTabs[0]?.id ?? null;
  }, [activeBottomTab, availableTabs]);

  // JADOCS filtered & sorted rows
  const jadocsData = bottomPanels.jadocs;
  const filteredRows = useMemo(() => {
    if (!jadocsData) return [];
    let list = jadocsData.rows;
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
  }, [jadocsData, filters, sortCol, sortAsc]);

  if (availableTabs.length === 0) {
    return null;
  }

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
    <section
      className={`bottom-drawer${bottomDrawerOpen ? ' open' : ' collapsed'}${tall && bottomDrawerOpen ? ' tall' : ''}`}
      aria-label="Charts and data drawer"
    >
      <div className="bottom-drawer-header">
        <div className="bottom-drawer-tabs">
          {availableTabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`bottom-tab-btn${currentTab === tab.id ? ' active' : ''}`}
              onClick={() => {
                setActiveBottomTab(tab.id);
                if (!bottomDrawerOpen) setBottomDrawerOpen(true);
              }}
            >
              <span>{tab.label}</span>
              {tab.badge && <span className="bottom-tab-badge">{tab.badge}</span>}
            </button>
          ))}
        </div>

        <div className="bottom-drawer-actions">
          {bottomDrawerOpen && (
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={() => setTall((t) => !t)}
              title={tall ? 'Standard drawer height' : 'Expand drawer height'}
            >
              {tall ? 'Compact' : 'Tall'}
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-xs"
            onClick={() => setBottomDrawerOpen(!bottomDrawerOpen)}
          >
            {bottomDrawerOpen ? 'Collapse ▾' : 'Expand ▴'}
          </button>
        </div>
      </div>

      {bottomDrawerOpen && currentTab && (
        <div className="bottom-drawer-body">
          {currentTab === 'afatds' && bottomPanels.afatds && (
            <TrajectoryChart
              title={bottomPanels.afatds.title}
              data={bottomPanels.afatds.trajectory}
              height={tall ? 360 : 250}
            />
          )}

          {currentTab === 'physics' && bottomPanels.physics && (
            <div className="physics-drawer-grid">
              <div>
                <TrajectoryChart
                  title={bottomPanels.physics.title}
                  data={bottomPanels.physics.trajectory}
                  height={tall ? 350 : 250}
                  equalAspect
                  maxDistanceOverride={bottomPanels.physics.modelRange}
                />
              </div>
              <div className="table-responsive">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Time (s)</th>
                      <th>Distance (m)</th>
                      <th>Height (m)</th>
                      <th>Drift (m)</th>
                      <th>Velocity (m/s)</th>
                      <th>QE (mils)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {bottomPanels.physics.samples.map((row, idx) => (
                      <tr key={idx}>
                        <td>{row.t2 !== null ? row.t2.toFixed(2) : '—'}</td>
                        <td>{row.x2 !== null ? row.x2.toFixed(2) : '—'}</td>
                        <td>{row.y2 !== null ? row.y2.toFixed(2) : '—'}</td>
                        <td>{row.z2 !== null ? row.z2.toFixed(2) : '—'}</td>
                        <td>{row.v2 !== null ? row.v2.toFixed(2) : '—'}</td>
                        <td>{row.qe2 !== null ? row.qe2.toFixed(2) : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {currentTab === 'jadocs' && jadocsData && (
            <div>
              <div className="table-responsive">
                <table className="data-table">
                  <thead>
                    <tr>
                      {jadocsData.columns.map((col) => (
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
                        {jadocsData.columns.map((col) => (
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
                    className="btn btn-secondary btn-xs"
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
                    className="btn btn-secondary btn-xs"
                    disabled={safePage >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  >
                    Next
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
