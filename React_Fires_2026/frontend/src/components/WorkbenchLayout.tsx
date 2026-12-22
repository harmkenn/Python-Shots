import { useEffect, useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  getToolByPath,
  TOOL_DEFS,
  useWorkspace,
  type ToolId,
} from '../context/WorkspaceContext';
import { MainGlobeMap } from './MainGlobeMap';
import { BottomDrawer } from './BottomDrawer';
import { DeflectionPage } from '../pages/DeflectionPage';
import { PointToPointPage } from '../pages/PointToPointPage';
import { PolarShotPage } from '../pages/PolarShotPage';
import { AfatdsPage } from '../pages/AfatdsPage';
import { PhysicsShotPage } from '../pages/PhysicsShotPage';
import { SunGridPage } from '../pages/SunGridPage';
import { SunNorthPage } from '../pages/SunNorthPage';
import { CelestialGridPage } from '../pages/CelestialGridPage';
import { CelestialNorthPage } from '../pages/CelestialNorthPage';
import { JadocsPage } from '../pages/JadocsPage';

function renderToolPanel(id: ToolId, isActive: boolean) {
  switch (id) {
    case 'deflection':
      return <DeflectionPage isActive={isActive} />;
    case 'point-to-point':
      return <PointToPointPage isActive={isActive} />;
    case 'polar':
      return <PolarShotPage isActive={isActive} />;
    case 'afatds':
      return <AfatdsPage isActive={isActive} />;
    case 'physics':
      return <PhysicsShotPage isActive={isActive} />;
    case 'sun-grid':
      return <SunGridPage isActive={isActive} />;
    case 'sun-north':
      return <SunNorthPage isActive={isActive} />;
    case 'celestial-grid':
      return <CelestialGridPage isActive={isActive} />;
    case 'celestial-north':
      return <CelestialNorthPage isActive={isActive} />;
    case 'jadocs':
      return <JadocsPage isActive={isActive} />;
  }
}

export function WorkbenchLayout() {
  const location = useLocation();
  const activeTool = getToolByPath(location.pathname);
  const { layers, focusLayer, bottomPanels, setActiveBottomTab } = useWorkspace();

  const [toolPanelOpen, setToolPanelOpen] = useState(true);
  const [visitedTools, setVisitedTools] = useState<ToolId[]>([activeTool.id]);

  // Lazy-mount each tool panel on first visit so stacked layers & form state persist
  useEffect(() => {
    setVisitedTools((prev) => (prev.includes(activeTool.id) ? prev : [...prev, activeTool.id]));
    if (
      (activeTool.id === 'afatds' && bottomPanels.afatds) ||
      (activeTool.id === 'physics' && bottomPanels.physics) ||
      (activeTool.id === 'jadocs' && bottomPanels.jadocs)
    ) {
      setActiveBottomTab(activeTool.id);
    }
  }, [activeTool.id, bottomPanels, setActiveBottomTab]);

  const activeLayer = layers[activeTool.id];

  return (
    <div className="workbench-shell">
      {/* Left Tool Rail */}
      <aside className="tool-rail">
        <div className="tool-rail-brand">
          <h3>React Fires v2026.2</h3>
          <div className="text-muted small">by Ken Harmon</div>
        </div>
        <hr />
        <nav className="tool-rail-nav" aria-label="Tactical tools">
          {TOOL_DEFS.map((tool) => {
            const layer = layers[tool.id];
            const hasVisibleLayer = Boolean(layer?.visible);
            const hasHiddenLayer = Boolean(layer && !layer.visible);
            return (
              <NavLink
                key={tool.id}
                to={tool.path}
                end={tool.path === '/'}
                onClick={() => setToolPanelOpen(true)}
                className={({ isActive }) => `tool-rail-link${isActive ? ' active' : ''}`}
              >
                <span className="tool-rail-label">{tool.label}</span>
                {hasVisibleLayer && (
                  <span
                    className="tool-layer-dot active"
                    style={{ backgroundColor: tool.accent }}
                    title="Active layer visible on globe"
                  />
                )}
                {hasHiddenLayer && (
                  <span
                    className="tool-layer-dot hidden-layer"
                    style={{ borderColor: tool.accent }}
                    title="Layer loaded (hidden)"
                  />
                )}
              </NavLink>
            );
          })}
        </nav>
      </aside>

      {/* Docked Collapsible Tool Inspector Panel */}
      <section className={`tool-drawer${toolPanelOpen ? ' open' : ' collapsed'}`}>
        {toolPanelOpen ? (
          <>
            <header className="tool-drawer-header">
              <div className="tool-drawer-title">
                <span className="layer-dot" style={{ backgroundColor: activeTool.accent }} />
                <span>{activeTool.label}</span>
              </div>
              <div className="tool-drawer-header-actions">
                {activeLayer && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-xs"
                    title="Focus globe on this tool's layer"
                    onClick={() => focusLayer(activeTool.id)}
                  >
                    Focus ◎
                  </button>
                )}
                <button
                  type="button"
                  className="icon-btn"
                  title="Collapse tool panel"
                  onClick={() => setToolPanelOpen(false)}
                >
                  «
                </button>
              </div>
            </header>
            <div className="tool-drawer-body">
              {visitedTools.map((toolId) => {
                const isActive = toolId === activeTool.id;
                return (
                  <div key={toolId} className={isActive ? 'tool-panel-active' : 'tool-panel-hidden'}>
                    {renderToolPanel(toolId, isActive)}
                  </div>
                );
              })}
            </div>
          </>
        ) : (
          <button
            type="button"
            className="tool-drawer-expand-strip"
            title={`Show ${activeTool.label} controls`}
            onClick={() => setToolPanelOpen(true)}
          >
            <span>»</span>
            <span className="vertical-label">{activeTool.label}</span>
          </button>
        )}
      </section>

      {/* Main Stage: Persistent 3D Globe + Collapsible Bottom Drawer */}
      <main className="main-stage">
        <MainGlobeMap />
        <BottomDrawer />
      </main>
    </div>
  );
}
