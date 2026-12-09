import { NavLink, Outlet } from 'react-router-dom';

const NAV_ITEMS = [
  { to: '/', label: 'Deflection', end: true },
  { to: '/b_points', label: 'Point to Point' },
  { to: '/c_polar', label: 'Polar Shot' },
  { to: '/d_afatds', label: 'AFATDS' },
  { to: '/e_physics', label: 'Physics Shot' },
  { to: '/f_sungrid', label: 'Sun Grid' },
  { to: '/g_sunnorth', label: 'Sun North' },
  { to: '/h_celgrid', label: 'Celestial Grid' },
  { to: '/i_celnorth', label: 'Celestial North' },
  { to: '/j_jadocs', label: 'JADOCS' },
];

export function Layout() {
  return (
    <div className="app-shell">
      <aside className="app-sidebar">
        <h3>React Fires v2026.2</h3>
        <h6 className="text-muted">by Ken Harmon</h6>
        <hr />
        <nav className="app-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `app-nav-link${isActive ? ' active' : ''}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="app-content">
        <Outlet />
      </main>
    </div>
  );
}
