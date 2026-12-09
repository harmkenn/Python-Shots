import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { DeflectionPage } from './pages/DeflectionPage';
import { PointToPointPage } from './pages/PointToPointPage';
import { PolarShotPage } from './pages/PolarShotPage';
import { AfatdsPage } from './pages/AfatdsPage';
import { PhysicsShotPage } from './pages/PhysicsShotPage';
import { SunGridPage } from './pages/SunGridPage';
import { SunNorthPage } from './pages/SunNorthPage';
import { CelestialGridPage } from './pages/CelestialGridPage';
import { CelestialNorthPage } from './pages/CelestialNorthPage';
import { JadocsPage } from './pages/JadocsPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<DeflectionPage />} />
          <Route path="/b_points" element={<PointToPointPage />} />
          <Route path="/c_polar" element={<PolarShotPage />} />
          <Route path="/d_afatds" element={<AfatdsPage />} />
          <Route path="/e_physics" element={<PhysicsShotPage />} />
          <Route path="/f_sungrid" element={<SunGridPage />} />
          <Route path="/g_sunnorth" element={<SunNorthPage />} />
          <Route path="/h_celgrid" element={<CelestialGridPage />} />
          <Route path="/i_celnorth" element={<CelestialNorthPage />} />
          <Route path="/j_jadocs" element={<JadocsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
