import { BrowserRouter } from 'react-router-dom';
import { WorkspaceProvider } from './context/WorkspaceContext';
import { WorkbenchLayout } from './components/WorkbenchLayout';

export default function App() {
  return (
    <BrowserRouter>
      <WorkspaceProvider>
        <WorkbenchLayout />
      </WorkspaceProvider>
    </BrowserRouter>
  );
}
