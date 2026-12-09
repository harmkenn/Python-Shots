# React Fires 2026

A React + TypeScript + FastAPI duplicate of `Dash_Shots_2026`, featuring all ten tactical, geodetic, ballistic, solar, celestial, and JADOCS tools with native 3D MapLibre terrain/globe rendering and identical Python calculation and ML models.

## Running Locally (Single Server)

1. Build the React frontend:
   ```powershell
   cd React_Fires_2026\frontend
   npm install
   npm run build
   ```
2. Start the FastAPI server (serves both `/api/*` and the built React SPA on port 8080):
   ```powershell
   cd React_Fires_2026
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
   ```
3. Open `http://localhost:8080`.

## Development Mode (Hot Reload)

Run the backend on port 8080 and the Vite dev server on port 5173 (proxies `/api` to `http://127.0.0.1:8080`):
```powershell
# Terminal 1 (from React_Fires_2026)
python -m uvicorn backend.main:app --reload --port 8080

# Terminal 2 (from React_Fires_2026\frontend)
npm run dev
```

## Optional Environment Variables
- `GOOGLE_MAPS_API_KEY` (or `GOOGLE_API_KEY`): Enables Google Geocoding location lookup.
