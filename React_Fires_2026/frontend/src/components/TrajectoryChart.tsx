import { useMemo, useState } from 'react';
import type { TrajectoryPoint } from '../types';

interface TrajectoryChartProps {
  title: string;
  data: TrajectoryPoint[];
  height?: number;
  equalAspect?: boolean;
  maxDistanceOverride?: number;
}

function niceTicks(minVal: number, maxVal: number, count = 6): number[] {
  const span = Math.max(maxVal - minVal, 1);
  const rawStep = span / count;
  const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const normalized = rawStep / magnitude;
  const niceStep =
    normalized <= 1 ? magnitude : normalized <= 2 ? 2 * magnitude : normalized <= 5 ? 5 * magnitude : 10 * magnitude;

  const start = Math.ceil(minVal / niceStep) * niceStep;
  const ticks: number[] = [];
  for (let v = start; v <= maxVal + niceStep * 0.001; v += niceStep) {
    ticks.push(Math.round(v * 1000) / 1000);
  }
  return ticks;
}

export function TrajectoryChart({
  title,
  data,
  height = 360,
  equalAspect = false,
  maxDistanceOverride,
}: TrajectoryChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const viewWidth = 820;
  const viewHeight = height;
  const margin = { top: 44, right: 28, bottom: 52, left: 68 };
  const plotW = viewWidth - margin.left - margin.right;
  const plotH = viewHeight - margin.top - margin.bottom;

  const bounds = useMemo(() => {
    if (!data.length) {
      return { xMin: 0, xMax: 1000, yMin: 0, yMax: 1000 };
    }
    const maxDist = Math.max(
      maxDistanceOverride ?? 0,
      ...data.map((d) => d.distance),
      1,
    );
    const maxH = Math.max(...data.map((d) => d.height), 1);
    const minH = Math.min(0, ...data.map((d) => d.height));

    if (equalAspect) {
      const metersPerPxX = maxDist / plotW;
      const neededHeightSpan = Math.max(maxH - minH, 1) * 1.12;
      const aspectHeightSpan = Math.max(neededHeightSpan, metersPerPxX * plotH);
      return {
        xMin: 0,
        xMax: maxDist,
        yMin: minH,
        yMax: minH + aspectHeightSpan,
      };
    }

    return {
      xMin: 0,
      xMax: maxDist * 1.03,
      yMin: minH,
      yMax: maxH * 1.08,
    };
  }, [data, equalAspect, maxDistanceOverride, plotH, plotW]);

  const xScale = (x: number) =>
    margin.left + ((x - bounds.xMin) / Math.max(bounds.xMax - bounds.xMin, 1)) * plotW;
  const yScale = (y: number) =>
    margin.top + plotH - ((y - bounds.yMin) / Math.max(bounds.yMax - bounds.yMin, 1)) * plotH;

  const pathD = useMemo(() => {
    if (!data.length) return '';
    return data
      .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xScale(pt.distance).toFixed(1)},${yScale(pt.height).toFixed(1)}`)
      .join(' ');
  }, [data, bounds]);

  const areaD = useMemo(() => {
    if (!data.length) return '';
    const baseY = yScale(bounds.yMin).toFixed(1);
    const firstX = xScale(data[0].distance).toFixed(1);
    const lastX = xScale(data[data.length - 1].distance).toFixed(1);
    return `${pathD} L${lastX},${baseY} L${firstX},${baseY} Z`;
  }, [data, pathD, bounds]);

  const xTicks = useMemo(() => niceTicks(bounds.xMin, bounds.xMax, 6), [bounds]);
  const yTicks = useMemo(() => niceTicks(bounds.yMin, bounds.yMax, 5), [bounds]);

  function handleMouseMove(e: React.MouseEvent<SVGSVGElement>) {
    if (!data.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * viewWidth;
    const distVal = bounds.xMin + ((relX - margin.left) / plotW) * (bounds.xMax - bounds.xMin);
    if (relX < margin.left || relX > viewWidth - margin.right) {
      setHoverIdx(null);
      return;
    }
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < data.length; i++) {
      const diff = Math.abs(data[i].distance - distVal);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    setHoverIdx(bestIdx);
  }

  const activePoint = hoverIdx !== null ? data[hoverIdx] : null;

  return (
    <div className="chart-box">
      <svg
        viewBox={`0 0 ${viewWidth} ${viewHeight}`}
        style={{ width: '100%', height: `${height}px`, display: 'block' }}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label={title}
      >
        <defs>
          <linearGradient id="trajFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#4c9aff" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#4c9aff" stopOpacity="0.02" />
          </linearGradient>
        </defs>

        <rect x={0} y={0} width={viewWidth} height={viewHeight} fill="#0b1424" rx={6} />
        <rect x={margin.left} y={margin.top} width={plotW} height={plotH} fill="#101e32" />

        <text x={margin.left} y={26} fill="#e6efff" fontSize="15" fontWeight="600">
          {title}
        </text>

        {/* Horizontal gridlines & Y ticks */}
        {yTicks.map((tick) => {
          const py = yScale(tick);
          if (py < margin.top - 1 || py > margin.top + plotH + 1) return null;
          return (
            <g key={`y-${tick}`}>
              <line
                x1={margin.left}
                x2={margin.left + plotW}
                y1={py}
                y2={py}
                stroke="#223857"
                strokeWidth={1}
              />
              <text
                x={margin.left - 8}
                y={py + 4}
                textAnchor="end"
                fill="#9fb1c9"
                fontSize="11.5"
              >
                {tick.toLocaleString()}
              </text>
            </g>
          );
        })}

        {/* Vertical gridlines & X ticks */}
        {xTicks.map((tick) => {
          const px = xScale(tick);
          if (px < margin.left - 1 || px > margin.left + plotW + 1) return null;
          return (
            <g key={`x-${tick}`}>
              <line
                x1={px}
                x2={px}
                y1={margin.top}
                y2={margin.top + plotH}
                stroke="#223857"
                strokeWidth={1}
              />
              <text
                x={px}
                y={margin.top + plotH + 18}
                textAnchor="middle"
                fill="#9fb1c9"
                fontSize="11.5"
              >
                {tick.toLocaleString()}
              </text>
            </g>
          );
        })}

        {/* Axes */}
        <line
          x1={margin.left}
          x2={margin.left + plotW}
          y1={margin.top + plotH}
          y2={margin.top + plotH}
          stroke="#3b5a82"
          strokeWidth={1.2}
        />
        <line
          x1={margin.left}
          x2={margin.left}
          y1={margin.top}
          y2={margin.top + plotH}
          stroke="#3b5a82"
          strokeWidth={1.2}
        />

        {/* Axis labels */}
        <text
          x={margin.left + plotW / 2}
          y={viewHeight - 10}
          textAnchor="middle"
          fill="#c8daf0"
          fontSize="12.5"
        >
          Distance (m)
        </text>
        <text
          transform={`translate(18, ${margin.top + plotH / 2}) rotate(-90)`}
          textAnchor="middle"
          fill="#c8daf0"
          fontSize="12.5"
        >
          Height (m)
        </text>

        {/* Trajectory curve */}
        {data.length > 1 ? (
          <>
            <path d={areaD} fill="url(#trajFill)" />
            <path d={pathD} fill="none" stroke="#4c9aff" strokeWidth={2.5} strokeLinejoin="round" />
          </>
        ) : (
          <text
            x={margin.left + plotW / 2}
            y={margin.top + plotH / 2}
            textAnchor="middle"
            fill="#8296b0"
            fontSize="13"
          >
            No trajectory data yet
          </text>
        )}

        {/* Hover crosshair + tooltip */}
        {activePoint && (() => {
          const cx = xScale(activePoint.distance);
          const cy = yScale(activePoint.height);
          const tooltipX = cx + 165 > viewWidth ? cx - 160 : cx + 12;
          const tooltipY = Math.max(margin.top + 6, Math.min(cy - 34, margin.top + plotH - 58));
          return (
            <g>
              <line
                x1={cx}
                x2={cx}
                y1={margin.top}
                y2={margin.top + plotH}
                stroke="#37c5f0"
                strokeDasharray="4 3"
                strokeWidth={1}
              />
              <circle cx={cx} cy={cy} r={5} fill="#37c5f0" stroke="#fff" strokeWidth={1.8} />
              <rect
                x={tooltipX}
                y={tooltipY}
                width={150}
                height={activePoint.time !== undefined ? 56 : 42}
                rx={5}
                fill="#0d1b30ee"
                stroke="#4c9aff"
                strokeWidth={1}
              />
              <text x={tooltipX + 8} y={tooltipY + 17} fill="#e6efff" fontSize="11.5">
                Dist: {activePoint.distance.toLocaleString()} m
              </text>
              <text x={tooltipX + 8} y={tooltipY + 33} fill="#e6efff" fontSize="11.5">
                Height: {activePoint.height.toLocaleString()} m
              </text>
              {activePoint.time !== undefined && (
                <text x={tooltipX + 8} y={tooltipY + 49} fill="#9fb1c9" fontSize="11">
                  Time: {activePoint.time.toFixed(1)} s
                </text>
              )}
            </g>
          );
        })()}
      </svg>
    </div>
  );
}
