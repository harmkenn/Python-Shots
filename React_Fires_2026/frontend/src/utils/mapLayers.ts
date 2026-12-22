import type { GeoJSONFeature, GeoJSONFeatureCollection } from '../types';
import type { ToolId } from '../context/WorkspaceContext';

export interface FeatureStyle {
  strokeColor?: string;
  strokeWidth?: number;
  strokeOpacity?: number;
  dashed?: boolean;
  pointColor?: string;
  pointRadius?: number;
  pointCategory?: 'small' | 'major';
  label?: string;
  popup?: string;
  hoverLabel?: string;
}

export function styleGeoJSON(
  fc: GeoJSONFeatureCollection,
  toolId: ToolId,
  styler: (feature: GeoJSONFeature) => FeatureStyle,
): GeoJSONFeatureCollection {
  return {
    type: 'FeatureCollection',
    features: fc.features.map((feature) => {
      const style = styler(feature);
      return {
        ...feature,
        properties: {
          ...feature.properties,
          toolId,
          ...style,
        },
      };
    }),
  };
}

export function extractBounds(fc: GeoJSONFeatureCollection): [number, number][] {
  const coords: [number, number][] = [];
  for (const feature of fc.features) {
    if (feature.geometry.type === 'Point') {
      const [lon, lat] = feature.geometry.coordinates as number[];
      coords.push([lon, lat]);
    } else if (feature.geometry.type === 'LineString') {
      for (const [lon, lat] of feature.geometry.coordinates as number[][]) {
        coords.push([lon, lat]);
      }
    } else if (feature.geometry.type === 'MultiLineString') {
      for (const part of feature.geometry.coordinates as number[][][]) {
        for (const [lon, lat] of part) {
          coords.push([lon, lat]);
        }
      }
    }
  }
  return coords;
}
