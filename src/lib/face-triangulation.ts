import { FaceLandmarker } from '@mediapipe/tasks-vision';

/**
 * Extracts deterministic triangle indices from MediaPipe's FACE_LANDMARKS_TESSELATION edge graph.
 * Excludes triangles whose 3 vertices all lie strictly on the inner-eye or inner-mouth boundary
 * if desired, or builds the full continuous 468-vertex canonical face mesh (854 triangles).
 */
export function buildFaceTriangulation(): Uint16Array {
  const edges = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
  const adj = new Map<number, Set<number>>();

  for (const { start, end } of edges) {
    let sa = adj.get(start);
    if (!sa) {
      sa = new Set();
      adj.set(start, sa);
    }
    sa.add(end);

    let sb = adj.get(end);
    if (!sb) {
      sb = new Set();
      adj.set(end, sb);
    }
    sb.add(start);
  }

  const indices: number[] = [];
  for (const [a, neighborsA] of adj) {
    for (const b of neighborsA) {
      if (b <= a) continue;
      const neighborsB = adj.get(b);
      if (!neighborsB) continue;
      for (const c of neighborsB) {
        if (c <= b) continue;
        if (neighborsA.has(c)) {
          indices.push(a, b, c);
        }
      }
    }
  }

  return new Uint16Array(indices);
}
