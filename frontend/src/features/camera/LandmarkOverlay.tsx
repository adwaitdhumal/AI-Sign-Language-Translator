import type { HandLandmarkerResult } from "@mediapipe/tasks-vision";

interface LandmarkOverlayProps {
  result: HandLandmarkerResult | null;
}

// MediaPipe's fixed hand-connection topology (finger segments + palm),
// used to draw skeleton lines between landmark indices.
const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4], // thumb
  [0, 5], [5, 6], [6, 7], [7, 8], // index
  [5, 9], [9, 10], [10, 11], [11, 12], // middle
  [9, 13], [13, 14], [14, 15], [15, 16], // ring
  [13, 17], [17, 18], [18, 19], [19, 20], // pinky
  [0, 17], // palm base
];

/**
 * Basic, restrained landmark visualization (Part 12: "if practical" -
 * not the polished Stage 5 treatment). Landmarks are already
 * normalized to [0, 1] by MediaPipe, so they map directly to percent-
 * based SVG coordinates without any extra math here.
 */
export function LandmarkOverlay({ result }: LandmarkOverlayProps) {
  if (!result || result.landmarks.length === 0) {
    return null;
  }

  return (
    <svg
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      {result.landmarks.map((hand, handIndex) => (
        <g key={handIndex}>
          {HAND_CONNECTIONS.map(([startIdx, endIdx]) => {
            const start = hand[startIdx];
            const end = hand[endIdx];
            if (!start || !end) return null;
            return (
              <line
                key={`${startIdx}-${endIdx}`}
                x1={start.x * 100}
                y1={start.y * 100}
                x2={end.x * 100}
                y2={end.y * 100}
                stroke="var(--color-accent)"
                strokeWidth={0.4}
                strokeOpacity={0.7}
              />
            );
          })}
          {hand.map((point, pointIndex) => (
            <circle
              key={pointIndex}
              cx={point.x * 100}
              cy={point.y * 100}
              r={0.8}
              fill="var(--color-accent)"
            />
          ))}
        </g>
      ))}
    </svg>
  );
}
