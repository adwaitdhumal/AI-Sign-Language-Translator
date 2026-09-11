import { useEffect, useRef, useState, type RefObject } from "react";
import type { HandLandmarkerResult } from "@mediapipe/tasks-vision";
import { detectHandsInVideoFrame } from "@/features/camera/handLandmarker";
import type { VisionState } from "@/features/camera/types";

interface UseHandLandmarkDetectionResult {
  detectionState: VisionState;
  lastResult: HandLandmarkerResult | null;
  errorMessage: string | null;
}

const DETECTION_INTERVAL_MS = 100; // ~10 fps - enough to demonstrate states, not a performance target

/**
 * Runs client-side hand detection against a playing <video> element on
 * a fixed interval, producing the "no_hand" / "hand_detected" /
 * "processing" states Part 12 asks for. This is the demonstration
 * loop for Option A of the Part 7 benchmark - the actual benchmark
 * measurements are produced by benchmarkClient.ts, not this hook.
 */
export function useHandLandmarkDetection(
  videoRef: RefObject<HTMLVideoElement | null>,
  active: boolean,
): UseHandLandmarkDetectionResult {
  const [detectionState, setDetectionState] = useState<VisionState>("idle");
  const [lastResult, setLastResult] = useState<HandLandmarkerResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const intervalRef = useRef<number | null>(null);

  useEffect(() => {
    if (!active) {
      if (intervalRef.current !== null) {
        window.clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      setDetectionState("idle");
      return;
    }

    intervalRef.current = window.setInterval(() => {
      const video = videoRef.current;
      if (!video || video.readyState < video.HAVE_CURRENT_DATA) {
        return;
      }

      setDetectionState("processing");
      detectHandsInVideoFrame(video, performance.now())
        .then((result) => {
          setLastResult(result);
          setDetectionState(result.landmarks.length > 0 ? "hand_detected" : "no_hand");
        })
        .catch((error: unknown) => {
          setErrorMessage(error instanceof Error ? error.message : "Hand detection failed.");
          setDetectionState("error");
        });
    }, DETECTION_INTERVAL_MS);

    return () => {
      if (intervalRef.current !== null) {
        window.clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [active, videoRef]);

  return { detectionState, lastResult, errorMessage };
}
