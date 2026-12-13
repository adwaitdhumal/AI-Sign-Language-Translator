import { useEffect } from "react";
import { useCameraStream } from "@/features/camera/useCameraStream";
import { useHandLandmarkDetection } from "@/features/camera/useHandLandmarkDetection";
import { LandmarkOverlay } from "@/features/camera/LandmarkOverlay";
import type { VisionState } from "@/features/camera/types";
import { SignRecognitionBadge } from "@/features/recognition/SignRecognitionBadge";
import { useSignRecognition } from "@/features/recognition/useSignRecognition";

const STATE_LABELS: Record<VisionState, string> = {
  idle: "Idle",
  requesting_permission: "Requesting camera permission…",
  camera_active: "Camera active",
  no_hand: "No hand detected",
  hand_detected: "Hand detected",
  processing: "Analyzing…",
  error: "Error",
};

/**
 * Stage 2 demonstration UI (Part 12) + Stage 3 Sign Recognition overlay:
 * camera permission/preview, active/no-hand/hand-detected/processing/error states,
 * landmark overlay, and live recognized sign badges.
 */
export function CameraPreview() {
  const { videoRef, state: cameraState, errorMessage: cameraError, start, stop } =
    useCameraStream();
  const cameraIsActive = cameraState === "camera_active";
  const {
    detectionState,
    lastResult,
    errorMessage: detectionError,
  } = useHandLandmarkDetection(videoRef, cameraIsActive);

  const {
    prediction,
    processingMs,
    isConnected: isRecognitionConnected,
  } = useSignRecognition({
    active: cameraIsActive,
    handLandmarkerResult: lastResult,
  });

  useEffect(() => () => stop(), [stop]);

  const displayState: VisionState = cameraIsActive ? detectionState : cameraState;
  const errorMessage = cameraError ?? detectionError;

  return (
    <div className="flex flex-col items-center gap-4">
      <div className="relative aspect-video w-full max-w-xl overflow-hidden rounded-lg border border-border bg-surface shadow-[var(--shadow-elevation-2)]">
        <video
          ref={videoRef}
          className="h-full w-full object-cover"
          playsInline
          muted
          aria-label="Camera preview"
        />
        {cameraIsActive && <LandmarkOverlay result={lastResult} />}
        {!cameraIsActive && (
          <div className="absolute inset-0 flex items-center justify-center text-muted-foreground">
            {cameraState === "idle" ? "Camera is off" : STATE_LABELS[cameraState]}
          </div>
        )}
      </div>

      {cameraIsActive && (
        <SignRecognitionBadge
          prediction={prediction}
          processingMs={processingMs}
          isConnected={isRecognitionConnected}
        />
      )}

      <div className="flex items-center gap-3">
        <span
          className="rounded-md border border-border bg-surface px-3 py-1 text-sm text-muted-foreground"
          role="status"
        >
          {STATE_LABELS[displayState]}
        </span>
        {!cameraIsActive ? (
          <button
            type="button"
            onClick={() => void start()}
            className="rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-foreground transition-colors duration-[var(--duration-base)] hover:opacity-90"
          >
            Start camera
          </button>
        ) : (
          <button
            type="button"
            onClick={stop}
            className="rounded-md border border-border px-4 py-2 text-sm font-medium text-foreground transition-colors duration-[var(--duration-base)] hover:bg-surface-raised"
          >
            Stop camera
          </button>
        )}
      </div>

      {errorMessage && (
        <p role="alert" className="text-sm text-[var(--color-state-error)]">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
