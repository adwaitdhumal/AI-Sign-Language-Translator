/**
 * LiveSessionView: Orchestrates real-time browser camera stream,
 * landmark overlay, WebSocket live translation session, and output display.
 */

import { useEffect } from "react";
import { useCameraStream } from "@/features/camera/useCameraStream";
import { LandmarkOverlay } from "@/features/camera/LandmarkOverlay";
import { useLiveTranslationSession } from "./useLiveTranslationSession";
import { TranslationDisplay } from "./TranslationDisplay";

interface LiveSessionViewProps {
  wsUrl?: string;
}

export function LiveSessionView({ wsUrl }: LiveSessionViewProps) {
  const {
    videoRef,
    state: cameraState,
    errorMessage: cameraError,
    start: startCamera,
    stop: stopCamera,
  } = useCameraStream();

  const cameraIsActive = cameraState === "camera_active";

  const {
    presentationState,
    translationText,
    isPartial,
    validationState,
    recentSigns,
    activePrediction,
    serverProcessingMs,
    isConnected,
    errorMessage: sessionError,
    isSpeaking,
    lastLandmarkerResult,
    resetSession,
  } = useLiveTranslationSession({
    videoRef,
    active: cameraIsActive,
    wsUrl,
  });

  // Ensure camera tracks are released on unmount
  useEffect(() => () => stopCamera(), [stopCamera]);

  const combinedError = cameraError ?? sessionError;

  return (
    <div className="flex w-full flex-col items-center gap-6">
      {/* Video stream container with landmark overlay */}
      <div className="relative aspect-video w-full max-w-2xl overflow-hidden rounded-lg border border-border bg-surface shadow-elevation-2">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full w-full object-cover ${cameraIsActive ? "block" : "hidden"}`}
        />

        {cameraIsActive && <LandmarkOverlay result={lastLandmarkerResult} />}

        {!cameraIsActive && (
          <div className="flex h-full min-h-[360px] flex-col items-center justify-center gap-4 p-8 text-center">
            <div className="rounded-full border border-border bg-surface-raised p-4 text-muted-foreground">
              <svg
                xmlns="http://www.w3.org/2000/svg"
                width="32"
                height="32"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" />
                <circle cx="12" cy="13" r="3" />
              </svg>
            </div>
            <p className="max-w-xs text-sm text-muted-foreground">
              Camera is currently idle. Click below to begin real-time ASL translation.
            </p>
          </div>
        )}
      </div>

      {/* Camera Controls */}
      <div className="flex items-center gap-4">
        {cameraIsActive ? (
          <button
            type="button"
            onClick={stopCamera}
            className="rounded-md border border-rose-500/40 bg-rose-950/40 px-5 py-2 text-sm font-medium text-rose-300 transition-colors hover:bg-rose-900/50"
          >
            Stop camera
          </button>
        ) : (
          <button
            type="button"
            onClick={startCamera}
            disabled={cameraState === "requesting_permission"}
            className="rounded-md border border-accent/40 bg-surface-raised px-5 py-2 text-sm font-medium text-accent transition-colors hover:bg-surface hover:text-foreground disabled:opacity-50"
          >
            {cameraState === "requesting_permission" ? "Requesting access..." : "Start camera"}
          </button>
        )}

        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span
            className={`inline-block h-2 w-2 rounded-full ${
              isConnected ? "bg-emerald-400" : "bg-neutral-600"
            }`}
          />
          <span>{isConnected ? "Live Session Connected" : "Disconnected"}</span>
        </div>
      </div>

      {/* Translation & State Display */}
      <TranslationDisplay
        state={presentationState}
        translationText={translationText}
        isPartial={isPartial}
        validationState={validationState}
        recentSigns={recentSigns}
        activePrediction={activePrediction}
        serverProcessingMs={serverProcessingMs}
        isSpeaking={isSpeaking}
        errorMessage={combinedError}
        onReset={resetSession}
      />
    </div>
  );
}
