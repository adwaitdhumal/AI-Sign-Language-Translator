/**
 * LiveSessionView: Primary Translation Studio workspace orchestrating real-time
 * camera stream, landmark overlay, WebSocket live translation session,
 * voice speech control, and elevated translation output display.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useCameraStream } from "@/features/camera/useCameraStream";
import { LandmarkOverlay } from "@/features/camera/LandmarkOverlay";
import { WebSpeechAdapter } from "@/features/speech/webSpeechAdapter";
import type { SpeechService } from "@/features/speech/types";
import { Header } from "@/shared/components/Header";
import { StatusBadge } from "@/shared/components/StatusBadge";
import { useLiveTranslationSession } from "./useLiveTranslationSession";
import { TranslationDisplay } from "./TranslationDisplay";

interface LiveSessionViewProps {
  wsUrl?: string;
  speechService?: SpeechService;
}

export function LiveSessionView({
  wsUrl,
  speechService: customSpeechService,
}: LiveSessionViewProps) {
  const {
    videoRef,
    state: cameraState,
    errorMessage: cameraError,
    start: startCamera,
    stop: stopCamera,
  } = useCameraStream();

  const cameraIsActive = cameraState === "camera_active";

  // Voice mute state management
  const [isVoiceMuted, setIsVoiceMuted] = useState(false);
  const isVoiceMutedRef = useRef(isVoiceMuted);
  useEffect(() => {
    isVoiceMutedRef.current = isVoiceMuted;
  }, [isVoiceMuted]);

  const baseSpeechAdapter = useMemo(
    () => customSpeechService ?? new WebSpeechAdapter(),
    [customSpeechService],
  );

  // Wrap speech adapter to respect mute toggle without breaking internal architecture
  const speechServiceWrapper = useMemo<SpeechService>(
    () => ({
      isSupported: () => baseSpeechAdapter.isSupported(),
      isSpeaking: () => baseSpeechAdapter.isSpeaking(),
      onStateChange: (listener) => baseSpeechAdapter.onStateChange(listener),
      speak: async (text: string) => {
        if (isVoiceMutedRef.current) return false;
        return baseSpeechAdapter.speak(text);
      },
      stop: () => baseSpeechAdapter.stop(),
      reset: () => baseSpeechAdapter.reset(),
    }),
    [baseSpeechAdapter],
  );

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
    speechService: speechServiceWrapper,
  });

  // Ensure camera tracks are released on unmount
  useEffect(() => () => stopCamera(), [stopCamera]);

  const handleToggleVoice = useCallback(() => {
    setIsVoiceMuted((prev) => {
      const next = !prev;
      if (next) {
        speechServiceWrapper.stop();
      }
      return next;
    });
  }, [speechServiceWrapper]);

  const handleReplay = useCallback(() => {
    if (translationText && !isVoiceMutedRef.current) {
      baseSpeechAdapter.reset();
      void baseSpeechAdapter.speak(translationText);
    }
  }, [baseSpeechAdapter, translationText]);

  const combinedError = cameraError ?? sessionError;

  return (
    <div className="flex w-full max-w-4xl flex-col items-center gap-6">
      {/* Studio Header Bar */}
      <Header
        isConnected={isConnected}
        isVoiceMuted={isVoiceMuted}
        onToggleVoice={handleToggleVoice}
        onReset={resetSession}
      />

      {/* Screen reader status announcer */}
      <div role="status" aria-live="polite" className="sr-only">
        Current status: {presentationState}
      </div>

      {/* Primary 16:9 Camera Viewport Stage */}
      <div className="relative aspect-video w-full max-w-3xl overflow-hidden rounded-xl border border-border bg-surface shadow-elevation-2">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full w-full object-cover ${cameraIsActive ? "block" : "hidden"}`}
        />

        {cameraIsActive && <LandmarkOverlay result={lastLandmarkerResult} />}

        {/* Viewport Top HUD: Real-time State Badge */}
        {cameraIsActive && (
          <div className="absolute right-3 top-3 z-10">
            <StatusBadge
              state={presentationState}
              className="border-border/80 bg-surface/85 shadow-md backdrop-blur-md"
            />
          </div>
        )}

        {/* Viewport Bottom-Left HUD: Active Sign Classification */}
        {cameraIsActive && activePrediction && (
          <div className="absolute bottom-3 left-3 z-10 flex items-center gap-2 rounded-lg border border-border/80 bg-surface/85 px-3 py-1.5 font-mono text-xs text-foreground shadow-md backdrop-blur-md">
            <span className="text-muted-foreground uppercase text-[10px] tracking-wider">
              Sign:
            </span>
            <span className="font-bold text-accent">{activePrediction.label}</span>
            <span className="text-[11px] text-muted-foreground">
              ({Math.round(activePrediction.confidence * 100)}%)
            </span>
          </div>
        )}

        {/* Inactive Standby Viewport */}
        {!cameraIsActive && (
          <div className="flex h-full min-h-[360px] flex-col items-center justify-center gap-4 p-8 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-full border border-border bg-surface-raised text-muted-foreground shadow-inner">
              <svg
                className="h-6 w-6"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" />
                <circle cx="12" cy="13" r="3" />
              </svg>
            </div>
            <div className="flex flex-col items-center gap-1">
              <p className="text-sm font-medium text-foreground">
                Camera is currently idle
              </p>
              <p className="max-w-xs text-xs text-muted-foreground">
                Start the camera to begin real-time ASL sign detection and natural language translation.
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Primary Camera Control Button */}
      <div className="flex items-center gap-4">
        {cameraIsActive ? (
          <button
            type="button"
            onClick={stopCamera}
            className="flex min-h-[48px] items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-6 py-2.5 text-sm font-semibold text-rose-300 transition-colors hover:bg-rose-900/50 shadow-sm"
          >
            <svg
              className="h-4 w-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <rect x="6" y="6" width="12" height="12" rx="2" />
            </svg>
            <span>Stop camera</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={startCamera}
            disabled={cameraState === "requesting_permission"}
            className="flex min-h-[48px] items-center gap-2 rounded-lg border border-accent/40 bg-accent/15 px-6 py-2.5 text-sm font-semibold text-accent transition-colors hover:bg-accent/25 disabled:opacity-50 shadow-sm"
          >
            <svg
              className="h-4 w-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="5 3 19 12 5 21 5 3" />
            </svg>
            <span>
              {cameraState === "requesting_permission"
                ? "Requesting access..."
                : "Start camera"}
            </span>
          </button>
        )}
      </div>

      {/* Translation Output Stage */}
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
        onReplay={handleReplay}
      />
    </div>
  );
}
