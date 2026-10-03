/**
 * Orchestrator hook for Stage 5.2 real-time ASL translation session.
 * Coordinates video frame capture pacing, MediaPipe landmark detection,
 * WebSocket transport to /ws/live, translation state, speech synthesis,
 * and deterministic presentation state resolution.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import type { HandLandmarkerResult } from "@mediapipe/tasks-vision";
import { detectHandsInVideoFrame } from "@/features/camera/handLandmarker";
import { WebSpeechAdapter } from "@/features/speech/webSpeechAdapter";
import type { SpeechService } from "@/features/speech/types";
import { LiveWebSocketClient } from "./liveWebSocketClient";
import { resolvePresentationState } from "./stateResolver";
import type {
  DecodedSign,
  HandLandmarksPayload,
  LivePresentationState,
  LiveStateResponse,
  SignPrediction,
} from "./types";

interface UseLiveTranslationSessionOptions {
  videoRef: RefObject<HTMLVideoElement | null>;
  active: boolean;
  wsUrl?: string;
  speechService?: SpeechService;
  frameIntervalMs?: number;
}

interface UseLiveTranslationSessionResult {
  presentationState: LivePresentationState;
  translationText: string;
  isPartial: boolean;
  validationState: string;
  recentSigns: string[];
  activePrediction: SignPrediction | null;
  decodedSign: DecodedSign | null;
  serverProcessingMs: number | null;
  isConnected: boolean;
  errorMessage: string | null;
  isSpeaking: boolean;
  lastLandmarkerResult: HandLandmarkerResult | null;
  resetSession: () => void;
}

const DEFAULT_WS_URL = "ws://localhost:8000/ws/live";
const DEFAULT_FRAME_INTERVAL_MS = 100; // ~10 fps: controlled rate preventing socket flooding

export function useLiveTranslationSession({
  videoRef,
  active,
  wsUrl = DEFAULT_WS_URL,
  speechService: customSpeechService,
  frameIntervalMs = DEFAULT_FRAME_INTERVAL_MS,
}: UseLiveTranslationSessionOptions): UseLiveTranslationSessionResult {
  const speechService = useMemo(
    () => customSpeechService ?? new WebSpeechAdapter(),
    [customSpeechService],
  );

  const [isConnected, setIsConnected] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [translationText, setTranslationText] = useState("");
  const [isPartial, setIsPartial] = useState(false);
  const [validationState, setValidationState] = useState("UNVALIDATED");
  const [recentSigns, setRecentSigns] = useState<string[]>([]);
  const [activePrediction, setActivePrediction] = useState<SignPrediction | null>(null);
  const [decodedSign, setDecodedSign] = useState<DecodedSign | null>(null);
  const [serverProcessingMs, setServerProcessingMs] = useState<number | null>(null);

  const [hasHandDetected, setHasHandDetected] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [hasSignRecognized, setHasSignRecognized] = useState(false);
  const [hasTranslationUpdated, setHasTranslationUpdated] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [lastLandmarkerResult, setLastLandmarkerResult] = useState<HandLandmarkerResult | null>(
    null,
  );

  const clientRef = useRef<LiveWebSocketClient | null>(null);
  const intervalRef = useRef<number | null>(null);
  const translationTimeoutRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);

  // Subscribe to speech state changes
  useEffect(() => {
    const unsubscribe = speechService.onStateChange((speaking) => {
      setIsSpeaking(speaking);
    });
    return unsubscribe;
  }, [speechService]);

  // Manage WebSocket lifecycle
  useEffect(() => {
    if (!active) {
      if (clientRef.current) {
        clientRef.current.disconnect();
        clientRef.current = null;
      }
      setIsConnected(false);
      speechService.stop();
      return;
    }

    const client = new LiveWebSocketClient(wsUrl);
    clientRef.current = client;

    client.onState((state: LiveStateResponse) => {
      inFlightRef.current = false;
      setServerProcessingMs(state.server_processing_ms);
      setIsPartial(state.is_partial);
      setValidationState(state.validation_state);
      setRecentSigns(state.recent_signs);
      setActivePrediction(state.active_prediction);
      setDecodedSign(state.decoded_sign);

      const isSignRecognizedNow =
        Boolean(state.active_prediction?.is_confident) || state.decoded_sign !== null;
      setHasSignRecognized(isSignRecognizedNow);

      const isAnalyzingNow =
        state.session_state === "ACTIVATING" ||
        state.session_state === "TRANSITIONING" ||
        state.session_state === "SIGN_ACTIVE";
      setIsAnalyzing(isAnalyzingNow);

      // Check if translation text updated
      if (state.translation_text && state.translation_text !== translationText) {
        setTranslationText(state.translation_text);
        setHasTranslationUpdated(true);

        if (translationTimeoutRef.current) {
          window.clearTimeout(translationTimeoutRef.current);
        }
        translationTimeoutRef.current = window.setTimeout(() => {
          setHasTranslationUpdated(false);
        }, 600);

        // Vocalize new translated text via speech service
        void speechService.speak(state.translation_text);
      }
    });

    client.onError((err) => {
      inFlightRef.current = false;
      setErrorMessage(err.message || "An error occurred in the translation session.");
    });

    client.onClose((event) => {
      setIsConnected(false);
      inFlightRef.current = false;
      if (event.code === 1011) {
        setErrorMessage(
          "Translation model unavailable on server. Ensure model file is configured.",
        );
      } else if (event.code !== 1000) {
        setErrorMessage(`Translation session disconnected (code ${event.code}).`);
      }
    });

    client
      .connect()
      .then(() => {
        setIsConnected(true);
        setErrorMessage(null);
      })
      .catch((err: unknown) => {
        setIsConnected(false);
        setErrorMessage(
          err instanceof Error
            ? err.message
            : "Could not connect to translation server.",
        );
      });

    return () => {
      client.disconnect();
      clientRef.current = null;
      setIsConnected(false);
      if (translationTimeoutRef.current) {
        window.clearTimeout(translationTimeoutRef.current);
      }
    };
  }, [active, wsUrl, speechService, translationText]);

  // Frame capture and landmark streaming loop
  useEffect(() => {
    if (!active || !isConnected) {
      if (intervalRef.current !== null) {
        window.clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      return;
    }

    intervalRef.current = window.setInterval(() => {
      const video = videoRef.current;
      if (!video || video.readyState < video.HAVE_CURRENT_DATA) {
        return;
      }

      const client = clientRef.current;
      if (!client || !client.isConnected) {
        return;
      }

      inFlightRef.current = true;
      detectHandsInVideoFrame(video, performance.now())
        .then((result) => {
          setLastLandmarkerResult(result);
          const hasHands = result.landmarks.length > 0;
          setHasHandDetected(hasHands);

          const handsPayload: HandLandmarksPayload[] = result.landmarks.map(
            (landmarks, i) => {
              const handednessCategory = result.handednesses?.[i]?.[0];
              const handedness = handednessCategory?.categoryName ?? "Right";
              const confidence = handednessCategory?.score ?? 1.0;

              return {
                handedness,
                handedness_confidence: confidence,
                landmarks: landmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
              };
            },
          );

          client.sendStreamInput(handsPayload);
        })
        .catch((err: unknown) => {
          inFlightRef.current = false;
          setErrorMessage(
            err instanceof Error ? err.message : "Hand landmark detection failed.",
          );
        });
    }, frameIntervalMs);

    return () => {
      if (intervalRef.current !== null) {
        window.clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [active, isConnected, frameIntervalMs, videoRef]);

  const resetSession = useCallback(() => {
    clientRef.current?.sendSessionControl("reset");
    speechService.reset();
    setTranslationText("");
    setIsPartial(false);
    setValidationState("UNVALIDATED");
    setRecentSigns([]);
    setActivePrediction(null);
    setDecodedSign(null);
    setHasSignRecognized(false);
    setHasTranslationUpdated(false);
    setErrorMessage(null);
  }, [speechService]);

  const presentationState = resolvePresentationState({
    isCameraActive: active,
    hasHandDetected,
    isAnalyzing: isAnalyzing || inFlightRef.current,
    hasSignRecognized,
    hasTranslationUpdated,
    isSpeaking,
    errorMessage,
  });

  return {
    presentationState,
    translationText,
    isPartial,
    validationState,
    recentSigns,
    activePrediction,
    decodedSign,
    serverProcessingMs,
    isConnected,
    errorMessage,
    isSpeaking,
    lastLandmarkerResult,
    resetSession,
  };
}
