import { useEffect, useRef, useState } from "react";
import type { HandLandmarkerResult } from "@mediapipe/tasks-vision";
import { RecognitionSocket } from "./recognitionSocket";
import type { SignPrediction } from "./types";

interface UseSignRecognitionOptions {
  active: boolean;
  handLandmarkerResult: HandLandmarkerResult | null;
  wsUrl?: string;
}

interface UseSignRecognitionResult {
  prediction: SignPrediction | null;
  processingMs: number | null;
  isConnected: boolean;
  errorMessage: string | null;
}

const DEFAULT_WS_URL = "ws://localhost:8000/ws/recognition";

export function useSignRecognition({
  active,
  handLandmarkerResult,
  wsUrl = DEFAULT_WS_URL,
}: UseSignRecognitionOptions): UseSignRecognitionResult {
  const [prediction, setPrediction] = useState<SignPrediction | null>(null);
  const [processingMs, setProcessingMs] = useState<number | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const socketRef = useRef<RecognitionSocket | null>(null);

  useEffect(() => {
    if (!active) {
      socketRef.current?.close();
      socketRef.current = null;
      setIsConnected(false);
      setPrediction(null);
      return;
    }

    const socket = new RecognitionSocket(wsUrl);
    socketRef.current = socket;

    socket.onResult((result) => {
      setPrediction(result.primary_prediction ?? null);
      setProcessingMs(result.processing_ms);
      setErrorMessage(null);
    });

    socket.onError((err) => {
      setErrorMessage(err.message);
    });

    socket
      .connect()
      .then(() => setIsConnected(true))
      .catch((err: unknown) => {
        setIsConnected(false);
        setErrorMessage(err instanceof Error ? err.message : "Failed to connect to recognition service");
      });

    return () => {
      socket.close();
      socketRef.current = null;
      setIsConnected(false);
    };
  }, [active, wsUrl]);

  // Send landmarks whenever new hand landmarker results arrive
  useEffect(() => {
    if (!isConnected || !socketRef.current || !handLandmarkerResult) {
      return;
    }

    const handsPayload = handLandmarkerResult.landmarks.map((landmarks, i) => {
      const handednessCategory = handLandmarkerResult.handednesses[i]?.[0];
      const handedness = handednessCategory?.categoryName ?? "Right";
      const confidence = handednessCategory?.score ?? 1.0;

      return {
        handedness,
        handedness_confidence: confidence,
        landmarks: landmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
      };
    });

    socketRef.current.sendLandmarks(handsPayload);
  }, [isConnected, handLandmarkerResult]);

  return {
    prediction,
    processingMs,
    isConnected,
    errorMessage,
  };
}
