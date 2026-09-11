import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import type { VisionState } from "@/features/camera/types";

interface UseCameraStreamResult {
  videoRef: RefObject<HTMLVideoElement | null>;
  state: VisionState;
  errorMessage: string | null;
  start: () => Promise<void>;
  stop: () => void;
}

/**
 * Requests camera access and attaches the resulting stream to a
 * <video> element. Covers the permission/active/error states Part 12
 * asks for - hand-detection and processing states are driven
 * separately by whatever is running landmark detection (see
 * useHandLandmarkDetection.ts), since camera capture and detection
 * are independent concerns.
 */
export function useCameraStream(): UseCameraStreamResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [state, setState] = useState<VisionState>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setState("idle");
  }, []);

  const start = useCallback(async () => {
    setErrorMessage(null);
    setState("requesting_permission");

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMessage("Camera access is not supported in this browser.");
      setState("error");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setState("camera_active");
    } catch (error) {
      // Covers both permission denial (NotAllowedError) and no camera
      // device present (NotFoundError) - Part 12 requires both to
      // surface as an explicit error state, not a silent failure.
      const message =
        error instanceof DOMException
          ? _describeCameraError(error)
          : "Could not access the camera.";
      setErrorMessage(message);
      setState("error");
    }
  }, []);

  useEffect(() => stop, [stop]);

  return { videoRef, state, errorMessage, start, stop };
}

function _describeCameraError(error: DOMException): string {
  switch (error.name) {
    case "NotAllowedError":
      return "Camera permission was denied.";
    case "NotFoundError":
      return "No camera device was found.";
    case "NotReadableError":
      return "The camera is already in use by another application.";
    default:
      return `Camera error: ${error.message}`;
  }
}
