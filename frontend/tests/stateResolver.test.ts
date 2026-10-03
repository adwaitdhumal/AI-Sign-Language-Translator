import { describe, expect, it } from "vitest";
import { resolvePresentationState, type StateResolverContext } from "@/features/translation/stateResolver";

describe("resolvePresentationState", () => {
  const baseContext: StateResolverContext = {
    isCameraActive: false,
    hasHandDetected: false,
    isAnalyzing: false,
    hasSignRecognized: false,
    hasTranslationUpdated: false,
    isSpeaking: false,
    errorMessage: null,
  };

  it("resolves to IDLE when camera is inactive and no error", () => {
    expect(resolvePresentationState(baseContext)).toBe("IDLE");
  });

  it("resolves to ERROR whenever errorMessage is present", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        errorMessage: "Camera permission denied",
      }),
    ).toBe("ERROR");

    // Error takes precedence over all other active flags
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
        hasSignRecognized: true,
        isSpeaking: true,
        errorMessage: "WebSocket connection dropped",
      }),
    ).toBe("ERROR");
  });

  it("resolves to SPEAKING when speech synthesis is active", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        isSpeaking: true,
      }),
    ).toBe("SPEAKING");

    // Speaking takes precedence over visual/recognition flags
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
        hasSignRecognized: true,
        hasTranslationUpdated: true,
        isSpeaking: true,
      }),
    ).toBe("SPEAKING");
  });

  it("resolves to CAMERA_ACTIVE when camera is streaming without hands", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
      }),
    ).toBe("CAMERA_ACTIVE");
  });

  it("resolves to HAND_DETECTED when hand landmarks are present", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
      }),
    ).toBe("HAND_DETECTED");
  });

  it("resolves to ANALYZING when temporal tracking or frame processing is active", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
        isAnalyzing: true,
      }),
    ).toBe("ANALYZING");
  });

  it("resolves to SIGN_RECOGNIZED when confident prediction or boundary sign is detected", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
        isAnalyzing: true,
        hasSignRecognized: true,
      }),
    ).toBe("SIGN_RECOGNIZED");
  });

  it("resolves to TRANSLATION_UPDATED when new translation text arrives", () => {
    expect(
      resolvePresentationState({
        ...baseContext,
        isCameraActive: true,
        hasHandDetected: true,
        hasSignRecognized: true,
        hasTranslationUpdated: true,
      }),
    ).toBe("TRANSLATION_UPDATED");
  });
});
