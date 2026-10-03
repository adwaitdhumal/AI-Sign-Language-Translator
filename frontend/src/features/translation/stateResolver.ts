/**
 * Deterministic mapping from raw stream, backend, and speech events
 * into the 8 required Stage 5.2 client presentation states:
 * IDLE, CAMERA_ACTIVE, HAND_DETECTED, ANALYZING, SIGN_RECOGNIZED,
 * TRANSLATION_UPDATED, SPEAKING, ERROR.
 */

import type { LivePresentationState } from "./types";

export interface StateResolverContext {
  isCameraActive: boolean;
  hasHandDetected: boolean;
  isAnalyzing: boolean;
  hasSignRecognized: boolean;
  hasTranslationUpdated: boolean;
  isSpeaking: boolean;
  errorMessage: string | null;
}

/**
 * Resolves the presentation state based on strict precedence rules:
 * 1. Error present -> ERROR
 * 2. Speech synthesis active -> SPEAKING
 * 3. Camera inactive -> IDLE
 * 4. Translation text newly updated -> TRANSLATION_UPDATED
 * 5. Confident sign recognized / decoded -> SIGN_RECOGNIZED
 * 6. Temporal segmentation / processing active -> ANALYZING
 * 7. Hands detected in video -> HAND_DETECTED
 * 8. Camera active without hands -> CAMERA_ACTIVE
 */
export function resolvePresentationState(context: StateResolverContext): LivePresentationState {
  if (context.errorMessage !== null) {
    return "ERROR";
  }

  if (context.isSpeaking) {
    return "SPEAKING";
  }

  if (!context.isCameraActive) {
    return "IDLE";
  }

  if (context.hasTranslationUpdated) {
    return "TRANSLATION_UPDATED";
  }

  if (context.hasSignRecognized) {
    return "SIGN_RECOGNIZED";
  }

  if (context.isAnalyzing) {
    return "ANALYZING";
  }

  if (context.hasHandDetected) {
    return "HAND_DETECTED";
  }

  return "CAMERA_ACTIVE";
}
