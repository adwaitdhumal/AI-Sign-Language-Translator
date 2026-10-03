/**
 * Type definitions for the Stage 5.2 real-time translation WebSocket client (/ws/live)
 * and client-side session presentation states.
 */

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export interface HandLandmarksPayload {
  handedness: string;
  handedness_confidence: number;
  landmarks: LandmarkPoint[];
}

export interface LiveStreamInputMessage {
  type: "stream_input";
  seq: number;
  client_sent_at_ms: number;
  hands: HandLandmarksPayload[];
}

export interface LiveSessionControlMessage {
  type: "session_control";
  action: "reset";
}

export interface LivePingMessage {
  type: "ping";
  seq: number;
  client_sent_at_ms?: number;
}

export interface SignPrediction {
  label: string;
  confidence: number;
  is_confident: boolean;
  top_probabilities: Record<string, number>;
  unconfident_reason?: string | null;
}

export interface DecodedSign {
  sign_id: string;
  label: string;
  duration_ms: number;
  mean_probability: number;
  min_probability: number;
  frame_count: number;
}

export interface LiveStateResponse {
  type: "live_state";
  seq: number;
  session_id: string;
  session_state: string; // "IDLE" | "ACTIVATING" | "SIGN_ACTIVE" | "TRANSITIONING"
  frame_index: number;
  active_prediction: SignPrediction | null;
  decoded_sign: DecodedSign | null;
  translation_text: string;
  is_partial: boolean;
  validation_state: string; // "VALIDATED" | "FALLBACK" | "UNVALIDATED"
  recent_signs: string[];
  server_processing_ms: number;
}

export interface LiveSessionControlAck {
  type: "session_control_ack";
  action: string;
  session_id: string;
  status: "ok";
}

export interface LivePongResponse {
  type: "pong";
  seq: number;
  client_sent_at_ms?: number | null;
  server_received_at_ms: number;
}

export interface LiveErrorMessage {
  type: "error";
  seq?: number | null;
  error_code: string;
  message: string;
  recoverable: boolean;
}

export type LiveServerMessage =
  | LiveStateResponse
  | LiveSessionControlAck
  | LivePongResponse
  | LiveErrorMessage;

/**
 * Required Stage 5.2 client presentation states:
 * - IDLE: Session not active / camera off.
 * - CAMERA_ACTIVE: Camera streaming, no hand detected yet.
 * - HAND_DETECTED: Hand landmarks present in frame.
 * - ANALYZING: Frame in-flight / temporal segmenter actively tracking sign motion.
 * - SIGN_RECOGNIZED: High-confidence sign classified or boundary finalized.
 * - TRANSLATION_UPDATED: Natural language translation text updated for utterance.
 * - SPEAKING: Speech synthesis currently vocalizing translated text.
 * - ERROR: Camera, WebSocket, or backend error active.
 */
export type LivePresentationState =
  | "IDLE"
  | "CAMERA_ACTIVE"
  | "HAND_DETECTED"
  | "ANALYZING"
  | "SIGN_RECOGNIZED"
  | "TRANSLATION_UPDATED"
  | "SPEAKING"
  | "ERROR";
