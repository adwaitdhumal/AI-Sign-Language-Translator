/**
 * The Stage 2 demo state machine (Part 12). This is intentionally a
 * small, local concept for demonstrating the vision pipeline - the
 * full AI-state-driven product experience (Section 11 of the Stage 1
 * architecture proposal) is Stage 5 work, not this.
 */
export type VisionState =
  | "idle"
  | "requesting_permission"
  | "camera_active"
  | "no_hand"
  | "hand_detected"
  | "processing"
  | "error";

export interface NormalizedPoint {
  x: number;
  y: number;
}
