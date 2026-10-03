/**
 * Abstract speech synthesis contract for real-time translation output.
 * Keeps speech functionality decoupled, modular, and replaceable.
 */

export interface SpeechService {
  /**
   * Vocalizes the provided text if supported and not a duplicate.
   * Resolves to true if speech was queued/started, false if skipped or unsupported.
   */
  speak(text: string): Promise<boolean>;

  /** Stops any currently ongoing speech synthesis. */
  stop(): void;

  /** Resets internal state, clearing duplicate-prevention memory. */
  reset(): void;

  /** Checks if speech synthesis is supported in the current environment. */
  isSupported(): boolean;

  /** Returns true if speech is actively vocalizing. */
  isSpeaking(): boolean;

  /** Subscribes to speaking state transitions (started vs ended/stopped). */
  onStateChange(listener: (isSpeaking: boolean) => void): () => void;
}
