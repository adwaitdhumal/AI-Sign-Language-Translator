/**
 * Browser-native Web Speech API adapter implementing the SpeechService interface.
 * Decouples speech synthesis from UI components, handles browser capability checks,
 * manages speaking state, and prevents duplicate speech iterations for identical translations.
 */

import type { SpeechService } from "./types";

export class WebSpeechAdapter implements SpeechService {
  private _isSpeaking = false;
  private _lastSpokenText: string | null = null;
  private readonly _listeners = new Set<(isSpeaking: boolean) => void>();

  isSupported(): boolean {
    return (
      typeof window !== "undefined" &&
      Boolean(window.speechSynthesis) &&
      Boolean(window.SpeechSynthesisUtterance)
    );
  }

  isSpeaking(): boolean {
    return this._isSpeaking;
  }

  onStateChange(listener: (isSpeaking: boolean) => void): () => void {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  private _notify(isSpeaking: boolean): void {
    if (this._isSpeaking !== isSpeaking) {
      this._isSpeaking = isSpeaking;
      for (const listener of this._listeners) {
        try {
          listener(isSpeaking);
        } catch {
          // Prevent faulty listeners from interrupting state flow
        }
      }
    }
  }

  async speak(text: string): Promise<boolean> {
    if (!this.isSupported()) {
      return false;
    }

    const trimmed = text.trim();
    if (!trimmed) {
      return false;
    }

    // Duplicate speech prevention: do not re-vocalize identical text consecutively
    if (this._lastSpokenText !== null && trimmed.toLowerCase() === this._lastSpokenText.toLowerCase()) {
      return false;
    }

    this._lastSpokenText = trimmed;

    try {
      // Cancel any ongoing utterance before speaking new text
      window.speechSynthesis.cancel();

      const utterance = new SpeechSynthesisUtterance(trimmed);
      utterance.lang = "en-US";
      utterance.rate = 1.0;
      utterance.pitch = 1.0;

      utterance.onstart = () => {
        this._notify(true);
      };

      utterance.onend = () => {
        this._notify(false);
      };

      utterance.onerror = () => {
        this._notify(false);
      };

      window.speechSynthesis.speak(utterance);
      return true;
    } catch {
      this._notify(false);
      return false;
    }
  }

  stop(): void {
    if (this.isSupported()) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Suppress browser cancellation errors
      }
    }
    this._notify(false);
  }

  reset(): void {
    this.stop();
    this._lastSpokenText = null;
  }
}
