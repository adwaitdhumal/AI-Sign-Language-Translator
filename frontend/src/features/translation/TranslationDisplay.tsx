/**
 * Clean presentation display for live translation output,
 * active sign recognition, state badge, speech indicator, and session controls.
 */

import type { LivePresentationState, SignPrediction } from "./types";

interface TranslationDisplayProps {
  state: LivePresentationState;
  translationText: string;
  isPartial: boolean;
  validationState: string;
  recentSigns: string[];
  activePrediction: SignPrediction | null;
  serverProcessingMs: number | null;
  isSpeaking: boolean;
  errorMessage: string | null;
  onReset: () => void;
}

const STATE_COLORS: Record<LivePresentationState, string> = {
  IDLE: "bg-surface text-muted-foreground border-border",
  CAMERA_ACTIVE: "bg-surface-raised text-foreground border-border",
  HAND_DETECTED: "bg-surface-raised text-accent border-accent/40",
  ANALYZING: "bg-amber-950/40 text-amber-300 border-amber-500/40",
  SIGN_RECOGNIZED: "bg-emerald-950/40 text-emerald-300 border-emerald-500/40",
  TRANSLATION_UPDATED: "bg-cyan-950/40 text-cyan-300 border-cyan-500/40",
  SPEAKING: "bg-indigo-950/40 text-indigo-300 border-indigo-500/40",
  ERROR: "bg-rose-950/40 text-rose-300 border-rose-500/40",
};

export function TranslationDisplay({
  state,
  translationText,
  isPartial,
  validationState,
  recentSigns,
  activePrediction,
  serverProcessingMs,
  isSpeaking,
  errorMessage,
  onReset,
}: TranslationDisplayProps) {
  return (
    <div className="flex w-full max-w-2xl flex-col gap-4 rounded-lg border border-border bg-surface p-6 text-left">
      {/* Header bar: State badge, speech indicator, and reset control */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span
            data-testid="presentation-state-badge"
            className={`rounded-full border px-3 py-1 text-xs font-medium tracking-wide ${STATE_COLORS[state]}`}
          >
            {state}
          </span>
          {isSpeaking && (
            <span
              data-testid="speaking-indicator"
              className="flex items-center gap-1 rounded-full border border-indigo-500/40 bg-indigo-950/40 px-2 py-0.5 text-xs text-indigo-300"
            >
              <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-indigo-400" />
              Speaking
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onReset}
          className="rounded border border-border bg-surface-raised px-3 py-1 text-xs text-muted-foreground transition-colors hover:bg-border hover:text-foreground"
        >
          Reset Session
        </button>
      </div>

      {/* Error alert if present */}
      {errorMessage && (
        <div
          role="alert"
          className="rounded border border-rose-500/40 bg-rose-950/30 p-3 text-sm text-rose-300"
        >
          {errorMessage}
        </div>
      )}

      {/* Primary Translation Output */}
      <div className="flex flex-col gap-1 rounded border border-border/60 bg-surface-raised p-4">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>Translation</span>
          {translationText && (
            <span className="uppercase tracking-wider">
              {isPartial ? "In Progress" : "Final"} ({validationState})
            </span>
          )}
        </div>
        <p
          data-testid="translation-text"
          className="min-h-[2.5rem] text-2xl font-semibold tracking-tight text-foreground"
        >
          {translationText || (
            <span className="text-muted-foreground/50 font-normal italic">
              Awaiting sign sequence...
            </span>
          )}
        </p>
      </div>

      {/* Secondary Recognition & Stream Info */}
      <div className="grid grid-cols-2 gap-4 text-xs">
        {/* Active Sign Classification */}
        <div className="flex flex-col gap-1 rounded border border-border/40 bg-surface-raised/50 p-3">
          <span className="text-muted-foreground">Active Sign</span>
          <div className="flex items-center gap-2">
            <span className="font-mono text-sm font-semibold text-foreground">
              {activePrediction?.label ?? "—"}
            </span>
            {activePrediction && (
              <span className="text-muted-foreground">
                ({Math.round(activePrediction.confidence * 100)}%)
              </span>
            )}
          </div>
        </div>

        {/* Server Turnaround Latency */}
        <div className="flex flex-col gap-1 rounded border border-border/40 bg-surface-raised/50 p-3">
          <span className="text-muted-foreground">Server Latency</span>
          <span className="font-mono text-sm text-foreground">
            {serverProcessingMs !== null ? `${serverProcessingMs.toFixed(1)} ms` : "—"}
          </span>
        </div>
      </div>

      {/* Recent tokens in current sequence */}
      {recentSigns.length > 0 && (
        <div className="flex flex-col gap-1">
          <span className="text-xs text-muted-foreground">Sign Tokens:</span>
          <div className="flex flex-wrap gap-1.5">
            {recentSigns.map((sign, idx) => (
              <span
                key={`${sign}-${idx}`}
                className="rounded border border-border bg-surface-raised px-2 py-0.5 font-mono text-xs text-foreground"
              >
                {sign}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
