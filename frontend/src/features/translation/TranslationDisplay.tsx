/**
 * TranslationDisplay: Elevated presentation display for live translation output,
 * active sign recognition, status badges, animated speech indicators, and session controls.
 */

import { StatusBadge } from "@/shared/components/StatusBadge";
import { AudioWaveform } from "@/shared/components/AudioWaveform";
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
  onReplay?: () => void;
}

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
  onReplay,
}: TranslationDisplayProps) {
  return (
    <div className="flex w-full max-w-3xl flex-col gap-4 rounded-xl border border-border bg-surface p-5 sm:p-6 text-left shadow-elevation-2">
      {/* Top Meta Bar: State badge, speaking waveform, validation tag, and session actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border/50 pb-3">
        <div className="flex flex-wrap items-center gap-2 sm:gap-3">
          <StatusBadge state={state} />

          {isSpeaking && (
            <span
              data-testid="speaking-indicator"
              className="flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-950/40 px-2.5 py-0.5 text-xs font-medium text-indigo-300"
            >
              <AudioWaveform active={true} />
              <span>Speaking</span>
            </span>
          )}

          {translationText && (
            <span className="rounded border border-border bg-surface-raised px-2 py-0.5 font-mono text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
              {isPartial ? "In Progress" : "Final"} ({validationState})
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {onReplay && translationText && (
            <button
              type="button"
              onClick={onReplay}
              aria-label="Replay translation speech"
              className="flex items-center gap-1 rounded border border-border bg-surface-raised px-2.5 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-border hover:text-foreground"
            >
              <svg
                className="h-3 w-3"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
              </svg>
              <span>Replay</span>
            </button>
          )}

          <button
            type="button"
            onClick={onReset}
            className="rounded border border-border bg-surface-raised px-3 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-border hover:text-foreground"
          >
            Reset Session
          </button>
        </div>
      </div>

      {/* Error alert banner if present */}
      {errorMessage && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-rose-500/40 bg-rose-950/30 p-3.5 text-sm text-rose-300 shadow-sm"
        >
          <svg
            className="mt-0.5 h-4 w-4 shrink-0 text-rose-400"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="10" />
            <line x1="12" y1="8" x2="12" y2="12" />
            <line x1="12" y1="16" x2="12.01" y2="16" />
          </svg>
          <div>{errorMessage}</div>
        </div>
      )}

      {/* Primary Translation Output Card */}
      <div className="flex flex-col gap-1.5 rounded-lg border border-border/70 bg-surface-raised p-4 sm:p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-muted-foreground">
          <span>Translation</span>
          <span className="font-mono text-[10px] text-muted-foreground/70">
            {isPartial ? "Decoding..." : "Ready"}
          </span>
        </div>
        <output
          data-testid="translation-text"
          aria-live="polite"
          aria-atomic="true"
          className="min-h-[3.5rem] text-2xl sm:text-3xl font-semibold tracking-tight text-foreground transition-opacity duration-200"
        >
          {translationText || (
            <span className="text-muted-foreground/50 font-normal italic">
              Awaiting sign sequence...
            </span>
          )}
        </output>
      </div>

      {/* Secondary Recognition HUD & Stream Metrics */}
      <div className="grid grid-cols-2 gap-3 sm:gap-4 text-xs">
        {/* Active Sign Classification Pill */}
        <div className="flex flex-col gap-1 rounded-lg border border-border/40 bg-surface-raised/60 p-3">
          <span className="font-medium uppercase tracking-wider text-muted-foreground">
            Active Sign
          </span>
          <div className="flex items-center gap-2">
            <span className="font-mono text-base font-bold text-accent">
              {activePrediction?.label ?? "—"}
            </span>
            {activePrediction && (
              <span className="font-mono text-xs text-muted-foreground">
                ({Math.round(activePrediction.confidence * 100)}%)
              </span>
            )}
          </div>
        </div>

        {/* Server Turnaround Latency Readout */}
        <div className="flex flex-col gap-1 rounded-lg border border-border/40 bg-surface-raised/60 p-3">
          <span className="font-medium uppercase tracking-wider text-muted-foreground">
            Server Latency
          </span>
          <span className="font-mono text-base font-semibold text-foreground">
            {serverProcessingMs !== null ? `${serverProcessingMs.toFixed(1)} ms` : "—"}
          </span>
        </div>
      </div>

      {/* Chronological Sign Token Sequence Tray */}
      {recentSigns.length > 0 && (
        <div className="flex flex-col gap-1.5 pt-1">
          <span className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
            Sign Tokens:
          </span>
          <div className="flex flex-wrap gap-1.5">
            {recentSigns.map((sign, idx) => (
              <span
                key={`${sign}-${idx}`}
                className="rounded border border-border bg-surface-raised px-2.5 py-0.5 font-mono text-xs font-medium text-foreground shadow-sm"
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
