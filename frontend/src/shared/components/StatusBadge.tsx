/**
 * StatusBadge: Accessible, color-coded visual indicator for the 8
 * authoritative live presentation states.
 */

import type { LivePresentationState } from "@/features/translation/types";

interface StatusBadgeProps {
  state: LivePresentationState;
  className?: string;
}

const STATE_CLASSES: Record<LivePresentationState, string> = {
  IDLE: "bg-surface text-muted-foreground border-border",
  CAMERA_ACTIVE: "bg-surface-raised text-foreground border-border",
  HAND_DETECTED: "bg-cyan-950/40 text-cyan-300 border-cyan-500/40",
  ANALYZING: "bg-amber-950/40 text-amber-300 border-amber-500/40",
  SIGN_RECOGNIZED: "bg-emerald-950/40 text-emerald-300 border-emerald-500/40",
  TRANSLATION_UPDATED: "bg-cyan-950/40 text-cyan-300 border-cyan-500/40",
  SPEAKING: "bg-indigo-950/40 text-indigo-300 border-indigo-500/40",
  ERROR: "bg-rose-950/40 text-rose-300 border-rose-500/40",
};

const DOT_CLASSES: Record<LivePresentationState, string> = {
  IDLE: "bg-muted-foreground/50",
  CAMERA_ACTIVE: "bg-foreground/70",
  HAND_DETECTED: "bg-cyan-400 shadow-[0_0_8px_rgba(79,209,255,0.6)]",
  ANALYZING: "bg-amber-400 animate-pulse shadow-[0_0_8px_rgba(245,185,66,0.6)]",
  SIGN_RECOGNIZED: "bg-emerald-400 shadow-[0_0_8px_rgba(61,220,132,0.6)]",
  TRANSLATION_UPDATED: "bg-cyan-300 shadow-[0_0_8px_rgba(34,211,238,0.6)]",
  SPEAKING: "bg-indigo-400 animate-pulse shadow-[0_0_8px_rgba(129,140,248,0.6)]",
  ERROR: "bg-rose-400 shadow-[0_0_8px_rgba(255,107,107,0.6)]",
};

export function StatusBadge({ state, className = "" }: StatusBadgeProps) {
  return (
    <span
      role="status"
      data-testid="presentation-state-badge"
      data-state={state}
      aria-label={`System status: ${state}`}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-mono font-medium tracking-wide transition-colors duration-200 ${STATE_CLASSES[state]} ${className}`}
    >
      <span
        aria-hidden="true"
        className={`inline-block h-1.5 w-1.5 rounded-full transition-colors duration-200 ${DOT_CLASSES[state]}`}
      />
      {state}
    </span>
  );
}
