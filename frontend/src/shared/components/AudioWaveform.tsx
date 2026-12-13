/**
 * AudioWaveform: 3-bar animated soundwave indicator.
 * Pure CSS animation driven by @keyframes soundwave, with zero JS execution overhead.
 */

interface AudioWaveformProps {
  active: boolean;
  className?: string;
}

export function AudioWaveform({ active, className = "" }: AudioWaveformProps) {
  return (
    <div
      data-testid="audio-waveform"
      data-active={active}
      aria-hidden="true"
      className={`inline-flex items-center gap-0.5 h-3.5 ${className}`}
    >
      <span
        className={`w-0.5 rounded-full bg-indigo-400 transition-all duration-200 ${
          active ? "animate-soundwave" : "h-1"
        }`}
        style={active ? { animationDelay: "0ms" } : undefined}
      />
      <span
        className={`w-0.5 rounded-full bg-indigo-400 transition-all duration-200 ${
          active ? "animate-soundwave" : "h-1.5"
        }`}
        style={active ? { animationDelay: "150ms" } : undefined}
      />
      <span
        className={`w-0.5 rounded-full bg-indigo-400 transition-all duration-200 ${
          active ? "animate-soundwave" : "h-1"
        }`}
        style={active ? { animationDelay: "300ms" } : undefined}
      />
    </div>
  );
}
