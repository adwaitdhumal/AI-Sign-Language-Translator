/**
 * Header: Studio top bar containing branding, live connection status,
 * voice synthesis toggle, and session reset control.
 */

interface HeaderProps {
  isConnected: boolean;
  isVoiceMuted: boolean;
  onToggleVoice: () => void;
  onReset: () => void;
}

export function Header({
  isConnected,
  isVoiceMuted,
  onToggleVoice,
  onReset,
}: HeaderProps) {
  return (
    <header className="flex w-full max-w-4xl items-center justify-between border-b border-border/60 pb-4 pt-1">
      {/* Brand & Studio Tag */}
      <div className="flex items-center gap-2.5">
        <div className="flex h-7 w-7 items-center justify-center rounded-md border border-accent/30 bg-accent/10 text-accent">
          {/* Stylized AI/Sign icon */}
          <svg
            className="h-4 w-4"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M7 10v12" />
            <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
          </svg>
        </div>
        <div className="flex items-center gap-2">
          <h1 className="text-lg font-semibold tracking-tight text-foreground">
            ASL Translator
          </h1>
          <span className="rounded border border-accent/20 bg-accent/5 px-1.5 py-0.5 font-mono text-[10px] font-medium tracking-wider text-accent uppercase">
            Live Studio
          </span>
        </div>
      </div>

      {/* Control Strip & Connection Status */}
      <div className="flex items-center gap-2 sm:gap-3">
        {/* Live connection indicator */}
        <div
          data-testid="connection-status"
          className="flex items-center gap-1.5 rounded-full border border-border bg-surface px-2.5 py-1 text-xs text-muted-foreground"
        >
          <span
            aria-hidden="true"
            className={`h-2 w-2 rounded-full transition-colors duration-200 ${
              isConnected
                ? "bg-emerald-400 shadow-[0_0_8px_rgba(61,220,132,0.6)]"
                : "bg-neutral-600"
            }`}
          />
          <span className="hidden sm:inline font-mono text-[11px]">
            {isConnected ? "Connected" : "Disconnected"}
          </span>
        </div>

        {/* Voice Speech Toggle */}
        <button
          type="button"
          onClick={onToggleVoice}
          aria-label={isVoiceMuted ? "Enable speech audio" : "Mute speech audio"}
          aria-pressed={!isVoiceMuted}
          className={`flex min-h-[44px] min-w-[44px] items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors sm:min-h-[36px] sm:min-w-0 ${
            isVoiceMuted
              ? "border-border bg-surface text-muted-foreground hover:bg-surface-raised hover:text-foreground"
              : "border-indigo-500/40 bg-indigo-950/30 text-indigo-300 hover:bg-indigo-900/40"
          }`}
        >
          {isVoiceMuted ? (
            <svg
              className="h-3.5 w-3.5"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              <line x1="22" y1="9" x2="16" y2="15" />
              <line x1="16" y1="9" x2="22" y2="15" />
            </svg>
          ) : (
            <svg
              className="h-3.5 w-3.5"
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
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
            </svg>
          )}
          <span className="hidden sm:inline">
            {isVoiceMuted ? "Muted" : "Voice On"}
          </span>
        </button>

        {/* Reset Session Control */}
        <button
          type="button"
          onClick={onReset}
          aria-label="Reset translation session"
          className="flex min-h-[44px] min-w-[44px] items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-surface-raised hover:text-foreground sm:min-h-[36px] sm:min-w-0"
        >
          <svg
            className="h-3.5 w-3.5"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
            <path d="M3 3v5h5" />
            <path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16" />
            <path d="M16 21h5v-5" />
          </svg>
          <span className="hidden sm:inline">Reset</span>
        </button>
      </div>
    </header>
  );
}
