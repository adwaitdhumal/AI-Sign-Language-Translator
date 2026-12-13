import type { SignPrediction } from "./types";

interface SignRecognitionBadgeProps {
  prediction: SignPrediction | null;
  processingMs: number | null;
  isConnected: boolean;
}

export function SignRecognitionBadge({
  prediction,
  processingMs,
  isConnected,
}: SignRecognitionBadgeProps) {
  if (!isConnected) {
    return (
      <div className="flex items-center gap-2 rounded-md border border-border bg-surface/80 px-3 py-1.5 text-xs text-muted-foreground backdrop-blur-sm">
        <span className="h-2 w-2 rounded-full bg-amber-500" />
        Recognition offline
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="flex items-center gap-2 rounded-md border border-border bg-surface/80 px-3 py-1.5 text-xs text-muted-foreground backdrop-blur-sm">
        <span className="h-2 w-2 rounded-full bg-emerald-500" />
        Awaiting hand gesture…
      </div>
    );
  }

  const confidencePct = Math.round(prediction.confidence * 100);
  const isConfident = prediction.is_confident;

  return (
    <div className="flex items-center gap-3 rounded-lg border border-border bg-surface/90 px-4 py-2 shadow-sm backdrop-blur-sm">
      <div className="flex flex-col">
        <span className="text-xs uppercase tracking-wider text-muted-foreground">Sign</span>
        <span className="text-2xl font-bold tracking-tight text-foreground">
          {prediction.label}
        </span>
      </div>

      <div className="h-8 w-px bg-border" />

      <div className="flex flex-col">
        <span className="text-xs uppercase tracking-wider text-muted-foreground">Confidence</span>
        <span
          className={`text-sm font-semibold ${
            isConfident ? "text-emerald-500" : "text-amber-500"
          }`}
        >
          {confidencePct}%
          {!isConfident && prediction.unconfident_reason && (
            <span className="ml-1 text-xs text-amber-500/80 font-normal">
              ({prediction.unconfident_reason === "LOW_CONFIDENCE" ? "Low" : "Ambiguous"})
            </span>
          )}
        </span>
      </div>

      {processingMs !== null && (
        <>
          <div className="h-8 w-px bg-border" />
          <div className="flex flex-col">
            <span className="text-xs uppercase tracking-wider text-muted-foreground">Latency</span>
            <span className="text-sm font-mono text-muted-foreground">
              {processingMs.toFixed(1)}ms
            </span>
          </div>
        </>
      )}
    </div>
  );
}
