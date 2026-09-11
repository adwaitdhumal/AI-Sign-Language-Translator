import { CameraPreview } from "@/features/camera/CameraPreview";
import { BenchmarkPanel } from "@/features/camera/BenchmarkPanel";

/**
 * Application shell.
 *
 * Stage 2: demonstrates the computer-vision pipeline (camera capture,
 * client-side hand detection, landmark overlay, transport benchmark
 * panel). Still not the final Stage 5 product UI - no recognition,
 * translation, or speech exists yet.
 */
export function App() {
  return (
    <main className="flex min-h-screen flex-col items-center gap-8 bg-background px-6 py-12 text-center text-foreground">
      <div className="flex flex-col items-center gap-2">
        <span className="rounded-md border border-border bg-surface px-3 py-1 text-sm text-muted-foreground">
          Stage 2 - Computer Vision
        </span>
        <h1 className="text-3xl font-semibold tracking-tight">ASL Translator</h1>
        <p className="max-w-md text-muted-foreground">
          Camera capture and hand landmark detection are wired up. Sign
          recognition and translation are introduced in later stages.
        </p>
      </div>

      <CameraPreview />
      <BenchmarkPanel />
    </main>
  );
}
