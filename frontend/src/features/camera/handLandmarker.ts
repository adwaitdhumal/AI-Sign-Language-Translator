import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
} from "@mediapipe/tasks-vision";

/**
 * Client-side (browser) hand landmark detection - this is what "Option
 * A" in the Stage 2 transport benchmark (Part 7) measures against:
 * Browser -> MediaPipe -> landmarks -> WebSocket -> backend.
 *
 * The WASM fileset and model are loaded from Google's CDN, matching
 * the current official MediaPipe Web/JS sample pattern - not
 * self-hosted, since Stage 2 doesn't decide final asset hosting.
 * Verified against @mediapipe/tasks-vision's current documented API
 * (FilesetResolver.forVisionTasks / HandLandmarker.createFromOptions),
 * not assumed.
 */

const WASM_FILESET_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";
const MODEL_ASSET_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

let landmarkerPromise: Promise<HandLandmarker> | null = null;

/** Lazily creates (once) and returns the shared HandLandmarker instance. */
function getHandLandmarker(): Promise<HandLandmarker> {
  landmarkerPromise ??= (async () => {
    const vision = await FilesetResolver.forVisionTasks(WASM_FILESET_URL);
    return HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_ASSET_URL },
      runningMode: "VIDEO",
      numHands: 2,
    });
  })();
  return landmarkerPromise;
}

/**
 * Detects hands in the current video frame. Must only be called with
 * `runningMode: "VIDEO"` (set above) and a strictly increasing
 * timestamp per MediaPipe's documented VIDEO-mode contract.
 */
export async function detectHandsInVideoFrame(
  video: HTMLVideoElement,
  timestampMs: number,
): Promise<HandLandmarkerResult> {
  const landmarker = await getHandLandmarker();
  return landmarker.detectForVideo(video, timestampMs);
}

export function closeHandLandmarker(): void {
  if (landmarkerPromise) {
    void landmarkerPromise.then((landmarker) => landmarker.close());
    landmarkerPromise = null;
  }
}
