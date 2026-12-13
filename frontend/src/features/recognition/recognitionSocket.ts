import type { RecognitionResultMessage, RecognitionErrorMessage } from "./types";

export type RecognitionHandler = (result: RecognitionResultMessage) => void;
export type ErrorHandler = (error: RecognitionErrorMessage) => void;

export class RecognitionSocket {
  private socket: WebSocket | null = null;
  private seq = 0;
  private onResultCallback: RecognitionHandler | null = null;
  private onErrorCallback: ErrorHandler | null = null;

  constructor(private readonly url: string) {}

  async connect(): Promise<void> {
    await new Promise<void>((resolve, reject) => {
      const socket = new WebSocket(this.url);
      socket.onopen = () => resolve();
      socket.onerror = () => reject(new Error(`Failed to connect to ${this.url}`));
      socket.onmessage = (event: MessageEvent<string>) => this._handleMessage(event.data);
      this.socket = socket;
    });
  }

  onResult(handler: RecognitionHandler): void {
    this.onResultCallback = handler;
  }

  onError(handler: ErrorHandler): void {
    this.onErrorCallback = handler;
  }

  sendLandmarks(
    hands: Array<{
      handedness: string;
      handedness_confidence: number;
      landmarks: Array<{ x: number; y: number; z: number }>;
    }>,
  ): void {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      return;
    }

    this.seq += 1;
    const payload = {
      type: "recognition_landmarks",
      seq: this.seq,
      client_sent_at_ms: Date.now(),
      hands,
    };

    this.socket.send(JSON.stringify(payload));
  }

  close(): void {
    this.socket?.close();
    this.socket = null;
    this.onResultCallback = null;
    this.onErrorCallback = null;
  }

  private _handleMessage(raw: string): void {
    try {
      const data = JSON.parse(raw);
      if (data.type === "recognition_result") {
        this.onResultCallback?.(data as RecognitionResultMessage);
      } else if (data.type === "error") {
        this.onErrorCallback?.(data as RecognitionErrorMessage);
      }
    } catch {
      // Ignore unparseable frames
    }
  }
}
