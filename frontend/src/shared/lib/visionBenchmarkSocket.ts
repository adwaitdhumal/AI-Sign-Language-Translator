/**
 * Minimal WebSocket client for the Stage 2 transport benchmark (Part
 * 7/8) - only what's needed to send frame/landmarks_ping messages and
 * time the round trip. No reconnection logic, no auth, no message
 * queueing - those are explicitly out of scope for the Stage 2
 * benchmark (Part 8).
 */

export interface BenchmarkSample {
  seq: number;
  roundTripMs: number;
}

type PendingResolvers = Map<number, (sample: BenchmarkSample) => void>;

export class VisionBenchmarkSocket {
  private socket: WebSocket | null = null;
  private readonly pending: PendingResolvers = new Map();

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

  close(): void {
    this.socket?.close();
    this.socket = null;
    this.pending.clear();
  }

  /** Option A: ping-only round trip (no frame payload). */
  async pingLandmarks(seq: number, handCount: number): Promise<BenchmarkSample> {
    return this._sendAndWait(seq, () => {
      this._send({
        type: "landmarks_ping",
        seq,
        client_sent_at_ms: Date.now(),
        hand_count: handCount,
      });
    });
  }

  /** Option B: real frame bytes, backend runs MediaPipe. */
  async sendFrame(seq: number, frame: Blob): Promise<BenchmarkSample> {
    return this._sendAndWait(seq, async () => {
      this._send({ type: "frame", seq, client_sent_at_ms: Date.now() });
      this.socket?.send(await frame.arrayBuffer());
    });
  }

  private async _sendAndWait(
    seq: number,
    send: () => void | Promise<void>,
  ): Promise<BenchmarkSample> {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      throw new Error("VisionBenchmarkSocket is not connected");
    }
    const startedAt = performance.now();
    const result = new Promise<BenchmarkSample>((resolve) => {
      this.pending.set(seq, (sample) => resolve(sample));
    });
    await send();
    const sample = await result;
    return { ...sample, roundTripMs: performance.now() - startedAt };
  }

  private _send(payload: unknown): void {
    this.socket?.send(JSON.stringify(payload));
  }

  private _handleMessage(raw: string): void {
    const message = JSON.parse(raw) as { type: string; seq?: number };
    if (typeof message.seq !== "number") return;

    const resolve = this.pending.get(message.seq);
    if (!resolve) return;
    this.pending.delete(message.seq);
    resolve({ seq: message.seq, roundTripMs: 0 }); // roundTripMs filled in by _sendAndWait
  }
}
