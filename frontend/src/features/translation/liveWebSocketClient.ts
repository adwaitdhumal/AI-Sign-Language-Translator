/**
 * Focused WebSocket client for the Stage 5.1/5.2 /ws/live endpoint.
 * Manages connection lifecycle, strongly-typed message dispatch,
 * incoming server event routing, and connection error handling.
 */

import type {
  HandLandmarksPayload,
  LiveErrorMessage,
  LivePingMessage,
  LivePongResponse,
  LiveSessionControlAck,
  LiveSessionControlMessage,
  LiveStateResponse,
  LiveStreamInputMessage,
} from "./types";

export type StateHandler = (state: LiveStateResponse) => void;
export type ErrorHandler = (error: LiveErrorMessage) => void;
export type ControlAckHandler = (ack: LiveSessionControlAck) => void;
export type PongHandler = (pong: LivePongResponse) => void;
export type CloseHandler = (event: CloseEvent) => void;

export class LiveWebSocketClient {
  private socket: WebSocket | null = null;
  private seq = 0;
  private pingSeq = 0;

  private stateHandlers = new Set<StateHandler>();
  private errorHandlers = new Set<ErrorHandler>();
  private ackHandlers = new Set<ControlAckHandler>();
  private pongHandlers = new Set<PongHandler>();
  private closeHandlers = new Set<CloseHandler>();

  constructor(private readonly url: string = "ws://localhost:8000/ws/live") {}

  get isConnected(): boolean {
    return this.socket !== null && this.socket.readyState === WebSocket.OPEN;
  }

  async connect(): Promise<void> {
    if (this.isConnected) {
      return;
    }

    // Close any dead or connecting socket before starting a new one
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }

    return new Promise<void>((resolve, reject) => {
      let settled = false;

      try {
        const ws = new WebSocket(this.url);

        ws.onopen = () => {
          if (!settled) {
            settled = true;
            this.socket = ws;
            resolve();
          }
        };

        ws.onerror = () => {
          if (!settled) {
            settled = true;
            reject(new Error(`Failed to connect to live translation WebSocket at ${this.url}`));
          }
        };

        ws.onclose = (event: CloseEvent) => {
          this._handleClose(event);
          if (!settled) {
            settled = true;
            reject(new Error(`WebSocket closed during connection with code ${event.code}`));
          }
        };

        ws.onmessage = (event: MessageEvent<string>) => {
          this._handleMessage(event.data);
        };
      } catch (err) {
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  disconnect(): void {
    if (this.socket) {
      // Prevent further callbacks during intentional disconnect
      const ws = this.socket;
      this.socket = null;
      ws.onclose = null;
      ws.onerror = null;
      ws.onmessage = null;
      ws.close(1000, "Client disconnected");
    }
    this.seq = 0;
    this.pingSeq = 0;
  }

  sendStreamInput(hands: HandLandmarksPayload[]): void {
    if (!this.isConnected) {
      return;
    }

    this.seq += 1;
    const message: LiveStreamInputMessage = {
      type: "stream_input",
      seq: this.seq,
      client_sent_at_ms: Date.now(),
      hands,
    };

    this.socket?.send(JSON.stringify(message));
  }

  sendSessionControl(action: "reset" = "reset"): void {
    if (!this.isConnected) {
      return;
    }

    const message: LiveSessionControlMessage = {
      type: "session_control",
      action,
    };

    this.socket?.send(JSON.stringify(message));
  }

  sendPing(): void {
    if (!this.isConnected) {
      return;
    }

    this.pingSeq += 1;
    const message: LivePingMessage = {
      type: "ping",
      seq: this.pingSeq,
      client_sent_at_ms: Date.now(),
    };

    this.socket?.send(JSON.stringify(message));
  }

  onState(handler: StateHandler): () => void {
    this.stateHandlers.add(handler);
    return () => {
      this.stateHandlers.delete(handler);
    };
  }

  onError(handler: ErrorHandler): () => void {
    this.errorHandlers.add(handler);
    return () => {
      this.errorHandlers.delete(handler);
    };
  }

  onControlAck(handler: ControlAckHandler): () => void {
    this.ackHandlers.add(handler);
    return () => {
      this.ackHandlers.delete(handler);
    };
  }

  onPong(handler: PongHandler): () => void {
    this.pongHandlers.add(handler);
    return () => {
      this.pongHandlers.delete(handler);
    };
  }

  onClose(handler: CloseHandler): () => void {
    this.closeHandlers.add(handler);
    return () => {
      this.closeHandlers.delete(handler);
    };
  }

  private _handleMessage(raw: string): void {
    let payload: Record<string, unknown>;

    try {
      payload = JSON.parse(raw);
    } catch {
      this._dispatchError({
        type: "error",
        error_code: "MALFORMED_JSON",
        message: "Server sent unparseable non-JSON data",
        recoverable: true,
      });
      return;
    }

    const messageType = payload.type;

    switch (messageType) {
      case "live_state":
        this._dispatchState(payload as unknown as LiveStateResponse);
        break;

      case "session_control_ack":
        this._dispatchAck(payload as unknown as LiveSessionControlAck);
        break;

      case "pong":
        this._dispatchPong(payload as unknown as LivePongResponse);
        break;

      case "error":
        this._dispatchError(payload as unknown as LiveErrorMessage);
        break;

      default:
        this._dispatchError({
          type: "error",
          error_code: "UNSUPPORTED_SERVER_MESSAGE",
          message: `Received unrecognized message type from server: ${String(messageType)}`,
          recoverable: true,
        });
        break;
    }
  }

  private _handleClose(event: CloseEvent): void {
    for (const handler of this.closeHandlers) {
      try {
        handler(event);
      } catch {
        // Suppress listener error
      }
    }
  }

  private _dispatchState(state: LiveStateResponse): void {
    for (const handler of this.stateHandlers) {
      try {
        handler(state);
      } catch {
        // Suppress listener error
      }
    }
  }

  private _dispatchError(error: LiveErrorMessage): void {
    for (const handler of this.errorHandlers) {
      try {
        handler(error);
      } catch {
        // Suppress listener error
      }
    }
  }

  private _dispatchAck(ack: LiveSessionControlAck): void {
    for (const handler of this.ackHandlers) {
      try {
        handler(ack);
      } catch {
        // Suppress listener error
      }
    }
  }

  private _dispatchPong(pong: LivePongResponse): void {
    for (const handler of this.pongHandlers) {
      try {
        handler(pong);
      } catch {
        // Suppress listener error
      }
    }
  }
}
