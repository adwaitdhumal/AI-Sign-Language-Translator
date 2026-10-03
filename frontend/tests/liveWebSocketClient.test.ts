import { describe, expect, it, beforeEach, afterEach } from "vitest";
import { LiveWebSocketClient } from "@/features/translation/liveWebSocketClient";
import type {
  HandLandmarksPayload,
  LiveErrorMessage,
  LivePongResponse,
  LiveSessionControlAck,
  LiveStateResponse,
} from "@/features/translation/types";

class MockWebSocket {
  static OPEN = 1;
  static CLOSED = 3;

  readyState = MockWebSocket.OPEN;
  url: string;
  sentMessages: string[] = [];

  onopen: (() => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((error: Event) => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    setTimeout(() => {
      this.onopen?.();
    }, 0);
  }

  send(data: string) {
    this.sentMessages.push(data);
  }

  close(code = 1000, reason = "") {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({ code, reason } as CloseEvent);
  }

  // Helper to simulate receiving message from server
  simulateServerMessage(payload: unknown) {
    const data = typeof payload === "string" ? payload : JSON.stringify(payload);
    this.onmessage?.({ data } as MessageEvent<string>);
  }
}

describe("LiveWebSocketClient", () => {
  const originalWebSocket = globalThis.WebSocket;
  let mockSocketInstance: MockWebSocket | null = null;

  beforeEach(() => {
    (globalThis as unknown as { WebSocket: unknown }).WebSocket = class extends MockWebSocket {
      constructor(url: string) {
        super(url);
        // eslint-disable-next-line @typescript-eslint/no-this-alias
        mockSocketInstance = this;
      }
    };
  });

  afterEach(() => {
    globalThis.WebSocket = originalWebSocket;
    mockSocketInstance = null;
  });

  it("manages connection and disconnection lifecycle", async () => {
    const client = new LiveWebSocketClient("ws://localhost:8000/ws/live");
    expect(client.isConnected).toBe(false);

    await client.connect();
    expect(client.isConnected).toBe(true);

    client.disconnect();
    expect(client.isConnected).toBe(false);
  });

  it("constructs and sends stream_input messages with increasing sequence numbers", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const dummyHands: HandLandmarksPayload[] = [
      {
        handedness: "Right",
        handedness_confidence: 0.98,
        landmarks: [{ x: 0.1, y: 0.2, z: 0.3 }],
      },
    ];

    client.sendStreamInput(dummyHands);
    expect(mockSocketInstance?.sentMessages.length).toBe(1);

    const firstSent = JSON.parse(mockSocketInstance!.sentMessages[0]!);
    expect(firstSent.type).toBe("stream_input");
    expect(firstSent.seq).toBe(1);
    expect(typeof firstSent.client_sent_at_ms).toBe("number");
    expect(firstSent.hands).toEqual(dummyHands);

    // Second message increments sequence number
    client.sendStreamInput([]);
    expect(mockSocketInstance?.sentMessages.length).toBe(2);
    const secondSent = JSON.parse(mockSocketInstance!.sentMessages[1]!);
    expect(secondSent.seq).toBe(2);
    expect(secondSent.hands).toEqual([]);
  });

  it("constructs and sends session_control messages", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    client.sendSessionControl("reset");
    expect(mockSocketInstance?.sentMessages.length).toBe(1);

    const sent = JSON.parse(mockSocketInstance!.sentMessages[0]!);
    expect(sent.type).toBe("session_control");
    expect(sent.action).toBe("reset");
  });

  it("constructs and sends ping messages", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    client.sendPing();
    expect(mockSocketInstance?.sentMessages.length).toBe(1);

    const sent = JSON.parse(mockSocketInstance!.sentMessages[0]!);
    expect(sent.type).toBe("ping");
    expect(sent.seq).toBe(1);
    expect(typeof sent.client_sent_at_ms).toBe("number");
  });

  it("parses and dispatches live_state events to listeners", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const receivedStates: LiveStateResponse[] = [];
    const unsubscribe = client.onState((state) => {
      receivedStates.push(state);
    });

    const mockState: LiveStateResponse = {
      type: "live_state",
      seq: 1,
      session_id: "sess_123",
      session_state: "SIGN_ACTIVE",
      frame_index: 42,
      active_prediction: {
        label: "HELLO",
        confidence: 0.95,
        is_confident: true,
        top_probabilities: { HELLO: 0.95 },
      },
      decoded_sign: null,
      translation_text: "HELLO",
      is_partial: true,
      validation_state: "VALIDATED",
      recent_signs: ["HELLO"],
      server_processing_ms: 1.8,
    };

    mockSocketInstance?.simulateServerMessage(mockState);
    expect(receivedStates.length).toBe(1);
    expect(receivedStates[0]).toEqual(mockState);

    unsubscribe();
  });

  it("parses and dispatches session_control_ack events", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const acks: LiveSessionControlAck[] = [];
    client.onControlAck((ack) => acks.push(ack));

    const mockAck: LiveSessionControlAck = {
      type: "session_control_ack",
      action: "reset",
      session_id: "sess_123",
      status: "ok",
    };

    mockSocketInstance?.simulateServerMessage(mockAck);
    expect(acks).toEqual([mockAck]);
  });

  it("parses and dispatches pong events", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const pongs: LivePongResponse[] = [];
    client.onPong((pong) => pongs.push(pong));

    const mockPong: LivePongResponse = {
      type: "pong",
      seq: 1,
      client_sent_at_ms: 1000,
      server_received_at_ms: 1005,
    };

    mockSocketInstance?.simulateServerMessage(mockPong);
    expect(pongs).toEqual([mockPong]);
  });

  it("handles malformed JSON payloads gracefully without throwing", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const errors: LiveErrorMessage[] = [];
    client.onError((err) => errors.push(err));

    mockSocketInstance?.simulateServerMessage("invalid non-json {{{{");
    expect(errors.length).toBe(1);
    expect(errors[0]?.error_code).toBe("MALFORMED_JSON");
  });

  it("handles unsupported server message types gracefully", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const errors: LiveErrorMessage[] = [];
    client.onError((err) => errors.push(err));

    mockSocketInstance?.simulateServerMessage({ type: "unknown_weird_event" });
    expect(errors.length).toBe(1);
    expect(errors[0]?.error_code).toBe("UNSUPPORTED_SERVER_MESSAGE");
  });

  it("dispatches server error messages to error handlers", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const errors: LiveErrorMessage[] = [];
    client.onError((err) => errors.push(err));

    const serverErr: LiveErrorMessage = {
      type: "error",
      seq: 1,
      error_code: "MODEL_UNAVAILABLE",
      message: "Model file not found on disk",
      recoverable: false,
    };

    mockSocketInstance?.simulateServerMessage(serverErr);
    expect(errors).toEqual([serverErr]);
  });

  it("notifies close listeners on connection closure", async () => {
    const client = new LiveWebSocketClient();
    await client.connect();

    const closeEvents: CloseEvent[] = [];
    client.onClose((evt) => closeEvents.push(evt));

    mockSocketInstance?.close(1011, "Model unavailable");
    expect(closeEvents.length).toBe(1);
    expect(closeEvents[0]?.code).toBe(1011);
  });
});
