import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useLiveTranslationSession } from "@/features/translation/useLiveTranslationSession";
import type { SpeechService } from "@/features/speech/types";
import type { LiveStateResponse } from "@/features/translation/types";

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

  simulateServerMessage(payload: unknown) {
    const data = typeof payload === "string" ? payload : JSON.stringify(payload);
    this.onmessage?.({ data } as MessageEvent<string>);
  }
}

describe("useLiveTranslationSession", () => {
  const originalWebSocket = globalThis.WebSocket;
  let mockSocketInstance: MockWebSocket | null = null;

  let mockSpeechService: SpeechService;

  beforeEach(() => {
    (globalThis as unknown as { WebSocket: unknown }).WebSocket = class extends MockWebSocket {
      constructor(url: string) {
        super(url);
        // eslint-disable-next-line @typescript-eslint/no-this-alias
        mockSocketInstance = this;
      }
    };

    mockSpeechService = {
      speak: vi.fn().mockResolvedValue(true),
      stop: vi.fn(),
      reset: vi.fn(),
      isSupported: vi.fn().mockReturnValue(true),
      isSpeaking: vi.fn().mockReturnValue(false),
      onStateChange: vi.fn(() => () => {}),
    };
  });

  afterEach(() => {
    globalThis.WebSocket = originalWebSocket;
    mockSocketInstance = null;
  });

  const dummyVideoRef = { current: null };

  it("initializes in IDLE state when active is false", () => {
    const { result } = renderHook(() =>
      useLiveTranslationSession({
        videoRef: dummyVideoRef,
        active: false,
        speechService: mockSpeechService,
      }),
    );

    expect(result.current.presentationState).toBe("IDLE");
    expect(result.current.isConnected).toBe(false);
    expect(result.current.translationText).toBe("");
  });

  it("connects WebSocket and processes live_state messages when active is true", async () => {
    const { result } = renderHook(() =>
      useLiveTranslationSession({
        videoRef: dummyVideoRef,
        active: true,
        speechService: mockSpeechService,
      }),
    );

    // Wait for WebSocket onopen
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10));
    });

    expect(result.current.isConnected).toBe(true);

    const liveState: LiveStateResponse = {
      type: "live_state",
      seq: 1,
      session_id: "sess_456",
      session_state: "SIGN_ACTIVE",
      frame_index: 10,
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

    act(() => {
      mockSocketInstance?.simulateServerMessage(liveState);
    });

    expect(result.current.translationText).toBe("HELLO");
    expect(result.current.recentSigns).toEqual(["HELLO"]);
    expect(result.current.activePrediction?.label).toBe("HELLO");
    expect(result.current.serverProcessingMs).toBe(1.8);
    expect(mockSpeechService.speak).toHaveBeenCalledWith("HELLO");
  });

  it("resets session state and calls speechService.reset()", async () => {
    const { result } = renderHook(() =>
      useLiveTranslationSession({
        videoRef: dummyVideoRef,
        active: true,
        speechService: mockSpeechService,
      }),
    );

    await act(async () => {
      await new Promise((r) => setTimeout(r, 10));
    });

    act(() => {
      result.current.resetSession();
    });

    expect(result.current.translationText).toBe("");
    expect(result.current.recentSigns).toEqual([]);
    expect(mockSpeechService.reset).toHaveBeenCalled();

    // Verifies reset message sent over WebSocket
    const lastSent = JSON.parse(
      mockSocketInstance?.sentMessages[mockSocketInstance.sentMessages.length - 1] ?? "{}",
    );
    expect(lastSent.type).toBe("session_control");
    expect(lastSent.action).toBe("reset");
  });

  it("handles model unavailable WebSocket close code 1011 gracefully", async () => {
    const { result } = renderHook(() =>
      useLiveTranslationSession({
        videoRef: dummyVideoRef,
        active: true,
        speechService: mockSpeechService,
      }),
    );

    await act(async () => {
      await new Promise((r) => setTimeout(r, 10));
    });

    act(() => {
      mockSocketInstance?.close(1011, "model unavailable");
    });

    expect(result.current.isConnected).toBe(false);
    expect(result.current.presentationState).toBe("ERROR");
    expect(result.current.errorMessage).toContain("Translation model unavailable on server");
  });
});
