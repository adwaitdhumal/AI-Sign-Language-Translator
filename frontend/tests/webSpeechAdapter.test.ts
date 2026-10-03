import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { WebSpeechAdapter } from "@/features/speech/webSpeechAdapter";

interface MockUtterance {
  text: string;
  lang: string;
  rate: number;
  pitch: number;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
}

describe("WebSpeechAdapter", () => {
  const originalSpeechSynthesis = window.speechSynthesis;
  const originalUtterance = window.SpeechSynthesisUtterance;

  let mockSpeechSynthesis: {
    speak: ReturnType<typeof vi.fn>;
    cancel: ReturnType<typeof vi.fn>;
    pause: ReturnType<typeof vi.fn>;
    resume: ReturnType<typeof vi.fn>;
  };

  let mockUtteranceInstance: MockUtterance | null = null;

  beforeEach(() => {
    mockSpeechSynthesis = {
      speak: vi.fn((utterance) => {
        mockUtteranceInstance = utterance;
      }),
      cancel: vi.fn(),
      pause: vi.fn(),
      resume: vi.fn(),
    };

    class MockSpeechSynthesisUtterance {
      text: string;
      lang = "";
      rate = 1;
      pitch = 1;
      onstart: (() => void) | null = null;
      onend: (() => void) | null = null;
      onerror: (() => void) | null = null;

      constructor(text: string) {
        this.text = text;
      }
    }

    Object.defineProperty(window, "speechSynthesis", {
      value: mockSpeechSynthesis,
      configurable: true,
      writable: true,
    });

    Object.defineProperty(window, "SpeechSynthesisUtterance", {
      value: MockSpeechSynthesisUtterance,
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    Object.defineProperty(window, "speechSynthesis", {
      value: originalSpeechSynthesis,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(window, "SpeechSynthesisUtterance", {
      value: originalUtterance,
      configurable: true,
      writable: true,
    });
  });

  it("detects supported browser speech environment", () => {
    const adapter = new WebSpeechAdapter();
    expect(adapter.isSupported()).toBe(true);
  });

  it("handles unsupported speech environment gracefully", async () => {
    Object.defineProperty(window, "speechSynthesis", {
      value: undefined,
      configurable: true,
      writable: true,
    });

    const adapter = new WebSpeechAdapter();
    expect(adapter.isSupported()).toBe(false);

    const result = await adapter.speak("HELLO");
    expect(result).toBe(false);
    expect(adapter.isSpeaking()).toBe(false);
  });

  it("vocalizes non-empty text and cancels ongoing speech", async () => {
    const adapter = new WebSpeechAdapter();
    const result = await adapter.speak("HELLO WORLD");

    expect(result).toBe(true);
    expect(mockSpeechSynthesis.cancel).toHaveBeenCalled();
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(1);
    expect(mockUtteranceInstance!.text).toBe("HELLO WORLD");
    expect(mockUtteranceInstance!.lang).toBe("en-US");
  });

  it("prevents duplicate speech for consecutive identical translations", async () => {
    const adapter = new WebSpeechAdapter();

    const first = await adapter.speak("HELLO");
    expect(first).toBe(true);
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(1);

    // Identical text should be skipped to prevent continuous repetition
    const second = await adapter.speak("HELLO");
    expect(second).toBe(false);
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(1);

    // Case-insensitive duplicate check
    const third = await adapter.speak("hello");
    expect(third).toBe(false);
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(1);

    // New text should be vocalized
    const fourth = await adapter.speak("HELLO THERE");
    expect(fourth).toBe(true);
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(2);
  });

  it("allows repeating identical text after reset", async () => {
    const adapter = new WebSpeechAdapter();

    await adapter.speak("GOODBYE");
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(1);

    adapter.reset();
    expect(mockSpeechSynthesis.cancel).toHaveBeenCalled();

    // After reset, previous text memory is cleared
    const repeated = await adapter.speak("GOODBYE");
    expect(repeated).toBe(true);
    expect(mockSpeechSynthesis.speak).toHaveBeenCalledTimes(2);
  });

  it("notifies state listeners when speaking starts and ends", async () => {
    const adapter = new WebSpeechAdapter();
    const states: boolean[] = [];

    const unsubscribe = adapter.onStateChange((isSpeaking) => {
      states.push(isSpeaking);
    });

    await adapter.speak("TEST SPEECH");
    expect(adapter.isSpeaking()).toBe(false);

    // Trigger onstart
    mockUtteranceInstance!.onstart?.();
    expect(adapter.isSpeaking()).toBe(true);

    // Trigger onend
    mockUtteranceInstance!.onend?.();
    expect(adapter.isSpeaking()).toBe(false);

    expect(states).toEqual([true, false]);

    unsubscribe();
  });

  it("handles speech failure error callback gracefully", async () => {
    const adapter = new WebSpeechAdapter();
    await adapter.speak("FAILING SPEECH");

    mockUtteranceInstance!.onstart?.();
    expect(adapter.isSpeaking()).toBe(true);

    mockUtteranceInstance!.onerror?.();
    expect(adapter.isSpeaking()).toBe(false);
  });

  it("stops speech and resets speaking state", async () => {
    const adapter = new WebSpeechAdapter();
    await adapter.speak("STOPPING SPEECH");

    mockUtteranceInstance!.onstart?.();
    expect(adapter.isSpeaking()).toBe(true);

    adapter.stop();
    expect(mockSpeechSynthesis.cancel).toHaveBeenCalled();
    expect(adapter.isSpeaking()).toBe(false);
  });
});
