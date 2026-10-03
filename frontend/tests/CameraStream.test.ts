import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useCameraStream } from "@/features/camera/useCameraStream";

describe("useCameraStream", () => {
  const originalMediaDevices = navigator.mediaDevices;

  let mockGetUserMedia: ReturnType<typeof vi.fn>;
  let mockTracks: Array<{ stop: ReturnType<typeof vi.fn> }>;

  beforeEach(() => {
    mockTracks = [{ stop: vi.fn() }, { stop: vi.fn() }];
    mockGetUserMedia = vi.fn().mockResolvedValue({
      getTracks: () => mockTracks,
    });

    Object.defineProperty(navigator, "mediaDevices", {
      value: {
        getUserMedia: mockGetUserMedia,
      },
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      value: originalMediaDevices,
      configurable: true,
      writable: true,
    });
  });

  it("initializes in idle state", () => {
    const { result } = renderHook(() => useCameraStream());
    expect(result.current.state).toBe("idle");
    expect(result.current.errorMessage).toBeNull();
  });

  it("handles camera permission denied with user-readable error", async () => {
    const error = new DOMException("Permission denied", "NotAllowedError");
    mockGetUserMedia.mockRejectedValue(error);

    const { result } = renderHook(() => useCameraStream());

    await act(async () => {
      await result.current.start();
    });

    expect(result.current.state).toBe("error");
    expect(result.current.errorMessage).toBe("Camera permission was denied.");
  });

  it("handles no camera device found with user-readable error", async () => {
    const error = new DOMException("Requested device not found", "NotFoundError");
    mockGetUserMedia.mockRejectedValue(error);

    const { result } = renderHook(() => useCameraStream());

    await act(async () => {
      await result.current.start();
    });

    expect(result.current.state).toBe("error");
    expect(result.current.errorMessage).toBe("No camera device was found.");
  });

  it("handles camera in use by another app with user-readable error", async () => {
    const error = new DOMException("Could not start video source", "NotReadableError");
    mockGetUserMedia.mockRejectedValue(error);

    const { result } = renderHook(() => useCameraStream());

    await act(async () => {
      await result.current.start();
    });

    expect(result.current.state).toBe("error");
    expect(result.current.errorMessage).toBe("The camera is already in use by another application.");
  });

  it("handles unsupported browser camera gracefully", async () => {
    Object.defineProperty(navigator, "mediaDevices", {
      value: undefined,
      configurable: true,
      writable: true,
    });

    const { result } = renderHook(() => useCameraStream());

    await act(async () => {
      await result.current.start();
    });

    expect(result.current.state).toBe("error");
    expect(result.current.errorMessage).toBe("Camera access is not supported in this browser.");
  });

  it("releases tracks cleanly on stop", async () => {
    const { result } = renderHook(() => useCameraStream());

    await act(async () => {
      await result.current.start();
    });

    act(() => {
      result.current.stop();
    });

    expect(result.current.state).toBe("idle");
    mockTracks.forEach((track) => {
      expect(track.stop).toHaveBeenCalled();
    });
  });
});
