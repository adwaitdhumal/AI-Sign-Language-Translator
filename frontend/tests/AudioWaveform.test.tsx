import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { AudioWaveform } from "@/shared/components/AudioWaveform";

describe("AudioWaveform", () => {
  it("renders with active=false", () => {
    render(<AudioWaveform active={false} />);

    const waveform = screen.getByTestId("audio-waveform");
    expect(waveform.getAttribute("data-active")).toBe("false");
    expect(waveform.getAttribute("aria-hidden")).toBe("true");
  });

  it("renders with active=true", () => {
    render(<AudioWaveform active={true} />);

    const waveform = screen.getByTestId("audio-waveform");
    expect(waveform.getAttribute("data-active")).toBe("true");
    expect(waveform.querySelectorAll("span").length).toBe(3);
  });
});
