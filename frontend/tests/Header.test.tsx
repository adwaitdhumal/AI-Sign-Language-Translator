import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { Header } from "@/shared/components/Header";

describe("Header", () => {
  it("renders branding and Live Studio badge", () => {
    render(
      <Header
        isConnected={false}
        isVoiceMuted={false}
        onToggleVoice={vi.fn()}
        onReset={vi.fn()}
      />,
    );

    expect(screen.getByRole("heading", { name: "ASL Translator" })).toBeTruthy();
    expect(screen.getByText("Live Studio")).toBeTruthy();
  });

  it("renders connection status appropriately", () => {
    const { rerender } = render(
      <Header
        isConnected={true}
        isVoiceMuted={false}
        onToggleVoice={vi.fn()}
        onReset={vi.fn()}
      />,
    );
    expect(screen.getByText("Connected")).toBeTruthy();

    rerender(
      <Header
        isConnected={false}
        isVoiceMuted={false}
        onToggleVoice={vi.fn()}
        onReset={vi.fn()}
      />,
    );
    expect(screen.getByText("Disconnected")).toBeTruthy();
  });

  it("triggers onToggleVoice when voice button is clicked", () => {
    const handleToggle = vi.fn();
    render(
      <Header
        isConnected={true}
        isVoiceMuted={false}
        onToggleVoice={handleToggle}
        onReset={vi.fn()}
      />,
    );

    const voiceButton = screen.getByRole("button", { name: "Mute speech audio" });
    fireEvent.click(voiceButton);
    expect(handleToggle).toHaveBeenCalledTimes(1);
  });

  it("triggers onReset when reset button is clicked", () => {
    const handleReset = vi.fn();
    render(
      <Header
        isConnected={true}
        isVoiceMuted={false}
        onToggleVoice={vi.fn()}
        onReset={handleReset}
      />,
    );

    const resetButton = screen.getByRole("button", { name: "Reset translation session" });
    fireEvent.click(resetButton);
    expect(handleReset).toHaveBeenCalledTimes(1);
  });
});
