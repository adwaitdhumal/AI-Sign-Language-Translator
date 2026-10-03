import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { TranslationDisplay } from "@/features/translation/TranslationDisplay";

describe("TranslationDisplay", () => {
  it("renders state badge and awaiting placeholder in idle state", () => {
    render(
      <TranslationDisplay
        state="IDLE"
        translationText=""
        isPartial={false}
        validationState="UNVALIDATED"
        recentSigns={[]}
        activePrediction={null}
        serverProcessingMs={null}
        isSpeaking={false}
        errorMessage={null}
        onReset={vi.fn()}
      />,
    );

    const badge = screen.getByTestId("presentation-state-badge");
    expect(badge.textContent).toBe("IDLE");
    expect(screen.getByText("Awaiting sign sequence...")).toBeTruthy();
  });

  it("renders translated text, state badge, and token badges", () => {
    render(
      <TranslationDisplay
        state="TRANSLATION_UPDATED"
        translationText="HELLO WORLD"
        isPartial={false}
        validationState="VALIDATED"
        recentSigns={["HELLO", "WORLD"]}
        activePrediction={{
          label: "WORLD",
          confidence: 0.94,
          is_confident: true,
          top_probabilities: { WORLD: 0.94 },
        }}
        serverProcessingMs={2.4}
        isSpeaking={false}
        errorMessage={null}
        onReset={vi.fn()}
      />,
    );

    expect(screen.getByTestId("translation-text").textContent).toBe("HELLO WORLD");
    expect(screen.getByTestId("presentation-state-badge").textContent).toBe("TRANSLATION_UPDATED");
    expect(screen.getByText("HELLO")).toBeTruthy();
    expect(screen.getAllByText("WORLD").length).toBe(2);
    expect(screen.getByText("2.4 ms")).toBeTruthy();
    expect(screen.getByText("(94%)")).toBeTruthy();
  });

  it("renders speaking indicator when isSpeaking is true", () => {
    render(
      <TranslationDisplay
        state="SPEAKING"
        translationText="HELLO"
        isPartial={false}
        validationState="VALIDATED"
        recentSigns={["HELLO"]}
        activePrediction={null}
        serverProcessingMs={1.5}
        isSpeaking={true}
        errorMessage={null}
        onReset={vi.fn()}
      />,
    );

    expect(screen.getByTestId("speaking-indicator")).toBeTruthy();
    expect(screen.getByText("Speaking")).toBeTruthy();
  });

  it("renders error alert when errorMessage is present", () => {
    render(
      <TranslationDisplay
        state="ERROR"
        translationText=""
        isPartial={false}
        validationState="UNVALIDATED"
        recentSigns={[]}
        activePrediction={null}
        serverProcessingMs={null}
        isSpeaking={false}
        errorMessage="Camera permission was denied."
        onReset={vi.fn()}
      />,
    );

    expect(screen.getByRole("alert").textContent).toBe("Camera permission was denied.");
    expect(screen.getByTestId("presentation-state-badge").textContent).toBe("ERROR");
  });

  it("fires onReset when Reset Session button is clicked", () => {
    const handleReset = vi.fn();
    render(
      <TranslationDisplay
        state="IDLE"
        translationText="SAMPLE"
        isPartial={false}
        validationState="VALIDATED"
        recentSigns={[]}
        activePrediction={null}
        serverProcessingMs={null}
        isSpeaking={false}
        errorMessage={null}
        onReset={handleReset}
      />,
    );

    const resetButton = screen.getByRole("button", { name: "Reset Session" });
    fireEvent.click(resetButton);
    expect(handleReset).toHaveBeenCalledTimes(1);
  });
});
