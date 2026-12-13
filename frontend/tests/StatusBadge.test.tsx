import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { StatusBadge } from "@/shared/components/StatusBadge";
import type { LivePresentationState } from "@/features/translation/types";

describe("StatusBadge", () => {
  const states: LivePresentationState[] = [
    "IDLE",
    "CAMERA_ACTIVE",
    "HAND_DETECTED",
    "ANALYZING",
    "SIGN_RECOGNIZED",
    "TRANSLATION_UPDATED",
    "SPEAKING",
    "ERROR",
  ];

  it.each(states)("renders correct label and status for state %s", (state) => {
    render(<StatusBadge state={state} />);

    const badge = screen.getByTestId("presentation-state-badge");
    expect(badge.textContent).toBe(state);
    expect(badge.getAttribute("data-state")).toBe(state);
    expect(badge.getAttribute("role")).toBe("status");
    expect(badge.getAttribute("aria-label")).toBe(`System status: ${state}`);
  });
});
