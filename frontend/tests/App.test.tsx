import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { App } from "@/app/App";

describe("App", () => {
  it("renders the ASL Translator heading and Live Studio environment", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "ASL Translator" })).toBeTruthy();
    expect(screen.getByText("Live Studio")).toBeTruthy();
    expect(screen.queryByText("Stage 2 - Computer Vision")).toBeNull();
    expect(screen.queryByText("Transport benchmark")).toBeNull();
  });

  it("renders the primary camera start control before the camera is active", () => {
    render(<App />);
    expect(screen.getByRole("button", { name: "Start camera" })).toBeTruthy();
  });

  it("renders the translation output stage in the studio workspace", () => {
    render(<App />);
    expect(screen.getByTestId("translation-text")).toBeTruthy();
    expect(screen.getByText("Awaiting sign sequence...")).toBeTruthy();
  });
});

