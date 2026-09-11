import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { App } from "@/app/App";

describe("App", () => {
  it("renders the ASL Translator heading", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "ASL Translator" })).toBeTruthy();
  });

  it("renders the Stage 2 status badge", () => {
    render(<App />);
    expect(screen.getByText("Stage 2 - Computer Vision")).toBeTruthy();
  });

  it("renders the camera start control before the camera is active", () => {
    render(<App />);
    expect(screen.getByRole("button", { name: "Start camera" })).toBeTruthy();
  });
});
