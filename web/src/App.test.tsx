import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { App } from "./App";

const EMOJI_REGEX =
  /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2300}-\u{23FF}\u{FE0F}]/u;

describe("Interactive Motion Lab Web App", () => {
  it("renders header, hero pointer kinematics stage, telemetry, detector strip, and license footer with zero emojis", () => {
    const { container } = render(<App />);

    expect(screen.getByText("human-kinematics")).toBeInTheDocument();
    expect(screen.getByText("Neuromotor Input Physics Lab")).toBeInTheDocument();
    expect(screen.getByText("Browser Simulation")).toBeInTheDocument();
    expect(screen.getByText("v1.0.0 · v1–v4 Core")).toBeInTheDocument();

    // Telemetry & velocity profile
    expect(screen.getByText("Velocity Profile v(t)")).toBeInTheDocument();
    expect(screen.getByText("Path Ratio")).toBeInTheDocument();
    expect(screen.getByText("Peak Time (t_peak)")).toBeInTheDocument();
    expect(screen.getByText("Peak Speed")).toBeInTheDocument();
    expect(screen.getByText("Lateral Bow")).toBeInTheDocument();
    expect(screen.getByText("Polling / Samples")).toBeInTheDocument();
    expect(screen.getByText("Fitts Index (ID)")).toBeInTheDocument();

    // 5 Detector readiness pills
    expect(screen.getByText("Asymmetric Bell")).toBeInTheDocument();
    expect(screen.getByText("2/3 Power Law")).toBeInTheDocument();
    expect(screen.getByText("Curvature Band")).toBeInTheDocument();
    expect(screen.getByText("Coalesced Sub-Samples")).toBeInTheDocument();
    expect(screen.getByText("Non-Linear Variance")).toBeInTheDocument();
    expect(screen.getByText("Human-Like")).toBeInTheDocument();

    // Footer license & restrained Pro contact
    expect(screen.getByText("PolyForm Noncommercial 1.0.0")).toBeInTheDocument();
    expect(screen.getByText("Contact for Pro access")).toBeInTheDocument();

    // Strict zero-emoji policy check
    expect(EMOJI_REGEX.test(container.textContent ?? "")).toBe(false);
  });

  it("switches models, updates polling rates, and activates the Fitts 8-Target Ring", async () => {
    const user = userEvent.setup();
    render(<App />);

    // Switch to Linear Robot -> detector verdict flips to Synthetic Flag
    await user.click(screen.getByRole("button", { name: "Linear Robot" }));
    expect(screen.getByText("Synthetic Flag")).toBeInTheDocument();

    // Switch back to Sigma-Lognormal (Human v4) -> Human-Like
    await user.click(
      screen.getByRole("button", { name: "Sigma-Lognormal (Human v4)" })
    );
    expect(screen.getByText("Human-Like")).toBeInTheDocument();

    // Toggle 1,000 Hz polling rate
    const hz1000 = screen.getByRole("button", { name: "1,000 Hz" });
    await user.click(hz1000);
    expect(hz1000).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/1,000 Hz ·/)).toBeInTheDocument();

    // Toggle 4x Landing Zoom off and back on
    const zoomBtn = screen.getByRole("button", { name: "4x Zoom" });
    expect(zoomBtn).toHaveAttribute("aria-pressed", "true");
    await user.click(zoomBtn);
    expect(zoomBtn).toHaveAttribute("aria-pressed", "false");

    // Start Fitts 8-Target Ring demo
    await user.click(
      screen.getByRole("button", { name: "Fitts 8-Target Ring" })
    );
    expect(screen.getByText(/Fitts ISO 9241-9 Ring/)).toBeInTheDocument();
  });

  it("navigates to Keystroke Dynamics Lab and renders interactive typing & rollover telemetry", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Keystroke Dynamics" }));

    const input = screen.getByLabelText("Target Phrase") as HTMLInputElement;
    expect(input.value).toBe("Neuromotor kinematics outperform naive scripting.");
    expect(
      screen.getByRole("button", { name: "Simulate Human Typing" })
    ).toBeInTheDocument();
    expect(
      screen.getByText("Keystroke Dwell & N-Key Rollover Gantt Strip")
    ).toBeInTheDocument();
    expect(screen.getByText("Effective WPM")).toBeInTheDocument();
    expect(screen.getByText("IKI CV")).toBeInTheDocument();
    expect(screen.getByText("Rollover %")).toBeInTheDocument();
    expect(screen.getByText("Typo Rate")).toBeInTheDocument();
  });

  it("navigates to Adversarial Benchmark and renders 30-reach comparison table and Fitts scatter plot", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(
      screen.getByRole("tab", { name: "Adversarial Benchmark" })
    );

    expect(
      screen.getByText("Adversarial Benchmark & Population Non-Linkability")
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Side-by-Side Kinematic Model Evaluation \(30 Reaches/)
    ).toBeInTheDocument();
    expect(
      screen.getByText("Fitts's Law Linearity (ID vs MT)")
    ).toBeInTheDocument();
    expect(screen.getByText("Human-Like")).toBeInTheDocument();
    expect(screen.getByText("Synthetic Flag")).toBeInTheDocument();
  });
});
