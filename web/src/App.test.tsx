import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it } from "vitest";
import { App } from "./App";

const EMOJI_REGEX =
  /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2300}-\u{23FF}\u{FE0F}]/u;

afterEach(() => {
  window.history.replaceState({}, "", "/");
});

describe("Interactive Motion Lab Web App", () => {
  it("renders header, hero pointer kinematics stage, telemetry, detector strip, and license footer with zero emojis", () => {
    const { container } = render(<App />);

    expect(screen.getByText("human-kinematics")).toBeInTheDocument();
    expect(screen.getByText("Neuromotor Input Physics Lab")).toBeInTheDocument();
    expect(screen.getByText("Browser Simulation")).toBeInTheDocument();
    expect(screen.getByText("v1.0.0 · v1–v4 Core")).toBeInTheDocument();

    // Docs link points cleanly to Methodology documentation (not commercial footer)
    const docsLink = screen.getByRole("link", { name: /Docs/i });
    expect(docsLink.getAttribute("href")).toContain("METHODOLOGY.md");
    expect(docsLink.getAttribute("href")).not.toBe("#commercial-footer");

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

  it("toggles Speed Heat Trail segmented color path and calibrated speed-scale legend", async () => {
    const user = userEvent.setup();
    render(<App />);

    // Default enabled: segmented velocity heat trail & legend visible
    const speedHeatBtn = screen.getByRole("button", { name: "Speed Heat" });
    expect(speedHeatBtn).toHaveAttribute("aria-pressed", "true");
    const trail = screen.getByTestId("speed-heat-trail");
    expect(trail.querySelectorAll("line").length).toBeGreaterThan(15);
    const legend = screen.getByTestId("speed-heat-legend");
    expect(legend).toHaveTextContent(/px\/s/);

    // Toggle Speed Heat off -> segmented trail and legend disappear
    await user.click(speedHeatBtn);
    expect(speedHeatBtn).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByTestId("speed-heat-trail")).not.toBeInTheDocument();
    expect(screen.queryByTestId("speed-heat-legend")).not.toBeInTheDocument();

    // Switch to single-model view and toggle back on
    await user.click(
      screen.getByRole("button", { name: "Sigma-Lognormal (Human v4)" })
    );
    await user.click(speedHeatBtn);
    expect(speedHeatBtn).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByTestId("speed-heat-trail").querySelectorAll("line").length
    ).toBeGreaterThan(15);
  });

  it("navigates to Tab 4 (Your Mouse vs. v4), loads Sample Human Hand, and displays 4-way side-by-side scores", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Your Mouse vs. v4" }));
    expect(
      screen.getByText("Your Mouse vs. Sigma-Lognormal v4")
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Load Sample Human Hand" })
    ).toBeInTheDocument();

    // Load deterministic realistic human hand capture
    await user.click(
      screen.getByRole("button", { name: "Load Sample Human Hand" })
    );

    const scoreboard = screen.getByTestId("capture-scoreboard");
    expect(within(scoreboard).getByText("Your Hand")).toBeInTheDocument();
    expect(within(scoreboard).getByText("Sigma-Lognormal v4")).toBeInTheDocument();
    expect(within(scoreboard).getByText("WindMouse")).toBeInTheDocument();
    expect(within(scoreboard).getByText("Linear Robot")).toBeInTheDocument();

    expect(
      screen.getByTestId("capture-speed-heat-trail").querySelectorAll("line")
        .length
    ).toBeGreaterThan(15);
    expect(screen.getByTestId("capture-speed-heat-legend")).toHaveTextContent(
      /px\/s/
    );
    expect(
      screen.getByText(
        "Side-by-Side Biomechanical Verification (Same Start & Target Coordinates)"
      )
    ).toBeInTheDocument();
  });

  it("navigates to Tab 5 (Build Your Engine), tests presets, live detector verdict flipping, and Python/TS code generation", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Build Your Engine" }));

    expect(screen.getByText("Parametric Physics Controls")).toBeInTheDocument();
    expect(screen.getByLabelText("Lognormal Skew (sigma)")).toBeInTheDocument();
    expect(
      screen.getByLabelText("Peak Timing Bias (mu / asymmetry)")
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Lateral Bow (%)")).toBeInTheDocument();
    expect(
      screen.getByLabelText("Curvature Braking (2/3 Power Law)")
    ).toBeInTheDocument();
    expect(
      screen.getByLabelText("Meyer Overshoot / Corrective Rate")
    ).toBeInTheDocument();
    expect(
      screen.getByLabelText("8–12 Hz Tremor Amplitude (px)")
    ).toBeInTheDocument();

    // Default Balanced Human v4 preset passes 5/5 Human-Like
    expect(screen.getByTestId("sandbox-verdict-badge")).toHaveTextContent(
      "5/5"
    );
    expect(screen.getByTestId("sandbox-verdict-badge")).toHaveTextContent(
      "Human-Like"
    );

    // Clicking Naive Linear flips verdict to Synthetic Flag
    await user.click(screen.getByRole("button", { name: "Naive Linear" }));
    expect(screen.getByTestId("sandbox-verdict-badge")).toHaveTextContent(
      "Synthetic Flag"
    );
    expect(screen.getByTestId("sandbox-generated-code")).toHaveTextContent(
      "polling_rate_hz: int = 60"
    );

    // Switch back to High-Precision Artist and adjust slider -> code reflects change
    await user.click(
      screen.getByRole("button", { name: "High-Precision Artist" })
    );
    expect(screen.getByTestId("sandbox-verdict-badge")).toHaveTextContent(
      "Human-Like"
    );

    const bowSlider = screen.getByLabelText("Lateral Bow (%)");
    fireEvent.change(bowSlider, { target: { value: "9.6" } });
    expect(screen.getByTestId("sandbox-generated-code")).toHaveTextContent(
      "lateral_bow_pct: float = 9.6"
    );

    // Switch generated code language to TypeScript
    await user.click(screen.getByRole("button", { name: "TypeScript" }));
    expect(screen.getByTestId("sandbox-generated-code")).toHaveTextContent(
      "export function generateCustomReach"
    );
    expect(screen.getByTestId("sandbox-generated-code")).toHaveTextContent(
      "lateralBowPct: 9.6"
    );
  });

  it("supports ?embed=1 query param by hiding footer and docs chrome while keeping all 5 tabs interactive", () => {
    window.history.replaceState({}, "", "/?embed=1");
    render(<App />);

    expect(
      screen.queryByText("PolyForm Noncommercial 1.0.0")
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Docs")).not.toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(5);
  });

  it("enforces strict zero-emoji DOM output across all 5 tabs", async () => {
    const user = userEvent.setup();
    const { container } = render(<App />);

    const tabNames = [
      "Pointer Kinematics",
      "Keystroke Dynamics",
      "Adversarial Benchmark",
      "Your Mouse vs. v4",
      "Build Your Engine",
    ];

    for (const tabName of tabNames) {
      await user.click(screen.getByRole("tab", { name: tabName }));
      if (tabName === "Your Mouse vs. v4") {
        await user.click(
          screen.getByRole("button", { name: "Load Sample Human Hand" })
        );
      }
      expect(
        EMOJI_REGEX.test(container.textContent ?? ""),
        `Unexpected emoji found in tab: ${tabName}`
      ).toBe(false);
    }
  });
});
