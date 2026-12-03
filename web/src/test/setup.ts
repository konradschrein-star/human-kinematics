import "@testing-library/jest-dom";

// Polyfill requestAnimationFrame / cancelAnimationFrame cleanly for jsdom tests
if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "undefined") {
  window.requestAnimationFrame = (cb: FrameRequestCallback): number =>
    window.setTimeout(() => cb(performance.now()), 16);
  window.cancelAnimationFrame = (id: number): void => {
    window.clearTimeout(id);
  };
}
