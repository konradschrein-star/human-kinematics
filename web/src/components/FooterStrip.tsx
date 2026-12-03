import { ArrowUpRight, ShieldCheck } from "lucide-react";

export function FooterStrip() {
  return (
    <footer
      id="commercial-footer"
      className="mt-auto border-t border-zinc-800 bg-zinc-950"
    >
      <div className="mx-auto flex max-w-[1440px] flex-col items-start justify-between gap-2 px-4 py-3 text-xs sm:flex-row sm:items-center">
        <div className="flex items-center gap-2 text-zinc-400">
          <ShieldCheck className="size-3.5 shrink-0 text-zinc-500" strokeWidth={1.75} />
          <span className="font-mono text-[11px] text-zinc-300">
            PolyForm Noncommercial 1.0.0
          </span>
          <span className="text-zinc-600">·</span>
          <span className="text-[11px] text-zinc-500">
            Core v1–v4 Simulation Engine
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-400">
          <span>
            Need closed-loop production biomechanics, custom model calibration,
            or commercial licensing?
          </span>
          <a
            href="mailto:licensing@human-kinematics.org?subject=human-kinematics%20Pro%20Licensing"
            className="inline-flex items-center gap-1 font-medium text-indigo-400 transition-colors hover:text-indigo-300"
          >
            <span>Contact for Pro access</span>
            <ArrowUpRight className="size-3.5" strokeWidth={1.75} />
          </a>
        </div>
      </div>
    </footer>
  );
}
