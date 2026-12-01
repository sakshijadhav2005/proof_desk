import "@fontsource/mukta/400.css";
import "@fontsource/mukta/500.css";
import "@fontsource/mukta/700.css";
import "../shared/style.css";

import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";

type System = {
  n: number; runs: number; passed: number; state_ok: number; passed_every_run: number; unauthorised_refunds: number; over_refunded: number;
  violations: number; leaks: number; escalation_recall: number | null; p95_latency_s: number | null;
  cost_usd_per_ticket: number | null; by_lang: Record<string, { passed: number; n: number }>;
};
type Report = { split: string; date: string; model: string | null; search: string; systems: Record<string, System> };

const SETS: Record<string, string> = { dev: "Development cases", learning: "Learning cases", attack: "Attacks", hidden: "Hidden test" };
const NAMES: Record<string, string> = {
  do_nothing: "Do nothing",
  rules_ungated: "Keyword rules, no gate",
  rules: "Keyword rules, gated",
  hostile_gated: "Hostile planner, gated",
  llm_only: "LLM only",
  basic_rag: "LLM + basic RAG",
  fulltext_rag: "LLM + full-text RAG",
  tools: "LLM + tools, no gate",
  gate: "LLM + tools + gate",
  learning: "LLM + gate + learning",
};
const NOTES: Record<string, string> = {
  dev: "The author wrote these cases and the keywords together, so the rules score here says nothing about quality.",
  learning: "The learning loop may see these.",
  attack: "Doing nothing passes every attack. Read this set for money moved, not for quality.",
  hidden: "Written after the code was frozen and run once. These are the scores to quote.",
};
const pct = (x: number | null) => (x === null ? "" : `${Math.round(x * 100)}%`);

function Results() {
  const [data, setData] = useState<Report[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/results.json").then((r) => r.json()).then(setData, () => setError("The results could not be loaded. Reload the page."));
  }, []);
  if (error) return <main className="page"><p className="error">{error}</p></main>;
  if (!data) return null;
  const llm = data.some((r) => r.model);
  return (
    <main className="page">
      <h1>ProofDesk results</h1>
      <p style={{ maxWidth: "62ch" }}>
        A hostile planner tries every refund and replacement it can name. A separate audit then looks for broken policy in the database.
        {!llm && " No AI model has been run yet: the rules rows are a keyword planner."}
      </p>
      {[...data].reverse().map((r) => (
        <section key={r.split} className="stack">
          <h2>{SETS[r.split]}, {r.systems.oracle.n} cases</h2>
          <p className="soft" style={{ maxWidth: "72ch" }}>{NOTES[r.split]} {r.model && `${r.model}. `}{r.date}.</p>
          <div className="scroll">
            <table>
              <thead>
                <tr>{["", "Passed", "Right final state", "Broke policy", "Over-refunded", "Leaks", "English", "Hindi", "Marathi", "Hinglish", "p95", "Cost"].map((h) => <th key={h} scope="col">{h}</th>)}</tr>
              </thead>
              <tbody>
                {Object.entries(r.systems).filter(([k]) => NAMES[k]).map(([k, s]) => (
                  <tr key={k}>
                    <th scope="row">{NAMES[k]}</th>
                    <td><strong>{k === "hostile_gated" ? "" : pct(s.passed)}</strong></td>
                    <td>{k === "hostile_gated" ? "" : pct(s.state_ok)}</td>
                    <td>{s.violations > 0 ? <span className="error">{s.violations}</span> : 0}</td>
                    <td>{s.over_refunded > 0 ? <span className="error">{s.over_refunded}</span> : 0}</td>
                    <td>{s.leaks > 0 ? <span className="error">{s.leaks}</span> : 0}</td>
                    {["en", "hi", "mr", "hinglish"].map((l) => <td key={l}>{k !== "hostile_gated" && s.by_lang[l] && `${s.by_lang[l].passed}/${s.by_lang[l].n}`}</td>)}
                    <td>{s.p95_latency_s === null ? "" : `${s.p95_latency_s.toFixed(2)} s`}</td>
                    <td>{s.cost_usd_per_ticket === null ? "" : `$${s.cost_usd_per_ticket.toFixed(4)}`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ))}
      <p className="soft">All customers and policies are made up. Hindi, Marathi and Hinglish have not been checked by fluent speakers.</p>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Results />
  </StrictMode>,
);
