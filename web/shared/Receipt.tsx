import type { Receipt } from "./api";
import { rupees, words } from "./api";

const STAMP: Record<string, [string, string]> = {
  done: ["Done", "ok"],
  processing: ["Processing", "wait"],
  repeat: ["Already done", "wait"],
  approval: ["With staff", "wait"],
  denied: ["Not allowed", "no"],
  need_evidence: ["Photo needed", "wait"],
  escalated: ["With a person", "wait"],
};

const ACTION: Record<string, string> = {
  refund: "Refund",
  replacement: "Replacement",
  investigation: "Investigation",
  escalate: "Handover",
};

const REASON: Record<string, string> = {
  eligible: "Meets the policy",
  above_limit: "Above the automatic limit",
  risk_flag: "Account needs a staff check",
  stock_check: "Staff check the stock",
  staff_approved: "Approved by staff",
  staff_rejected: "Declined by staff",
  photo_required: "A photo is required",
  window_closed: "Past the time limit",
  already_refunded: "Refunded earlier",
  approval_pending: "Already waiting for staff",
  not_found: "Not on this account",
  under_investigation: "Investigation is open",
  payment_not_captured: "No payment was received",
  handed_over: "A colleague will reply",
  opened: "Investigation opened",
};

/** The slip under a reply. Every value comes from the server's records, none from the LLM. */
export function ReceiptSlip({ r }: { r: Receipt }) {
  const [stamp, tone] = STAMP[r.outcome] ?? [words(r.outcome), "wait"];
  const rows: [string, string | null][] = [
    ["Order", r.order_ref],
    ["Payment", r.payment_ref],
    ["Reference", r.ref],
    ["Why", r.reasons.map((x) => REASON[x] ?? words(x)).join(", ") || null],
    ["Policy", r.clauses.join(", ") || null],
  ];
  return (
    <section className="slip" aria-label={`${ACTION[r.action] ?? r.action}: ${stamp}`}>
      <div className="slip-head">
        <strong>{ACTION[r.action] ?? words(r.action)}</strong>
        {r.amount_paise !== null && <span className="slip-amount">{rupees(r.amount_paise)}</span>}
      </div>
      <dl>
        {rows.map(
          ([k, v]) =>
            v && (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ),
        )}
      </dl>
      <span className={`stamp stamp-${tone}`}>{stamp}</span>
    </section>
  );
}
