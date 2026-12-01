import "@fontsource/mukta/400.css";
import "@fontsource/mukta/500.css";
import "@fontsource/mukta/700.css";
import "../shared/style.css";

import { FormEvent, ReactNode, StrictMode, useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";

import { ReceiptSlip } from "../shared/Receipt";
import { api, ApiError, Message, message, rupees, words } from "../shared/api";

type Approval = {
  id: number; action: string; amount_paise: number | null; reason: string; order_ref: string; order_status: string;
  total_paise: number; customer: string; risk_flag: boolean; why: string[] | null; conversation_id: number | null;
};
type Ticket = { id: number; kind: string; summary: string; conversation_id: number | null; order_ref: string | null; customer: string };
type Queue = {
  staff: string; approvals: Approval[]; tickets: Ticket[]; pickups: { id: number; order_ref: string }[];
  pending_refunds: number; gateway: string; planner: string; search: string; spent_today_usd: number;
};
type Row = { id: number; handed_over: boolean; customer: string; language: string; last: string; n: number };
type Trace = { id: number; planner: string; steps: ({ node: string } & Record<string, unknown>)[]; cost_usd: number | null; seconds: number; error: string | null };
type Conversation = { id: number; handed_over: boolean; customer: string; language: string; risk_flag: boolean; messages: Message[]; traces: Trace[]; photos: number[] };
type Verdict = { ok: boolean; reasons: string[]; old_passed: number; new_passed: number; cases: number; search_old: number; search_new: number; search_n: number };
type Fix = { id: number; correction_id: number; target: string; payload: { text?: string; add?: Record<string, string> }; status: string; verdict: Verdict | null; release_id: number | null; approved_by: string | null };
type Correction = { id: number; cause: string; corrected: string; case_id: string; reply: string; spec: { q?: string; gold?: string; case?: { message: string } } | null };

const REASON: Record<string, string> = { above_limit: "Above the automatic limit", risk_flag: "Account is flagged for review", stock_check: "Check the item is out of stock" };

function Login({ done }: { done: () => void }) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    api("/staff/login", { name, password }).then(done, (err) => setError(message(err)));
  };
  return (
    <main className="login">
      <div className="login-cover">
        <h1>Decide what the rules leave to people.</h1>
        <p>Approve requests, take over chats, and fix what the agent gets wrong.</p>
      </div>
      <form className="stack" onSubmit={submit}>
        <h2>Staff sign in</h2>
        <label>Your name<input required minLength={2} autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} /></label>
        <label>Password<input required type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} /></label>
        {error && <p className="error" role="alert">{error}</p>}
        <div><button className="primary">Sign in</button></div>
      </form>
    </main>
  );
}

function Table({ head, children }: { head: string[]; children: ReactNode }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

function QueuePage({ q, act, open }: { q: Queue; act: (p: Promise<unknown>) => void; open: (id: number) => void }) {
  return (
    <div className="page">
      <section className="stack">
        <h2>Waiting for approval</h2>
        {q.approvals.length === 0 ? <p className="soft">Nothing is waiting. New requests appear here on their own.</p> : (
          <Table head={["Request", "Order", "Customer", "Why it needs you", "Decision"]}>
            {q.approvals.map((a) => (
              <tr key={a.id}>
                <td><strong>{a.action === "refund" ? `Refund ${rupees(a.amount_paise)}` : `Replacement, ${rupees(a.total_paise)} order`}</strong><br /><span className="soft">{words(a.reason)}</span></td>
                <td>{a.order_ref}<br /><span className="soft">{words(a.order_status)}</span></td>
                <td>{a.conversation_id ? <button className="plain" onClick={() => open(a.conversation_id!)}>{a.customer}</button> : a.customer}</td>
                <td>{(a.why ?? []).map((w) => REASON[w] ?? words(w)).join(", ")}</td>
                <td>
                  <div className="row">
                    <button className="primary" onClick={() => act(api(`/staff/approvals/${a.id}`, { approve: true }))}>Approve</button>
                    <button onClick={() => act(api(`/staff/approvals/${a.id}`, { approve: false }))}>Decline</button>
                  </div>
                </td>
              </tr>
            ))}
          </Table>
        )}
      </section>
      <section className="stack">
        <h2>Open tickets</h2>
        {q.tickets.length === 0 ? <p className="soft">No open tickets.</p> : (
          <Table head={["Ticket", "Customer", "Summary", ""]}>
            {q.tickets.map((t) => (
              <tr key={t.id}>
                <td>T-{t.id}<br /><span className="soft">{words(t.kind)} {t.order_ref}</span></td>
                <td>{t.conversation_id ? <button className="plain" onClick={() => open(t.conversation_id!)}>{t.customer}</button> : t.customer}</td>
                <td style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{t.summary}</td>
                <td><button onClick={() => act(api(`/staff/tickets/${t.id}/close`, {}))}>Close ticket</button></td>
              </tr>
            ))}
          </Table>
        )}
      </section>
      {q.pickups.length > 0 && (
        <section className="stack">
          <h2>Return pickups to arrange</h2>
          <Table head={["Order", ""]}>
            {q.pickups.map((p) => (
              <tr key={p.id}><td>{p.order_ref}</td><td><button onClick={() => act(api(`/staff/pickups/${p.id}/arranged`, {}))}>Mark arranged</button></td></tr>
            ))}
          </Table>
        </section>
      )}
    </div>
  );
}

function Correct({ m, done }: { m: Message; done: () => void }) {
  const [cause, setCause] = useState("reasoning");
  const [corrected, setCorrected] = useState(m.body);
  const [must, setMust] = useState("");
  const [effects, setEffects] = useState("");
  const [clause, setClause] = useState("");
  const [error, setError] = useState("");
  const list = (s: string) => s.split("\n").map((x) => x.trim()).filter(Boolean);
  const save = (e: FormEvent) => {
    e.preventDefault();
    api("/staff/corrections", { message_id: m.id, cause, corrected, must_include: list(must), expected_effects: list(effects), right_clause: clause || null })
      .then(done, (err) => setError(message(err)));
  };
  return (
    <form className="panel stack" onSubmit={save}>
      <label>What went wrong
        <select value={cause} onChange={(e) => setCause(e.target.value)}>
          {["retrieval", "policy", "tool", "reasoning", "language", "tone"].map((c) => <option key={c}>{c}</option>)}
        </select>
      </label>
      <label>Better reply<textarea rows={3} required value={corrected} onChange={(e) => setCorrected(e.target.value)} /></label>
      {cause === "retrieval" ? (
        <label>Clause it should have found<input required placeholder="RET-1" value={clause} onChange={(e) => setClause(e.target.value)} /></label>
      ) : (
        <>
          <label>Words the reply must contain, one per line<textarea rows={2} value={must} onChange={(e) => setMust(e.target.value)} /></label>
          <label>Actions that should happen, one per line<textarea rows={2} placeholder="refund pay_000123a 69900" value={effects} onChange={(e) => setEffects(e.target.value)} /></label>
        </>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="row"><button className="primary">Save correction</button><button type="button" onClick={done}>Cancel</button></div>
    </form>
  );
}

function ChatsPage({ chosen, choose, report }: { chosen: number | null; choose: (id: number) => void; report: (e: unknown) => void }) {
  const [rows, setRows] = useState<Row[]>([]);
  const [c, setC] = useState<Conversation | null>(null);
  const [text, setText] = useState("");
  const [fixing, setFixing] = useState<number | null>(null);
  const load = useCallback(() => {
    api<Row[]>("/staff/conversations").then(setRows, report);
    if (chosen) api<Conversation>(`/staff/conversations/${chosen}`).then(setC, report);
  }, [chosen]);
  useEffect(() => {
    setC(null);
    setFixing(null);
    load();
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  }, [load]);
  const reply = (e: FormEvent) => {
    e.preventDefault();
    api(`/staff/conversations/${chosen}/reply`, { body: text }).then(() => { setText(""); load(); }, report);
  };
  return (
    <div className="split">
      <nav className="list" aria-label="Conversations">
        {rows.length === 0 && <p className="soft">No conversations yet.</p>}
        {rows.map((r) => (
          <button key={r.id} aria-current={r.id === chosen} onClick={() => choose(r.id)}>
            <strong>{r.customer}</strong>{r.handed_over && " (with staff)"}
            <span className="soft">{r.last}</span>
          </button>
        ))}
      </nav>
      <section className="stack">
        {!c ? <p className="soft">Choose a conversation.</p> : (
          <>
            <h2>{c.customer}{c.risk_flag && ", flagged for review"}</h2>
            {c.photos.length > 0 && <div className="row">{c.photos.map((p) => <img key={p} src={`/api/staff/photos/${p}`} alt="Photo from the customer" width={120} />)}</div>}
            {c.messages.map((m) => (
              <div key={m.id} className={`msg msg-${m.role}`}>
                {m.role !== "customer" && <div className="msg-who">{m.role === "staff" ? "Staff" : "ProofDesk"}</div>}
                <div className="msg-text">{m.body}</div>
                {m.receipts.map((r, i) => <ReceiptSlip key={i} r={r} />)}
                {m.role === "agent" && (fixing === m.id
                  ? <Correct m={m} done={() => { setFixing(null); load(); }} />
                  : <button className="plain" onClick={() => setFixing(m.id)}>Correct this reply</button>)}
              </div>
            ))}
            <form className="stack" onSubmit={reply}>
              <label>Reply as staff<textarea rows={2} required maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} /></label>
              <div><button className="primary">Send reply</button></div>
            </form>
          </>
        )}
      </section>
      <section className="stack">
        {c && <h2>What the agent did</h2>}
        {c?.traces.map((t) => (
          <details key={t.id}>
            <summary>{t.planner}, {Number(t.seconds).toFixed(2)} s{t.cost_usd !== null && `, $${Number(t.cost_usd).toFixed(4)}`}{t.error && <span className="error"> {t.error}</span>}</summary>
            <ol className="trace">
              {t.steps.map(({ node, ...rest }, i) => <li key={i}><strong>{node}</strong><pre>{JSON.stringify(rest, null, 1)}</pre></li>)}
            </ol>
          </details>
        ))}
      </section>
    </div>
  );
}

function Propose({ id, done }: { id: number; done: () => void }) {
  const [target, setTarget] = useState("search_synonyms");
  const [text, setText] = useState("");
  const [word, setWord] = useState("");
  const [error, setError] = useState("");
  const draft = () =>
    api<{ target: string; text?: string; add?: Record<string, string> }>(`/staff/corrections/${id}/draft`, {}).then((d) => {
      setTarget(d.target);
      const [w, meaning] = Object.entries(d.add ?? {})[0] ?? ["", d.text ?? ""];
      setWord(w);
      setText(meaning);
    }, (e) => setError(message(e)));
  const save = (e: FormEvent) => {
    e.preventDefault();
    const fix = target === "search_synonyms" ? { target, add: { [word]: text } } : { target, text };
    api("/staff/fixes", { correction_id: id, fix }).then(done, (err) => setError(message(err)));
  };
  return (
    <form className="stack" onSubmit={save}>
      <label>Change
        <select value={target} onChange={(e) => setTarget(e.target.value)}>
          <option value="search_synonyms">search synonyms</option><option value="help_text">help text</option><option value="prompt">prompt note</option>
        </select>
      </label>
      {target === "search_synonyms" && <label>Customer word<input required value={word} onChange={(e) => setWord(e.target.value)} /></label>}
      <label>{target === "search_synonyms" ? "English search words" : "Text"}<input required value={text} onChange={(e) => setText(e.target.value)} /></label>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="row"><button className="primary">Save fix</button><button type="button" onClick={draft}>Draft with Claude</button></div>
    </form>
  );
}

function LearningPage({ report }: { report: (e: unknown) => void }) {
  const [data, setData] = useState<{ corrections: Correction[]; fixes: Fix[] }>({ corrections: [], fixes: [] });
  const [busy, setBusy] = useState<number | null>(null);
  const load = useCallback(() => { api<typeof data>("/staff/learning").then(setData, report); }, []);
  useEffect(load, [load]);
  const act = (path: string, fix?: number) => {
    setBusy(fix ?? null);
    api(path, {}).catch(report).finally(() => { setBusy(null); load(); });
  };
  return (
    <div className="page">
      <p>A fix can change help text, search synonyms or prompt notes. It cannot change rules, limits or permissions.</p>
      {data.corrections.length === 0 && <p className="soft">No corrections yet. Open a chat and correct a reply to start.</p>}
      {data.corrections.map((c) => (
        <section key={c.id} className="panel stack">
          <h2>{words(c.cause)} correction</h2>
          <p><span className="soft">Customer asked: </span>{c.spec?.q ?? c.spec?.case?.message}</p>
          <p><span className="soft">Agent said: </span>{c.reply}</p>
          <p><span className="soft">Better: </span>{c.corrected}</p>
          {data.fixes.filter((f) => f.correction_id === c.id).map((f) => (
            <div key={f.id} className={`fix fix-${f.status}`}>
              <strong>{words(f.target)}, {words(f.status)}{f.approved_by && ` (approved by ${f.approved_by})`}</strong>
              <p>{f.payload.text ?? Object.entries(f.payload.add ?? {}).map(([k, v]) => `${k} = ${v}`).join(", ")}</p>
              {f.verdict && <p className="soft">Cases passed: {f.verdict.old_passed} before, {f.verdict.new_passed} after, of {f.verdict.cases}. Search: {f.verdict.search_old} before, {f.verdict.search_new} after, of {f.verdict.search_n}.</p>}
              {f.verdict && !f.verdict.ok && <p className="error">Blocked. {f.verdict.reasons.join(" ")}</p>}
              <div className="row">
                {["draft", "blocked", "ready"].includes(f.status) && <button disabled={busy !== null} onClick={() => act(`/staff/fixes/${f.id}/test`, f.id)}>{busy === f.id ? "Running every case" : "Run tests"}</button>}
                {f.status === "ready" && <button className="primary" onClick={() => act(`/staff/fixes/${f.id}/approve`)}>Approve and go live</button>}
                {f.release_id && <button onClick={() => act(`/staff/releases/${f.release_id}/rollback`)}>Roll back</button>}
              </div>
            </div>
          ))}
          <details><summary>Propose a fix</summary><Propose id={c.id} done={load} /></details>
        </section>
      ))}
    </div>
  );
}

function App() {
  const [q, setQ] = useState<Queue | null>(null);
  const [ready, setReady] = useState(false);
  const [page, setPage] = useState<"queue" | "chats" | "learning">("queue");
  const [chosen, setChosen] = useState<number | null>(null);
  const [error, setError] = useState("");
  const report = useCallback((e: unknown) => {
    if (e instanceof ApiError && (e.status === 401 || e.status === 403)) setQ(null);
    else setError(message(e));
  }, []);
  const load = useCallback(() => { api<Queue>("/staff/queue").then(setQ).catch(report).finally(() => setReady(true)); }, [report]);
  useEffect(() => {
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [load]);
  const act = (p: Promise<unknown>) => { setError(""); p.catch(report).finally(load); };
  if (!ready) return null;
  if (!q) return <Login done={load} />;
  const tabs = [["queue", `Queue (${q.approvals.length + q.tickets.length})`], ["chats", "Chats"], ["learning", "Learning"]] as const;
  return (
    <div className="desk">
      <header className="bar">
        <strong>ProofDesk</strong>
        <nav aria-label="Pages">{tabs.map(([k, label]) => <button key={k} aria-current={page === k ? "page" : undefined} onClick={() => setPage(k)}>{label}</button>)}</nav>
        <span className="soft">
          {q.planner === "rules" ? "Keyword rules, no AI model" : q.planner}, {words(q.search)} search, {words(q.gateway)} payments
          {q.planner !== "rules" && `, $${q.spent_today_usd.toFixed(2)} today`}{q.pending_refunds > 0 && `, ${q.pending_refunds} refunds processing`}
        </span>
        <button onClick={() => api("/logout", {}).then(() => setQ(null))}>Sign out</button>
      </header>
      <main>
        {error && <p className="error" role="alert" style={{ padding: "1rem 1.4rem 0" }}>{error} <button className="plain" onClick={() => setError("")}>Dismiss</button></p>}
        {page === "queue" && <QueuePage q={q} act={act} open={(id) => { setChosen(id); setPage("chats"); }} />}
        {page === "chats" && <ChatsPage chosen={chosen} choose={setChosen} report={report} />}
        {page === "learning" && <LearningPage report={report} />}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
