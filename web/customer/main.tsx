import "@fontsource/mukta/400.css";
import "@fontsource/mukta/500.css";
import "@fontsource/mukta/700.css";
import "../shared/style.css";

import { FormEvent, StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

import { ReceiptSlip } from "../shared/Receipt";
import { api, ApiError, Message, message, rupees, words } from "../shared/api";

type Me = {
  name: string;
  language: string;
  conversation: { id: number; handed_over: boolean };
  messages: Message[];
  orders: { order_ref: string; status: string; total_paise: number }[];
  planner: string;
};

function Login({ done }: { done: () => void }) {
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      await api("/login", { email, code });
      done();
    } catch (err) {
      setError(message(err));
      setBusy(false);
    }
  };
  return (
    <main className="login">
      <div className="login-cover">
        <h1>Ask about an order. Get a receipt for what we did.</h1>
        <p>Demo store with made-up customers. No real money moves.</p>
      </div>
      <form className="stack" onSubmit={submit}>
        <h2>Sign in</h2>
        <label>
          Email
          <input type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label>
          Access code
          <input type="password" autoComplete="current-password" required value={code} onChange={(e) => setCode(e.target.value)} />
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        <div>
          <button className="primary" disabled={busy}>Sign in</button>
        </div>
        <p className="soft">Demo emails run from customer1@example.com to customer200@example.com.</p>
      </form>
    </main>
  );
}

const STARTERS = ["Paise kat gaye but order nahi hua", "मेरा सबसे नया ऑर्डर कहाँ है?", "माझा रिफंड कधी मिळेल?", "I want to return my last order"];

function Chat({ me, reload }: { me: Me; reload: () => void }) {
  const [messages, setMessages] = useState(me.messages);
  const [over, setOver] = useState(me.conversation.handed_over);
  const [text, setText] = useState("");
  const [working, setWorking] = useState(false);
  const [note, setNote] = useState("");
  const socket = useRef<WebSocket | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => setMessages(me.messages), [me]);
  useEffect(() => {
    const el = log.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, working]);

  useEffect(() => {
    let closed = false;
    let retry: ReturnType<typeof setTimeout>;
    const open = () => {
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/chat`);
      socket.current = ws;
      ws.onmessage = (e) => {
        const data = JSON.parse(e.data);
        if (data.type === "working") return setWorking(true);
        setWorking(false);
        if (data.type === "error") return setNote(data.error);
        setOver(data.handed_over);
        setMessages((m) => [...m.filter((x) => x.id > 0), data.asked, ...(data.reply ? [data.reply] : [])]);
      };
      ws.onclose = (e) => {
        setWorking(false);
        if (closed) return;
        if (e.code === 4401) return reload();
        setNote("Connection lost. Reconnecting.");
        retry = setTimeout(open, 2000);
      };
      ws.onopen = () => setNote("");
    };
    open();
    // Staff replies and decisions arrive outside the socket.
    const poll = setInterval(async () => {
      try {
        const fresh = await api<Me>("/me");
        if (fresh.conversation.id !== me.conversation.id) return;
        setOver(fresh.conversation.handed_over);
        setMessages((m) => (m.some((x) => x.id < 0) || fresh.messages.length <= m.length ? m : fresh.messages));
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) reload();
      }
    }, 4000);
    return () => {
      closed = true;
      clearTimeout(retry);
      clearInterval(poll);
      socket.current?.close();
    };
  }, [me.conversation.id]);

  const send = (body: string) => {
    const trimmed = body.trim();
    if (!trimmed || working) return;
    if (socket.current?.readyState !== WebSocket.OPEN) return setNote("Not connected yet. Try again in a moment.");
    setNote("");
    setText("");
    setMessages((m) => [...m.filter((x) => x.id > 0), { id: -1, role: "customer", body: trimmed, receipts: [], created_at: "" }]);
    socket.current.send(JSON.stringify({ conversation_id: me.conversation.id, text: trimmed }));
  };

  const upload = async (f: File | undefined) => {
    if (!f) return;
    const form = new FormData();
    form.append("file", f);
    try {
      await api(`/conversations/${me.conversation.id}/photo`, form);
      setNote("Photo added. Now describe the problem and the order.");
    } catch (e) {
      setNote(message(e));
    }
    if (file.current) file.current.value = "";
  };

  return (
    <div className="shop">
      <aside className="orders">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <strong>{me.name}</strong>
          <button className="plain" onClick={() => api("/logout", {}).then(reload)}>Sign out</button>
        </div>
        <h2 className="desktop">Your orders</h2>
        <ul className="desktop">
          {me.orders.map((o) => (
            <li key={o.order_ref}>
              <button onClick={() => setText((t) => `${t}${t && !t.endsWith(" ") ? " " : ""}${o.order_ref} `)} title="Add to message">
                <span>{o.order_ref}</span>
                <span>{rupees(o.total_paise)}</span>
                <span className="soft">{words(o.status)}</span>
              </button>
            </li>
          ))}
        </ul>
        <button onClick={() => api("/conversations", {}).then(reload, (e) => setNote(message(e)))}>New conversation</button>
        {me.planner === "rules" && <p className="soft desktop">This demo runs on keyword rules, not an AI model.</p>}
      </aside>
      <main className="chat">
        <div className="log" ref={log} aria-live="polite">
          {messages.length === 0 && (
            <div className="empty">
              <h1>What went wrong with your order?</h1>
              <p className="soft">Write in English, हिन्दी, मराठी or Hinglish.</p>
              {STARTERS.map((s) => (
                <button key={s} onClick={() => send(s)}>{s}</button>
              ))}
            </div>
          )}
          {messages.map((m) => (
            <div key={m.id} className={`msg msg-${m.role}`}>
              {m.role !== "customer" && <div className="msg-who">{m.role === "staff" ? "Staff" : "ProofDesk"}</div>}
              <div className="msg-text">{m.body}</div>
              {m.receipts.map((r, i) => (
                <ReceiptSlip key={i} r={r} />
              ))}
            </div>
          ))}
          {working && <p className="soft">Checking your records</p>}
        </div>
        <div className="composer">
          {over && <p>A person has taken over. They reply here.</p>}
          {note && <p className="error" role="status">{note}</p>}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(text);
            }}
          >
            <input ref={file} type="file" accept="image/jpeg,image/png" hidden onChange={(e) => upload(e.target.files?.[0])} />
            <button type="button" onClick={() => file.current?.click()}>Add photo</button>
            <input aria-label="Message" value={text} maxLength={2000} placeholder="Type your message" onChange={(e) => setText(e.target.value)} />
            <button className="primary" disabled={working || !text.trim()}>Send</button>
          </form>
        </div>
      </main>
    </div>
  );
}

function App() {
  const [me, setMe] = useState<Me | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const load = () =>
    api<Me>("/me")
      .then((m) => {
        setMe(m);
        setError("");
      })
      .catch((e) => {
        setMe(null);
        if (!(e instanceof ApiError && (e.status === 401 || e.status === 403))) setError(message(e));
      })
      .finally(() => setReady(true));
  useEffect(() => {
    load();
  }, []);
  if (!ready) return null;
  if (error) return <main className="page"><p className="error">{error}</p><div><button onClick={load}>Try again</button></div></main>;
  return me ? <Chat key={me.conversation.id} me={me} reload={load} /> : <Login done={load} />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
