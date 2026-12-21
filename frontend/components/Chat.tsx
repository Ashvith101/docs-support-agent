"use client";

import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { type HistoryItem, type Source, sendFeedback, streamChat } from "@/lib/api";

interface Message {
  role: "user" | "assistant";
  content: string;
  status?: string; // what the agent is doing while it works
  sources?: Source[];
  turnId?: number | null;
  latencyMs?: number;
  answered?: boolean;
  feedback?: 1 | -1;
  error?: boolean;
}

const EXAMPLES = [
  "How do I connect a phone number to my bot?",
  "I am not technical. What do I need to build a voice agent?",
  "My bot talks over the caller. How do I fix that?",
  "How do I know if a call reached voicemail?",
];

/** Render the answer as Markdown. Source markers such as "[1]" are removed: they exist so the
 *  answer can be checked against the docs, and a person reading the chat does not need them. */
function AnswerText({ text }: { text: string }) {
  const clean = text
    .replace(/\s*(?:\[\d{1,2}\]|【[^】]*】)/g, "")
    .replace(/[ \t]+([.,;:])/g, "$1");
  return (
    <div className="answer space-y-3 leading-7">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer" className="underline">{children}</a>,
          pre: ({ children }) => <pre className="overflow-x-auto rounded-lg bg-neutral-900 p-3 text-sm text-neutral-100">{children}</pre>,
          code: ({ children, className }) =>
            className ? <code className={className}>{children}</code> : <code className="rounded bg-neutral-200 px-1 py-0.5 text-[0.9em]">{children}</code>,
          ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
          h1: ({ children }) => <p className="font-semibold">{children}</p>,
          h2: ({ children }) => <p className="font-semibold">{children}</p>,
          h3: ({ children }) => <p className="font-semibold">{children}</p>,
        }}
      >
        {clean}
      </ReactMarkdown>
    </div>
  );
}

/** One collapsed line under the answer. Each docs page is listed once, by its page name. */
function Sources({ sources }: { sources: Source[] }) {
  const pages = sources.filter((s, i) => sources.findIndex((o) => o.url === s.url) === i);
  if (pages.length === 0) return null;
  return (
    <details className="text-xs text-neutral-500">
      <summary className="cursor-pointer select-none hover:text-neutral-800">
        Based on {pages.length} {pages.length === 1 ? "page" : "pages"} of the documentation
      </summary>
      <ul className="mt-1 space-y-0.5 pl-4">
        {pages.map((source) => (
          <li key={source.url}>
            <a href={source.url} target="_blank" rel="noreferrer" className="underline decoration-neutral-300 hover:decoration-neutral-700">
              {source.title}
            </a>
          </li>
        ))}
      </ul>
    </details>
  );
}

export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const conversationId = useRef<string | null>(null);

  const patchLast = (patch: (m: Message) => Message) =>
    setMessages((all) => all.map((m, i) => (i === all.length - 1 ? patch(m) : m)));

  async function ask(question: string) {
    if (!question.trim() || busy) return;
    const history: HistoryItem[] = messages
      .filter((m) => !m.error && m.content)
      .map(({ role, content }) => ({ role, content }));
    setMessages((all) => [...all, { role: "user", content: question }, { role: "assistant", content: "", status: "Thinking" }]);
    setInput("");
    setBusy(true);
    try {
      await streamChat({ question, conversation_id: conversationId.current, history }, (event) => {
        if (event.type === "tool") {
          const label = event.name === "search_docs" ? `Searching the docs: "${String(event.args.query ?? "")}"` : "Querying usage data";
          patchLast((m) => ({ ...m, status: label, content: "" }));
        } else if (event.type === "token") {
          patchLast((m) => ({ ...m, status: undefined, content: m.content + event.text }));
        } else if (event.type === "done") {
          conversationId.current = event.conversation_id;
          patchLast((m) => ({
            ...m, status: undefined, content: event.answer, sources: event.sources,
            turnId: event.turn_id, latencyMs: event.latency_ms, answered: event.answered,
          }));
        } else if (event.type === "error") {
          patchLast((m) => ({ ...m, status: undefined, error: true, content: event.message }));
        }
      });
    } catch (err) {
      patchLast((m) => ({ ...m, status: undefined, error: true, content: err instanceof Error ? err.message : "Request failed." }));
    } finally {
      setBusy(false);
    }
  }

  function rate(index: number, value: 1 | -1) {
    const message = messages[index];
    if (!message.turnId || message.feedback) return;
    void sendFeedback(message.turnId, value);
    setMessages((all) => all.map((m, i) => (i === index ? { ...m, feedback: value } : m)));
  }

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4">
      <div className="flex-1 space-y-6 py-8">
        {messages.length === 0 && (
          <div className="pt-16">
            <h1 className="text-3xl font-semibold tracking-tight">Ask the Pipecat docs</h1>
            <p className="mt-2 text-neutral-600">Ask in your own words. You do not need to be technical.</p>
            <div className="mt-6 grid gap-2 sm:grid-cols-2">
              {EXAMPLES.map((example) => (
                <button key={example} onClick={() => ask(example)}
                        className="rounded-lg border border-neutral-200 bg-white p-3 text-left text-sm hover:border-neutral-400">
                  {example}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((message, index) =>
          message.role === "user" ? (
            <div key={index} className="ml-auto w-fit max-w-[85%] rounded-2xl bg-neutral-900 px-4 py-2 text-white">{message.content}</div>
          ) : (
            <div key={index} className="space-y-3">
              {message.status && <p className="animate-pulse text-sm text-neutral-500">{message.status}…</p>}
              {message.content && (
                <div className={message.error ? "text-red-700" : ""}>
                  <AnswerText text={message.content} />
                </div>
              )}
              {message.sources && <Sources sources={message.sources} />}
              {message.latencyMs !== undefined && (
                <div className="flex items-center gap-3 text-xs text-neutral-500">
                  <span>{(message.latencyMs / 1000).toFixed(1)} s</span>
                  {message.turnId && (
                    <span className="flex gap-1">
                      <button aria-label="Helpful" onClick={() => rate(index, 1)}
                              className={`rounded px-1.5 py-0.5 hover:bg-neutral-200 ${message.feedback === 1 ? "bg-emerald-100" : ""}`}>Helpful</button>
                      <button aria-label="Not helpful" onClick={() => rate(index, -1)}
                              className={`rounded px-1.5 py-0.5 hover:bg-neutral-200 ${message.feedback === -1 ? "bg-red-100" : ""}`}>Not helpful</button>
                    </span>
                  )}
                </div>
              )}
            </div>
          ),
        )}
      </div>
      <form onSubmit={(e) => { e.preventDefault(); void ask(input); }} className="sticky bottom-0 flex gap-2 bg-neutral-50 py-4">
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask a question about Pipecat"
               aria-label="Question" maxLength={2000}
               className="flex-1 rounded-lg border border-neutral-300 bg-white px-4 py-3 outline-none focus:border-neutral-900" />
        <button type="submit" disabled={busy || !input.trim()}
                className="rounded-lg bg-neutral-900 px-5 py-3 font-medium text-white disabled:opacity-40">
          {busy ? "Working" : "Ask"}
        </button>
      </form>
    </div>
  );
}
