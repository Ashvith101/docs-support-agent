// Typed client for the backend. The base URL comes from NEXT_PUBLIC_API_URL.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface Source {
  number: number;
  chunk_id: number;
  title: string;
  heading: string;
  url: string;
  snippet: string;
}

export type ChatEvent =
  | { type: "tool"; name: string; args: Record<string, unknown> }
  | { type: "sources_found"; count: number }
  | { type: "token"; text: string }
  | {
      type: "done";
      answer: string;
      answered: boolean;
      sources: Source[];
      turn_id: number | null;
      conversation_id: string | null;
      latency_ms: number;
      retrieval_ms: number;
    }
  | { type: "error"; message: string };

export interface HistoryItem {
  role: "user" | "assistant";
  content: string;
}

/** POST /chat and call `onEvent` for each Server-Sent Event as it arrives. */
export async function streamChat(
  body: { question: string; conversation_id: string | null; history: HistoryItem[] },
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? `Request failed (${response.status})`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // Events are separated by a blank line; a chunk can end in the middle of one.
    let split: number;
    while ((split = buffer.indexOf("\n\n")) !== -1) {
      const line = buffer.slice(0, split).trim();
      buffer = buffer.slice(split + 2);
      if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)) as ChatEvent);
    }
  }
}

export async function sendFeedback(turnId: number, value: 1 | -1): Promise<void> {
  await fetch(`${API_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ turn_id: turnId, value }),
  });
}

export interface Analytics {
  totals: {
    questions: number;
    answered: number;
    p50_latency_ms: number | null;
    p95_latency_ms: number | null;
    thumbs_up: number;
    thumbs_down: number;
  };
  daily: { day: string; questions: number; answered: number; unanswered: number; p95_latency_ms: number | null }[];
  top_pages: { section: string; title: string; url: string; times_cited: number }[];
  tools: { tool: string; calls: number; avg_ms: number; failures: number }[];
  unanswered: { question: string; asked_at: string }[];
  corpus: { pages: number; chunks: number };
}

export async function getAnalytics(): Promise<Analytics> {
  const response = await fetch(`${API_URL}/analytics`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}
