"use client";

import { useEffect, useState } from "react";
import { type Analytics, getAnalytics } from "@/lib/api";

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-neutral-200 bg-white p-4">
      <p className="text-sm text-neutral-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
    </div>
  );
}

const seconds = (ms: number | null) => (ms === null ? "n/a" : `${(ms / 1000).toFixed(1)} s`);

export default function AnalyticsPage() {
  const [data, setData] = useState<Analytics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getAnalytics().then(setData).catch((err: Error) => setError(err.message));
  }, []);

  if (error) return <p className="mx-auto max-w-4xl p-8 text-red-700">Could not load analytics: {error}</p>;
  if (!data) return <p className="mx-auto max-w-4xl p-8 text-neutral-500">Loading…</p>;

  const { totals } = data;
  const rate = totals.questions ? Math.round((totals.answered / totals.questions) * 100) : 0;
  const peak = Math.max(1, ...data.daily.map((d) => d.questions));

  return (
    <div className="mx-auto w-full max-w-4xl space-y-8 px-4 py-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Usage</h1>
        <p className="text-sm text-neutral-500">
          Corpus: {data.corpus.pages} pages, {data.corpus.chunks} chunks
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Questions" value={String(totals.questions)} />
        <Stat label="Answered from docs" value={`${rate}%`} />
        <Stat label="Latency p50 / p95" value={`${seconds(totals.p50_latency_ms)} / ${seconds(totals.p95_latency_ms)}`} />
        <Stat label="Helpful / not" value={`${totals.thumbs_up} / ${totals.thumbs_down}`} />
      </div>

      <section>
        <h2 className="mb-2 font-medium">Questions per day</h2>
        {data.daily.length === 0 ? (
          <p className="text-sm text-neutral-500">No questions yet.</p>
        ) : (
          <div className="space-y-1">
            {[...data.daily].reverse().map((d) => (
              <div key={d.day} className="flex items-center gap-3 text-sm">
                <span className="w-24 tabular-nums text-neutral-500">{d.day}</span>
                <div className="flex h-5 flex-1 overflow-hidden rounded bg-neutral-100">
                  <div className="bg-emerald-500" style={{ width: `${(d.answered / peak) * 100}%` }} title={`${d.answered} answered`} />
                  <div className="bg-amber-400" style={{ width: `${(d.unanswered / peak) * 100}%` }} title={`${d.unanswered} not in docs`} />
                </div>
                <span className="w-8 text-right tabular-nums">{d.questions}</span>
              </div>
            ))}
            <p className="pt-1 text-xs text-neutral-500">Green: answered from the docs. Amber: not in the docs.</p>
          </div>
        )}
      </section>

      <div className="grid gap-8 sm:grid-cols-2">
        <section>
          <h2 className="mb-2 font-medium">Most cited pages</h2>
          <ul className="space-y-1 text-sm">
            {data.top_pages.map((p) => (
              <li key={p.url} className="flex justify-between gap-3">
                <a href={p.url} target="_blank" rel="noreferrer" className="truncate underline decoration-neutral-300">{p.title}</a>
                <span className="tabular-nums text-neutral-500">{p.times_cited}</span>
              </li>
            ))}
            {data.top_pages.length === 0 && <li className="text-neutral-500">None yet.</li>}
          </ul>
        </section>
        <section>
          <h2 className="mb-2 font-medium">Questions the docs did not answer</h2>
          <ul className="space-y-1 text-sm">
            {data.unanswered.map((q, i) => <li key={i}>{q.question}</li>)}
            {data.unanswered.length === 0 && <li className="text-neutral-500">None yet.</li>}
          </ul>
        </section>
      </div>

      <section>
        <h2 className="mb-2 font-medium">Tool usage</h2>
        <table className="w-full text-left text-sm">
          <thead className="text-neutral-500">
            <tr><th className="py-1 font-normal">Tool</th><th className="font-normal">Calls</th><th className="font-normal">Average</th><th className="font-normal">Failures</th></tr>
          </thead>
          <tbody>
            {data.tools.map((t) => (
              <tr key={t.tool} className="border-t border-neutral-200">
                <td className="py-1 font-mono">{t.tool}</td><td className="tabular-nums">{t.calls}</td>
                <td className="tabular-nums">{t.avg_ms} ms</td><td className="tabular-nums">{t.failures}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
