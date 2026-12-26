import { useEffect, useState } from "react";
import { api, type CompareRow, type PromptCatalog } from "../api";
import { ErrorBox, STRATEGY_NAME, Spinner, VERDICT, VerdictBar, pct, useJob } from "../components/ui";

export default function PromptLab({ collection }: { collection: string }) {
  const [catalog, setCatalog] = useState<PromptCatalog | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [question, setQuestion] = useState("How can hallucinations in large language models be detected, and how effective are these methods?");
  const [picked, setPicked] = useState<string[]>(["bad_vague", "role_instruct", "cot"]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { job } = useJob<{ question: string; rows: CompareRow[] }>(jobId);
  const current = catalog?.catalog.find((p) => p.name === open) ?? catalog?.catalog[0];
  const running = job?.status === "queued" || job?.status === "running";

  useEffect(() => { api.prompts().then(setCatalog).catch((e) => setErr(e.message)); }, []);

  async function compare() {
    setErr(null);
    try { setJobId((await api.compare({ question, collection, strategies: picked })).id); }
    catch (e) { setErr((e as Error).message); }
  }

  return (
    <div>
      <header className="gutter py-12 sm:py-16">
        <h1 className="font-display text-5xl font-extrabold tracking-tight sm:text-7xl">Prompt Lab</h1>
        <p className="mt-4 max-w-2xl text-lg text-muted">Read every prompt VERITAS uses, then run different prompt designs on the same question and compare how they hold up.</p>
      </header>

      <section className="grid border-y border-line lg:grid-cols-[minmax(320px,1fr)_2fr]">
        <ul className="flex overflow-x-auto bg-paper lg:block lg:py-4">
          {catalog?.catalog.map((p) => (
            <li key={p.name} className="shrink-0">
              <button onClick={() => setOpen(p.name)} aria-pressed={current?.name === p.name}
                      className={`w-full cursor-pointer px-5 py-3.5 text-left transition sm:px-8 lg:px-12 ${
                        current?.name === p.name ? "bg-ink text-white" : "hover:bg-mark"}`}>
                <span className="block font-semibold">{p.name}</span>
                <span className={`block text-sm ${current?.name === p.name ? "text-mist" : "text-muted"}`}>{p.type}</span>
              </button>
            </li>
          ))}
        </ul>
        {current && (
          <div className="min-w-0 bg-ink px-5 py-8 text-white sm:px-8 lg:px-12">
            <h2 className="font-display text-2xl font-bold">{current.name}</h2>
            <p className="mt-1 text-mist">{current.type} prompt, used at: {current.stage}</p>
            <pre key={current.name} className="stage-in mt-6 whitespace-pre-wrap break-words font-mono text-sm leading-relaxed">{current.template}</pre>
          </div>
        )}
      </section>

      <section className="gutter py-14 sm:py-20">
        <h2 className="max-w-3xl font-display text-3xl font-bold leading-tight tracking-tight sm:text-4xl">Experiment: same question, same evidence, different prompt</h2>
        <p className="mt-3 text-muted">Each design gets identical passages from your documents, and every claim it makes is then checked. Upload a document in the Workspace first.</p>
        <input aria-label="Question" value={question} onChange={(e) => setQuestion(e.target.value)}
               className="mt-8 w-full rounded-lg border-2 border-ink bg-white px-5 py-4 text-lg" />
        <div className="mt-3 flex flex-wrap gap-2">
          {catalog?.strategies.map((s) => {
            const on = picked.includes(s.id);
            return (
              <button key={s.id} onClick={() => setPicked(on ? picked.filter((x) => x !== s.id) : [...picked, s.id])}
                      title={s.type} aria-pressed={on}
                      className={`cursor-pointer rounded border-2 px-3 py-1.5 text-sm font-medium transition ${
                        on ? "border-ink bg-ink text-white" : "border-line text-muted hover:border-ink/40"}`}>
                {STRATEGY_NAME[s.id] ?? s.id}
              </button>
            );
          })}
          <button className="btn-primary !px-6 !py-3 !text-base sm:ml-auto" disabled={running || !picked.length || question.length < 3} onClick={compare}>
            {running ? <><Spinner /> {job?.steps.at(-1) ?? "Queued"}…</> : "Run comparison"}
          </button>
        </div>
        {err && <div className="mt-4"><ErrorBox message={err} /></div>}
        {job?.status === "error" && <div className="mt-4"><ErrorBox message={job.error ?? "Failed"} /></div>}

        {job?.status === "done" && job.result && (
          <div className="mt-6 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {job.result.rows.map((r) => (
              <article key={r.strategy} className={`rounded-lg border p-4 ${r.strategy === "bad_vague" ? "border-unsupported/30 bg-unsupported-soft/40" : "border-line"}`}>
                <div className="flex items-baseline justify-between">
                  <h3 className="font-semibold">{STRATEGY_NAME[r.strategy] ?? r.strategy}</h3>
                  <span className={`font-display text-2xl font-bold ${r.hallucination_rate > 0.3 ? "text-unsupported" : "text-verified"}`}>
                    {pct(r.hallucination_rate)}
                  </span>
                </div>
                <p className="text-xs text-muted">{r.type} · hallucination rate</p>
                <div className="mt-3"><VerdictBar stats={r} /></div>
                <p className="mt-3 text-xs text-muted">{r.n_claims} claims · citations {pct(r.citation_accuracy)} correct</p>
                <details className="mt-3 text-sm">
                  <summary className="cursor-pointer text-xs font-semibold underline underline-offset-4">Answer and claims</summary>
                  <p className="mt-2 whitespace-pre-line leading-relaxed">{r.answer}</p>
                  <ul className="mt-3 space-y-1 text-xs">
                    {r.claims.map((c, i) => (
                      <li key={i}><span className={`font-semibold ${VERDICT[c.label].fg}`}>{VERDICT[c.label].icon}</span> {c.text}</li>
                    ))}
                  </ul>
                </details>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
