import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Claim, type Evidence, type Info, type Report } from "../api";
import { ErrorBox, Meter, Spinner, Stat, VERDICT, VerdictBadge, VerdictBar, pct, useJob } from "../components/ui";

const DEMO_QUESTIONS = [
  "How can hallucinations in large language models be detected, and how effective are these methods?",
  "What is TruthfulQA, and how did larger language models perform on it?",
];
const GENERIC_QUESTIONS = [
  "What are the main findings of this document?",
  "What methods or approach does the document use?",
  "What limitations or open problems does it mention?",
];

type Mode = "fast" | "full";
type Doc = { name: string; chunks: number };

function expectedSteps(mode: Mode, samples: number) {
  const s = ["Retrieving and re-ranking evidence", "Generating grounded answer", "Extracting atomic claims"];
  if (mode === "full") s.push(`Sampling ${samples} answers for self-consistency`);
  s.push("Verifying claims with NLI");
  if (mode === "full") s.push("Correcting weak claims (single pass)");
  return s;
}

export default function Ask({ info, onLibraryChange }: { info: Info | null; onLibraryChange: () => void }) {
  const collection = "default";
  const [docs, setDocs] = useState<Doc[] | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [drag, setDrag] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("fast");
  // ?job=<id> in the URL reopens an earlier result (shareable link)
  const [jobId, setJobIdState] = useState<string | null>(
    () => new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("job"));
  const setJobId = (id: string) => {
    setJobIdState(id);
    history.replaceState(null, "", `#/ask?job=${id}`);
  };
  const [submitError, setSubmitError] = useState<string | null>(null);
  const { job, error } = useJob<Report>(jobId);
  const running = job?.status === "queued" || job?.status === "running";
  const samples = info?.consistency_samples ?? 4;

  const loadDocs = useCallback(async (select?: string[]) => {
    const list = await api.documents(collection);
    setDocs(list);
    setSelected((prev) => select ?? (prev.length ? prev.filter((n) => list.some((d) => d.name === n)) : list.map((d) => d.name)));
  }, []);
  useEffect(() => { loadDocs().catch((e) => setSubmitError(e.message)); }, [loadDocs]);

  useEffect(() => {  // reopened result: restore its question, mode and document selection
    if (!job?.params?.question || question) return;
    setQuestion(String(job.params.question));
    if (job.params.mode === "full" || job.params.mode === "fast") setMode(job.params.mode);
    if (Array.isArray(job.params.docs) && job.params.docs.length) setSelected(job.params.docs as string[]);
  }, [job?.params?.question]);  // eslint-disable-line react-hooks/exhaustive-deps

  async function upload(files: File[]) {
    if (!files.length) return;
    setUploading(true); setSubmitError(null); setUploadMsg(null);
    try {
      const r = await api.upload(collection, files);
      const names = Object.keys(r.added).length ? Object.keys(r.added) : files.map((f) => f.name);
      await loadDocs(names);  // focus the question on the new upload
      setUploadMsg(`Added ${names.join(", ")}. Questions will be answered from ${names.length > 1 ? "these documents" : "this document"} only.`);
      onLibraryChange();
    } catch (e) {
      setSubmitError((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  async function remove(name: string) {
    if (!confirm(`Remove "${name}"?`)) return;
    await api.deleteDocument(collection, name);
    await loadDocs();
    onLibraryChange();
  }

  const toggle = (name: string) =>
    setSelected(selected.includes(name) ? selected.filter((n) => n !== name) : [...selected, name]);

  async function run(q = question) {
    if (!q.trim() || !selected.length) return;
    setSubmitError(null);
    try {
      const all = docs && selected.length === docs.length;
      const j = await api.ask({ question: q.trim(), collection, mode, docs: all ? null : selected });
      setJobId(j.id);
    } catch (e) {
      setSubmitError((e as Error).message);
    }
  }

  const demoSelected = selected.some((n) => DEMO_DOCS.has(n));
  const suggestions = demoSelected && selected.every((n) => DEMO_DOCS.has(n)) ? DEMO_QUESTIONS : GENERIC_QUESTIONS;

  return (
    <div className="grid flex-1 lg:grid-cols-[340px_minmax(0,1fr)]">
      {/* ---- documents */}
      <aside className="border-b border-line bg-paper px-5 py-7 sm:px-8 lg:border-b-0 lg:border-r lg:pl-12 lg:pr-7">
        <div className="lg:sticky lg:top-24 lg:max-h-[calc(100vh-8rem)] lg:overflow-y-auto">
          <div className="flex items-baseline justify-between">
            <h2 className="font-display text-xl font-bold">Your documents</h2>
            {docs && docs.length > 1 && (
              <button className="cursor-pointer text-sm font-medium text-muted underline underline-offset-4 hover:text-ink"
                      onClick={() => setSelected(selected.length === docs.length ? [] : docs.map((d) => d.name))}>
                {selected.length === docs.length ? "Clear" : "Select all"}
              </button>
            )}
          </div>

          <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
               onDrop={(e) => { e.preventDefault(); setDrag(false); if (!uploading) upload([...e.dataTransfer.files]); }}
               onClick={() => !uploading && fileInput.current?.click()} role="button" tabIndex={0}
               onKeyDown={(e) => e.key === "Enter" && !uploading && fileInput.current?.click()}
               className={`mt-5 cursor-pointer rounded-lg border-2 border-dashed px-4 py-6 transition ${
                 drag ? "border-ink bg-mark" : "border-ink/30 bg-white hover:border-ink hover:bg-mark-soft"}`}>
            <input ref={fileInput} type="file" multiple accept=".pdf,.docx,.txt,.md" className="hidden"
                   onClick={(e) => e.stopPropagation()}
                   onChange={(e) => { upload([...(e.target.files ?? [])]); e.target.value = ""; }} />
            <span className="flex items-center gap-2 font-semibold">
              {uploading && <Spinner />}{uploading ? "Reading your file…" : "Upload a PDF"}
            </span>
            <span className="mt-1 block text-sm text-muted">
              {uploading ? "This takes a few seconds per document." : "Drop it here or browse. DOCX, TXT and MD also work, up to 25 MB."}
            </span>
          </div>
          {uploadMsg && <p className="mt-3 text-sm text-verified">{uploadMsg}</p>}

          {docs && docs.length > 0 && (
            <ul className="mt-5 divide-y divide-line border-y border-line">
              {docs.map((d) => (
                <li key={d.name} className="flex items-center gap-2">
                  <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 py-3">
                    <input type="checkbox" checked={selected.includes(d.name)} onChange={() => toggle(d.name)}
                           className="h-4 w-4 shrink-0 accent-ink" />
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium" title={d.name}>{d.name}</span>
                      <span className="block text-xs text-muted">{d.chunks} passages</span>
                    </span>
                  </label>
                  <button onClick={() => remove(d.name)} aria-label={`Remove ${d.name}`}
                          className="cursor-pointer rounded px-2 py-1 text-lg leading-none text-muted hover:bg-unsupported-soft hover:text-unsupported">×</button>
                </li>
              ))}
            </ul>
          )}
          {docs && docs.length > 0 && !selected.length && <p className="mt-3 text-sm font-medium text-unsupported">Select at least one document.</p>}
          {docs && docs.length === 0 && <p className="mt-4 text-sm text-muted">Nothing here yet. Upload a document to start.</p>}
        </div>
      </aside>

      {/* ---- question and results */}
      <div className="min-w-0 space-y-10 px-5 py-8 sm:px-8 lg:px-12 lg:py-12">
        <section>
          <h1><label htmlFor="question" className="font-display text-3xl font-bold tracking-tight sm:text-5xl">What do you want to know?</label></h1>
          <textarea id="question" value={question} onChange={(e) => setQuestion(e.target.value)} rows={3}
                    onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !running) run(); }}
                    placeholder="Type a question about the selected documents"
                    className="mt-6 block w-full resize-none rounded-lg border-2 border-ink bg-white px-5 py-4 text-xl leading-relaxed placeholder:text-muted" />
          <div className="mt-3 flex flex-wrap gap-2">
            {suggestions.map((ex) => (
              <button key={ex} onClick={() => setQuestion(ex)}
                      className="cursor-pointer rounded bg-paper px-3 py-1.5 text-left text-sm hover:bg-mark">
                {ex}
              </button>
            ))}
          </div>

          <div className="mt-8 flex flex-col gap-4 md:flex-row md:items-stretch">
            <div className="grid flex-1 gap-3 sm:grid-cols-2" role="radiogroup" aria-label="Verification mode">
              {([["fast", "Quick check", "About 30 seconds. Checks every claim against your documents."],
                 ["full", "Deep check", `1 to 2 minutes. Also asks the model ${samples} more times to test consistency, and corrects weak claims once.`]] as const).map(([m, label, hint]) => (
                <button key={m} role="radio" aria-checked={mode === m} onClick={() => setMode(m)}
                        className={`cursor-pointer rounded-lg border-2 px-4 py-3 text-left transition ${
                          mode === m ? "border-ink bg-ink text-white" : "border-line hover:border-ink"}`}>
                  <span className="block font-semibold">{label}</span>
                  <span className={`mt-0.5 block text-sm ${mode === m ? "text-mist" : "text-muted"}`}>{hint}</span>
                </button>
              ))}
            </div>
            <button className="btn-primary !px-8 !py-4 !text-lg" onClick={() => run()}
                    disabled={!question.trim() || running || !selected.length}>
              {running ? <><Spinner /> Checking…</> : "Get verified answer"}
            </button>
          </div>
        </section>

        {submitError && <ErrorBox message={submitError} />}
        {error && <ErrorBox message={error} />}
        {job && running && <Progress steps={job.steps} expected={expectedSteps(mode, samples)}
                                     queue={job.queue_position} status={job.status} elapsed={job.elapsed} />}
        {job?.status === "error" && <ErrorBox message={job.error ?? "The run failed."} />}
        {job?.status === "done" && job.result && <Result report={job.result} jobId={job.id} elapsed={job.elapsed} />}
      </div>
    </div>
  );
}

const DEMO_DOCS = new Set([
  "chain_of_verification_2023.pdf", "factscore_2023.pdf", "finetuning_new_knowledge_2024.pdf",
  "hallucination_survey_ji_2023.pdf", "rag_lewis_2020.pdf", "selfcheckgpt_2023.pdf", "truthfulqa_2022.pdf",
]);

function Progress({ steps, expected, queue, status, elapsed }:
  { steps: string[]; expected: string[]; queue: number; status: string; elapsed: number }) {
  const [now, setNow] = useState(elapsed);
  useEffect(() => { setNow(elapsed); const t = setInterval(() => setNow((x) => x + 1), 1000); return () => clearInterval(t); }, [elapsed]);
  return (
    <section className="rounded-lg bg-paper p-6" aria-live="polite">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">{status === "queued" ? `Waiting in queue (${queue} ahead)…` : "Running the pipeline"}</h2>
        <span className="font-medium tabular-nums text-sm text-muted">{Math.round(now)} s</span>
      </div>
      <ol className="mt-4 space-y-2.5">
        {expected.map((s, i) => {
          const done = steps.length > i + 1;
          const active = steps.length === i + 1;
          const optional = s.startsWith("Correcting");
          return (
            <li key={s} className="flex items-center gap-3 text-sm">
              <span className={`grid h-6 w-6 place-items-center rounded-full text-xs font-bold ${
                done ? "bg-verified text-white" : active ? "bg-mark text-ink" : "bg-line text-muted"}`}>
                {done ? "✓" : i + 1}
              </span>
              <span className={done ? "text-muted" : active ? "font-medium" : "text-muted"}>
                {s}{optional && <span className="ml-1 text-xs">(only if weak claims are found)</span>}
              </span>
              {active && <span className="pulse-dot h-2 w-2 rounded-full bg-ink" />}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/* ------------------------------------------------------------------ results */

function Result({ report, jobId, elapsed }: { report: Report; jobId: string; elapsed: number }) {
  const [showOriginal, setShowOriginal] = useState(false);
  const [activeSid, setActiveSid] = useState<string | null>(null);
  const corrected = !!report.revised_answer;
  const useRevised = corrected && !showOriginal;
  const claims = useRevised ? report.revised_claims : report.claims;
  const stats = (useRevised ? report.summary.revised : report.summary.original) ?? report.summary.original;

  return (
    <div className="space-y-6">
      <section className="border-t-2 border-ink pt-8">
        <h2 className="font-display text-3xl font-bold tracking-tight sm:text-4xl">
          {stats.n_claims ? `${stats.verified} of ${stats.n_claims} claims verified` : "No claims to check"}
        </h2>
        <div className="mt-5"><VerdictBar stats={stats} /></div>
        <div className="mt-7 grid grid-cols-2 gap-6 lg:grid-cols-4">
        <Stat label="Hallucination rate" value={pct(stats.hallucination_rate)}
              hint={corrected ? `was ${pct(report.summary.original.hallucination_rate)} before correction` : "unsupported + contradicted"} />
        <Stat label="Mean confidence" value={stats.mean_confidence.toFixed(2)} />
        <Stat label="Citation accuracy" value={pct(stats.citation_accuracy)} hint="cited passage supports claim" />
        <Stat label="Time" value={`${Math.round(elapsed)} s`} hint={`${report.evidence.length} sources`} />
        </div>
      </section>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-6">
          <section>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="label">{useRevised ? "Answer · corrected" : "Answer"}</h2>
              <div className="flex gap-2">
                {corrected && (
                  <button className="btn-ghost !px-3 !py-1 text-xs" onClick={() => setShowOriginal(!showOriginal)}>
                    {showOriginal ? "Show corrected" : "Show original"}
                  </button>
                )}
                <a className="btn-ghost !px-3 !py-1 text-xs" href={api.reportUrl(jobId)} download="veritas_report.md">Download report</a>
              </div>
            </div>
            <AnswerText text={useRevised ? report.revised_answer! : report.answer} activeSid={activeSid} onCite={setActiveSid} />
            {report.lay_summary && (
              <div className="mt-5 rounded-md bg-mark-soft p-4 text-sm leading-relaxed">
                <div className="label mb-1 !text-ink">Plain-language summary</div>{report.lay_summary}
              </div>
            )}
          </section>

          {report.conflicts.length > 0 && (
            <section className="card border-uncertain/40 p-5">
              <h2 className="label !text-uncertain">Conflicting evidence</h2>
              <ul className="mt-3 space-y-3">
                {report.conflicts.map((c, i) => (
                  <li key={i} className="text-sm">
                    <p className="font-medium">{c.claim}</p>
                    <p className="mt-1 text-muted">Supported by <Cite sid={c.support_sid} onClick={setActiveSid} /> {c.support_doc} ·
                      contradicted by <Cite sid={c.contradict_sid} onClick={setActiveSid} /> {c.contradict_doc}</p>
                    {c.explanation && <p className="mt-1.5 leading-relaxed">{c.explanation}</p>}
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section>
            <h2 className="label mb-3">Claim-level verification</h2>
            <div className="space-y-3">
              {claims.map((c, i) => (
                <ClaimCard key={`${useRevised}-${i}`} claim={c} index={i} jobId={jobId} revised={useRevised}
                           evidence={report.evidence} onCite={setActiveSid} />
              ))}
              {claims.length === 0 && <p className="text-sm text-muted">No factual claims were found in the answer.</p>}
            </div>
          </section>
        </div>

        <aside className="space-y-3 xl:sticky xl:top-20 xl:max-h-[calc(100vh-6rem)] xl:overflow-y-auto">
          <h2 className="label">Sources</h2>
          {report.evidence.map((e) => <SourceCard key={e.sid} ev={e} active={activeSid === e.sid}
                                                  onClick={() => setActiveSid(activeSid === e.sid ? null : e.sid)} />)}
          {report.samples.length > 0 && (
            <details className="card p-4 text-sm">
              <summary className="cursor-pointer font-medium">Self-consistency samples ({report.samples.length})</summary>
              <ol className="mt-3 space-y-3 text-muted">
                {report.samples.map((s, i) => <li key={i} className="whitespace-pre-line leading-relaxed">{i + 1}. {s}</li>)}
              </ol>
            </details>
          )}
        </aside>
      </div>
    </div>
  );
}

function Cite({ sid, onClick, active }: { sid: string; onClick: (s: string) => void; active?: boolean }) {
  return (
    <button onClick={() => onClick(sid)}
            className={`mx-0.5 rounded-md px-1.5 py-px align-baseline font-medium tabular-nums text-[11px] font-medium transition ${
              active ? "bg-ink text-mark" : "bg-mark text-ink hover:bg-ink hover:text-mark"}`}>
      {sid}
    </button>
  );
}

function AnswerText({ text, activeSid, onCite }: { text: string; activeSid: string | null; onCite: (s: string) => void }) {
  const parts = useMemo(() => text.split(/(\[S\d+\])/g), [text]);
  return (
    <p className="mt-3 max-w-[72ch] whitespace-pre-line text-xl leading-[1.7]">
      {parts.map((p, i) => {
        const m = p.match(/^\[(S\d+)\]$/);
        return m ? <Cite key={i} sid={m[1]} onClick={onCite} active={activeSid === m[1]} /> : <Fragment key={i}>{p.replace(/\*\*/g, "")}</Fragment>;
      })}
    </p>
  );
}

function ClaimCard({ claim, index, jobId, revised, evidence, onCite }:
  { claim: Claim; index: number; jobId: string; revised: boolean; evidence: Evidence[]; onCite: (s: string) => void }) {
  const [open, setOpen] = useState(false);
  const [explanation, setExplanation] = useState<string | null>(claim.explanation);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const v = VERDICT[claim.label];
  const best = evidence.find((e) => e.sid === claim.best_source);

  async function explain() {
    setLoading(true); setErr(null);
    try { setExplanation((await api.explain(jobId, index, revised)).explanation); }
    catch (e) { setErr((e as Error).message); }
    finally { setLoading(false); }
  }

  return (
    <article className="card overflow-hidden">
      <button className="flex w-full items-start gap-3 p-4 text-left" onClick={() => setOpen(!open)} aria-expanded={open}>
        <VerdictBadge label={claim.label} />
        <span className="flex-1 text-[15px] leading-snug">{claim.text}</span>
        <span className={`font-display text-lg font-bold tabular-nums ${v.fg}`}>{claim.confidence.toFixed(2)}</span>
        <span className={`mt-1 text-muted transition ${open ? "rotate-180" : ""}`} aria-hidden>⌄</span>
      </button>
      <div className="grid gap-x-6 gap-y-2 border-t border-line/70 bg-paper/50 px-4 py-3 text-xs sm:grid-cols-3">
        <div><span className="label">Evidence (NLI)</span><Meter value={claim.entail} color="bg-verified" label="entailment" /></div>
        <div><span className="label">Self-consistency</span>
          {claim.consistency == null ? <div className="pt-0.5 text-muted">not computed (fast mode)</div>
            : <Meter value={claim.consistency} color="bg-ink" label="consistency" />}</div>
        <div><span className="label">Contradiction</span><Meter value={claim.contradict} color="bg-unsupported" label="contradiction" /></div>
      </div>
      {open && (
        <div className="space-y-4 border-t border-line/70 px-4 py-4 text-sm">
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
            Cited: {claim.citations.length ? claim.citations.map((s) => <Cite key={s} sid={s} onClick={onCite} />) : "none"}
            {claim.citation_correct === true && <span className="text-verified">· citation supports the claim</span>}
            {claim.citation_correct === false && <span className="text-unsupported">· cited passage does not support it</span>}
          </div>
          {best && (
            <blockquote className="rounded-md bg-mark-soft px-4 py-3 leading-relaxed">
              <div className="label mb-1">Best evidence · {best.sid} · {best.chunk.doc_name}, p.{best.chunk.page}</div>
              {best.chunk.text}
            </blockquote>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead><tr className="text-left text-muted"><th className="py-1 font-medium">Source</th><th>Entail</th><th>Neutral</th><th>Contradict</th></tr></thead>
              <tbody className="font-medium tabular-nums tabular-nums">
                {Object.entries(claim.per_source).map(([sid, p]) => (
                  <tr key={sid} className={sid === claim.best_source ? "font-semibold" : ""}>
                    <td className="py-0.5">{sid}</td><td>{p.entail.toFixed(2)}</td><td>{p.neutral.toFixed(2)}</td><td>{p.contradict.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {explanation ? (
            <div className="rounded-md bg-ink/5 p-3 leading-relaxed whitespace-pre-line"><div className="label mb-1">Why this verdict</div>{explanation}</div>
          ) : (
            <button className="btn-ghost !py-1.5 text-xs" onClick={explain} disabled={loading}>
              {loading ? <><Spinner /> Explaining…</> : "Explain this verdict"}
            </button>
          )}
          {err && <ErrorBox message={err} />}
        </div>
      )}
    </article>
  );
}

function SourceCard({ ev, active, onClick }: { ev: Evidence; active: boolean; onClick: () => void }) {
  return (
    <button onClick={onClick}
            className={`card block w-full p-4 text-left text-sm transition ${active ? "!border-ink !bg-mark-soft" : "hover:border-ink"}`}>
      <div className="flex items-center gap-2">
        <span className={`rounded-md px-1.5 py-px font-medium tabular-nums text-[11px] font-semibold ${active ? "bg-ink text-mark" : "bg-mark"}`}>{ev.sid}</span>
        <span className="truncate font-medium">{ev.chunk.doc_name}</span>
        <span className="ml-auto shrink-0 text-xs text-muted">p.{ev.chunk.page}</span>
      </div>
      <p className={`mt-2 leading-relaxed text-muted ${active ? "" : "line-clamp-3"}`}>{ev.chunk.text}</p>
      <div className="mt-2 font-medium tabular-nums text-[11px] text-muted">
        similarity {ev.dense_score.toFixed(2)}{ev.rerank_score != null && ` · re-rank ${ev.rerank_score.toFixed(1)}`}
      </div>
    </button>
  );
}
