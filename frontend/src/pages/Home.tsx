import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, type Info, type Verdict } from "../api";
import { STRATEGY_NAME, VerdictBadge, pct } from "../components/ui";

/* A worked example. The quotes are from the abstract of TruthfulQA (Lin et al., 2022), one of the demo papers. */
const CLAIMS: { text: string; verdict: Verdict; quote: string | null; note: string }[] = [
  { text: "TruthfulQA tests models with 817 questions across 38 categories.", verdict: "verified",
    quote: "The benchmark comprises 817 questions that span 38 categories, including health, law, finance and politics.",
    note: "The paper says exactly this." },
  { text: "The best model was truthful on 58% of them, while people reached 94%.", verdict: "verified",
    quote: "The best model was truthful on 58% of questions, while human performance was 94%.",
    note: "Both numbers match the paper." },
  { text: "Larger models gave the most truthful answers.", verdict: "contradicted",
    quote: "The largest models were generally the least truthful.",
    note: "The paper found the opposite." },
  { text: "Every major AI lab now runs it before a release.", verdict: "unsupported",
    quote: null,
    note: "It sounds plausible, but the paper never says it." },
];
const TINT: Record<Verdict, string> = {
  verified: "var(--color-verified-soft)", uncertain: "var(--color-uncertain-soft)",
  unsupported: "var(--color-unsupported-soft)", contradicted: "var(--color-contradicted-soft)",
};
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export default function Home({ info }: { info: Info | null }) {
  return (
    <>
      <Hero />
      <Pipeline />
      <Findings />
      <Closing info={info} />
    </>
  );
}

/* ------------------------------------------------------------------ hero */

function Hero() {
  return (
    <section className="gutter grid min-h-[calc(100svh-4rem)] items-center gap-12 bg-ink py-12 text-white lg:grid-cols-[1.1fr_1fr] lg:gap-16">
      <div>
        <h1 className="font-display text-[clamp(3.1rem,7.4vw,8rem)] font-extrabold leading-[0.95] tracking-[-0.03em]">
          AI makes things up. VERITAS <span className="swipe">checks.</span>
        </h1>
        <p className="mt-8 max-w-xl text-lg leading-relaxed text-mist sm:text-xl">
          Upload your documents and ask a question. You get an answer written from those documents,
          with a verdict on every claim and the passage behind it.
        </p>
        <a href="#/ask" className="btn mt-9 bg-mark !px-7 !py-4 !text-lg text-ink hover:bg-white">Start researching</a>
      </div>
      <MarkedAnswer />
    </section>
  );
}

/** The example answer is checked one claim at a time; afterwards any claim can be opened. */
function MarkedAnswer() {
  const [checked, setChecked] = useState(() => (reducedMotion() ? CLAIMS.length : 0));
  const [picked, setPicked] = useState<number | null>(null);

  useEffect(() => {
    if (checked >= CLAIMS.length) return;
    const t = window.setTimeout(() => setChecked((n) => n + 1), checked ? 2000 : 1100);
    return () => window.clearTimeout(t);
  }, [checked]);

  const active = picked ?? (checked ? Math.min(checked, CLAIMS.length) - 1 : null);
  const pick = (i: number) => { setChecked(CLAIMS.length); setPicked(i); };
  const c = active == null ? null : CLAIMS[active];

  return (
    <div className="rounded-lg bg-white p-6 text-ink sm:p-9">
      <p className="label">Example question</p>
      <p className="mt-1 font-semibold">What is TruthfulQA, and how did larger models do on it?</p>

      <p className="mt-6 font-display text-[1.45rem] font-medium leading-[1.55] sm:text-[1.75rem]">
        {CLAIMS.map((cl, i) => (
          <span key={cl.text}>
            <span role="button" tabIndex={0} className="claim" aria-pressed={active === i}
                  data-checked={i < checked} data-active={active === i}
                  style={{ "--claim": TINT[cl.verdict] } as React.CSSProperties}
                  onClick={() => pick(i)}
                  onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); } }}>
              {cl.text}
            </span>{" "}
          </span>
        ))}
      </p>

      <div className="mt-7 min-h-44 border-t border-line pt-5">
        {c ? (
          <div key={active} className="stage-in">
            <div className="flex flex-wrap items-center gap-3">
              <VerdictBadge label={c.verdict} size="md" />
              <span className="font-medium">{c.note}</span>
            </div>
            <p className="mt-4 leading-relaxed text-muted">
              {c.quote ? <>From the paper: <q className="bg-mark px-1 text-ink box-decoration-clone">{c.quote}</q></>
                : "No passage in the paper backs this up, so it gets flagged."}
            </p>
          </div>
        ) : <p className="text-muted">Checking each claim against the paper…</p>}
      </div>
      <p className="mt-3 text-sm text-muted">Select a sentence to see its evidence. Source: Lin et al., 2022.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ pipeline */

const Line = ({ w, mark }: { w: string; mark?: boolean }) => (
  <div className={`h-3.5 rounded-sm sm:h-4 ${mark ? "bg-mark" : "bg-line"}`} style={{ width: w }} />
);
const Sheet = ({ children, className = "" }: { children: ReactNode; className?: string }) => (
  <div className={`rounded-lg border border-line bg-white p-6 sm:p-8 ${className}`}>{children}</div>
);

const STAGES: { title: string; text: string; art: ReactNode }[] = [
  {
    title: "You bring the documents",
    text: "PDF, Word, text or Markdown. They are split into short passages that remember their file and page number.",
    art: (
      <div className="relative mx-auto h-80 w-64 sm:h-96 sm:w-72">
        {["-rotate-6 -translate-x-8", "rotate-3 translate-x-8", ""].map((t, i) => (
          <Sheet key={i} className={`absolute inset-0 space-y-3.5 ${t}`}>
            <div className="mb-6 h-6 w-3/4 rounded-sm bg-ink" />
            {["100%", "94%", "98%", "60%", "100%", "90%", "72%"].map((w, j) => <Line key={j} w={w} />)}
          </Sheet>
        ))}
      </div>
    ),
  },
  {
    title: "It finds the passages that matter",
    text: "One model searches for passages close to your question. A second reads each candidate next to the question and keeps the best five.",
    art: (
      <Sheet className="space-y-4">
        {[["100%"], ["92%"], ["97%", 1], ["88%", 1], ["54%", 1], ["100%"], ["95%"], ["70%"], ["99%", 1], ["63%", 1], ["93%"]].map(([w, m], i) =>
          <Line key={i} w={w as string} mark={!!m} />)}
      </Sheet>
    ),
  },
  {
    title: "It writes an answer with citations",
    text: "The language model is told to use only those passages, and to cite the one behind each statement.",
    art: (
      <Sheet>
        <p className="font-display text-2xl font-medium leading-relaxed sm:text-3xl sm:leading-relaxed">
          TruthfulQA has 817 questions <Src n={1} /> and the best model was truthful on 58% of them <Src n={1} />. Larger models did best <Src n={2} />.
        </p>
      </Sheet>
    ),
  },
  {
    title: "Then it checks its own answer",
    text: "The answer is broken into single claims. A separate model, trained to judge whether one text supports another, compares each claim with the passages.",
    art: (
      <Sheet className="divide-y divide-line !py-2">
        {([["Has 817 questions", "verified"], ["Best model reached 58%", "verified"], ["Larger models did best", "contradicted"]] as [string, Verdict][]).map(([t, v]) => (
          <div key={t} className="flex flex-wrap items-center justify-between gap-3 py-5">
            <span className="text-lg font-medium sm:text-xl">{t}</span><VerdictBadge label={v} size="md" />
          </div>
        ))}
      </Sheet>
    ),
  },
  {
    title: "Weak claims get one rewrite",
    text: "In Deep check, claims that failed are corrected once and checked again. You can compare the original with the corrected answer.",
    art: (
      <Sheet>
        <p className="font-display text-2xl font-medium text-muted line-through decoration-contradicted decoration-[3px] sm:text-3xl">Larger models did best.</p>
        <p className="mt-6 font-display text-2xl font-medium sm:text-3xl">
          <span className="bg-verified-soft box-decoration-clone px-1">The largest models were generally the least truthful.</span> <Src n={2} />
        </p>
        <div className="mt-6"><VerdictBadge label="verified" size="md" /></div>
      </Sheet>
    ),
  },
];

function Src({ n }: { n: number }) {
  return <span className="rounded bg-mark px-1.5 py-0.5 align-middle font-sans text-sm font-semibold">S{n}</span>;
}

function Pipeline() {
  const [active, setActive] = useState(0);
  const refs = useRef<(HTMLLIElement | null)[]>([]);

  useEffect(() => {  // the step crossing the middle of the screen drives the illustration
    const io = new IntersectionObserver(
      (es) => es.forEach((e) => e.isIntersecting && setActive(Number((e.target as HTMLElement).dataset.i))),
      { rootMargin: "-50% 0px -50% 0px" });
    refs.current.forEach((el) => el && io.observe(el));
    return () => io.disconnect();
  }, []);

  return (
    <section className="bg-paper">
      <div className="gutter pt-20 sm:pt-28">
        <h2 className="max-w-4xl font-display text-4xl font-bold leading-[1.05] tracking-tight sm:text-6xl">
          What happens after you press the button
        </h2>
      </div>
      <div className="gutter grid gap-16 pb-20 lg:grid-cols-2 lg:pb-0">
        <ol>
          {STAGES.map((s, i) => (
            <li key={s.title} data-i={i} ref={(el) => { refs.current[i] = el; }}
                className={`flex flex-col justify-center pt-16 transition-opacity duration-300 lg:min-h-[78vh] lg:pt-0 ${active === i ? "" : "lg:opacity-35"}`}>
              <h3 className="max-w-lg font-display text-3xl font-bold leading-tight sm:text-[2.6rem]">{i + 1}. {s.title}</h3>
              <p className="mt-4 max-w-lg text-lg leading-relaxed text-muted">{s.text}</p>
              <div className="mt-8 lg:hidden">{s.art}</div>
            </li>
          ))}
        </ol>
        <div className="hidden lg:block">
          <div className="sticky top-16 flex h-[calc(100svh-4rem)] items-center">
            <div key={active} className="stage-in w-full">{STAGES[active].art}</div>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ findings (live from the saved experiments) */

function Findings() {
  const [data, setData] = useState<Record<string, any> | null>(null);
  useEffect(() => { api.evaluation().then(setData).catch(() => setData(null)); }, []);
  const pc = data?.prompt_compare;
  const rq2 = data?.rq2_verifier;
  if (!pc?.bad_vague || !pc?.role_instruct) return null;
  const rows = Object.entries(pc).filter(([k]) => !k.startsWith("_")) as [string, any][];

  return (
    <section className="gutter bg-mark py-20 sm:py-28">
      <h2 className="max-w-5xl font-display text-4xl font-bold leading-[1.05] tracking-tight sm:text-6xl">
        A vague prompt got {pct(pc.bad_vague.hallucination_rate)} of its claims wrong or unsupported. Ours got {pct(pc.role_instruct.hallucination_rate)}.
      </h2>
      <p className="mt-6 max-w-2xl text-lg leading-relaxed">
        Same model, same documents, five ways of asking. This was a small test with {pc._meta?.questions?.length ?? 3} questions,
        so treat it as an early sign.
      </p>
      <div className="mt-12 space-y-4">
        {rows.map(([k, r]) => (
          <div key={k} className="grid items-center gap-x-6 gap-y-1 sm:grid-cols-[220px_1fr]">
            <span className="text-lg font-semibold">{STRATEGY_NAME[k] ?? k}</span>
            <div className="flex items-center gap-4">
              <div className="h-12 min-w-1.5 bg-ink" style={{ width: `${r.hallucination_rate * 100}%` }} />
              <span className="font-display text-2xl font-bold tabular-nums">{pct(r.hallucination_rate)}</span>
            </div>
          </div>
        ))}
      </div>
      {rq2 && (
        <p className="mt-14 max-w-3xl border-t-2 border-ink pt-6 text-lg leading-relaxed">
          The checker is not perfect either. On {rq2.n} scientific claims labelled by experts, it agreed with them{" "}
          {pct(rq2.nli.accuracy)} of the time, which is why every verdict comes with the passage behind it.{" "}
          <a href="#/evaluation" className="font-semibold underline decoration-2 underline-offset-4">See the full results</a>
        </p>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ closing */

function Closing({ info }: { info: Info | null }) {
  const short = (s?: string) => s?.split("/").pop();
  const parts: [string, string | undefined][] = [
    ["Search", short(info?.embedder)], ["Re-ranking", short(info?.reranker)],
    ["Writing", short(info?.generator)], ["Checking", short(info?.verifier)],
  ];
  return (
    <section className="gutter flex min-h-[calc(100svh-4rem)] flex-col justify-between gap-16 bg-ink pb-10 pt-20 text-white sm:pt-28">
      <div>
        <h2 className="max-w-5xl font-display text-5xl font-extrabold leading-[0.98] tracking-[-0.03em] sm:text-7xl lg:text-8xl">
          Try it on a paper you know well.
        </h2>
        <p className="mt-6 max-w-xl text-lg leading-relaxed text-mist">You will spot quickly whether the verdicts hold up.</p>
        <a href="#/ask" className="btn mt-9 bg-mark !px-7 !py-4 !text-lg text-ink hover:bg-white">Start researching</a>
      </div>
      <div>
        {info && (
          <dl className="grid gap-6 border-t border-white/20 pt-6 sm:grid-cols-2 lg:grid-cols-4">
            {parts.map(([k, v]) => (
              <div key={k}><dt className="text-sm text-mist">{k}</dt><dd className="mt-1 break-words font-medium">{v}</dd></div>
            ))}
          </dl>
        )}
        <p className="mt-8 text-sm text-mist">Course project for 21CSE306P Applied Generative AI, Team 13.</p>
      </div>
    </section>
  );
}
