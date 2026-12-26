import { useCallback, useEffect, useState } from "react";
import { api, type Info } from "./api";
import Home from "./pages/Home";
import Ask from "./pages/Ask";
import PromptLab from "./pages/PromptLab";
import Evaluation from "./pages/Evaluation";

const PAGES = [
  { id: "home", label: "Home" },
  { id: "ask", label: "Workspace" },
  { id: "prompts", label: "Prompt Lab" },
  { id: "evaluation", label: "Evaluation" },
] as const;
type PageId = (typeof PAGES)[number]["id"];

const readHash = (): PageId => {
  const h = window.location.hash.replace("#/", "").split("?")[0] as PageId;
  return PAGES.some((p) => p.id === h) ? h : "home";
};

export default function App() {
  const [page, setPage] = useState<PageId>(readHash);
  const [info, setInfo] = useState<Info | null>(null);
  const [offline, setOffline] = useState(false);

  const refreshInfo = useCallback(() => {
    api.info().then((i) => { setInfo(i); setOffline(false); }).catch(() => setOffline(true));
  }, []);

  useEffect(() => {
    refreshInfo();
    const onHash = () => { setPage(readHash()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, [refreshInfo]);

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-20 bg-ink text-white">
        <div className="gutter flex h-16 items-center justify-between gap-3">
          <a href="#/home" aria-label="VERITAS home" className="flex shrink-0 items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <span className="hidden font-display text-xl font-bold sm:inline">VERITAS</span>
          </a>
          <nav className="flex h-full gap-4 sm:gap-7">
            {PAGES.map((p) => (
              <a key={p.id} href={`#/${p.id}`} aria-current={page === p.id ? "page" : undefined}
                 className={`items-center whitespace-nowrap border-b-4 border-t-4 border-t-transparent text-sm font-medium transition ${
                   p.id === "home" ? "hidden sm:flex" : "flex"} ${
                   page === p.id ? "border-b-mark text-white" : "border-b-transparent text-mist hover:text-white"}`}>
                {p.label}
              </a>
            ))}
          </nav>
        </div>
      </header>

      <main className="flex w-full flex-1 flex-col">
        {offline && page !== "home" && (
          <div className="gutter bg-unsupported-soft py-3 text-sm text-unsupported">
            Cannot reach the VERITAS server. Start it with <code className="font-mono">./start.sh</code>, then reload this page.
          </div>
        )}
        {page === "home" && <Home info={info} />}
        {page === "ask" && <Ask info={info} onLibraryChange={refreshInfo} />}
        {page === "prompts" && <PromptLab collection="default" />}
        {page === "evaluation" && <Evaluation />}
      </main>
    </div>
  );
}
