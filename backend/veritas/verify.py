"""Phase 4b: NLI evidence verification + self-consistency.

NLI (natural language inference): a DeBERTa-v3 transformer encoder fine-tuned
on MNLI/FEVER/ANLI reads (premise, hypothesis) and outputs
P(entailment), P(neutral), P(contradiction).

- Evidence check:   premise = retrieved passage,  hypothesis = claim
- Self-consistency: premise = re-sampled answer,  hypothesis = claim
  (SelfCheckGPT-NLI: a claim the model believes will reappear in independent
  samples; a hallucinated one usually will not.)
"""

from models.nli import NLI

from .claims import Claim
from .config import settings
from .ingest import split_sentences
from .report import ClaimResult
from .retrieve import Evidence
from .scoring import confidence_score, verdict


def premises(text: str) -> list[str]:
    """The whole passage plus overlapping sentence windows (SummaC-style, Laban et al. 2022).
    Specific facts are judged best against the 1-3 sentences that state them; claims that
    summarise a passage are judged best against the whole passage. We keep the best match."""
    n, stride = settings.nli_window_sentences, settings.nli_window_stride
    sents = split_sentences(text)
    if n <= 0 or len(sents) <= n:
        return [text]
    return [text] + [" ".join(sents[i:i + n]) for i in range(0, len(sents) - n + 1, stride)]


def verify_claims(nli: NLI, claims: list[Claim], evidence: list[Evidence],
                  samples: list[str] | None = None) -> list[ClaimResult]:
    if not claims:
        return []
    samples = samples or []
    by_sid = {e.sid: e for e in evidence}

    # stage 1 (cheap): every claim against every whole passage, plus every self-consistency sample
    whole = nli.predict([(e.chunk.text, c.text) for c in claims for e in evidence])
    sm_pairs = [(s, c.text) for c in claims for s in samples]
    sm_probs = nli.predict(sm_pairs) if sm_pairs else []
    per_sources = [{e.sid: whole[ci * len(evidence) + ei] for ei, e in enumerate(evidence)} for ci in range(len(claims))]

    # stage 2 (precise): sentence windows, only for the passages a claim cites plus its best whole-passage matches
    top = settings.nli_window_top or len(evidence)
    focus = [sorted({s for s in c.citations if s in by_sid} | set(sorted(ps, key=lambda s: -ps[s]["entail"])[:top]))
             for c, ps in zip(claims, per_sources)]
    win_pairs = [(w, c.text) for c, sids in zip(claims, focus) for sid in sids for w in premises(by_sid[sid].chunk.text)[1:]]
    win_probs = iter(nli.predict(win_pairs)) if win_pairs else iter(())
    for c, sids, ps in zip(claims, focus, per_sources):
        for sid in sids:
            for _ in premises(by_sid[sid].chunk.text)[1:]:
                p = next(win_probs)
                if p["entail"] > ps[sid]["entail"]:
                    ps[sid] = p

    results = []
    for ci, claim in enumerate(claims):
        per_source = per_sources[ci]
        best_sid = max(per_source, key=lambda s: per_source[s]["entail"])
        best = per_source[best_sid]
        # If a passage clearly supports the claim, judge it by that passage: other passages that merely
        # omit the fact are often scored "contradiction" by NLI. Genuine cross-document disagreement is
        # still caught by find_conflicts(). With no supporting passage, any contradiction counts.
        contradict = (best["contradict"] if best["entail"] >= 0.5
                      else max(p["contradict"] for p in per_source.values()))

        cited = [s for s in claim.citations if s in by_sid]
        citation_correct = any(per_source[s]["entail"] >= 0.5 for s in cited) if cited else None

        consistency = None
        if samples:
            sp = sm_probs[ci * len(samples):(ci + 1) * len(samples)]
            consistency = sum(p["entail"] for p in sp) / len(sp)

        conf = confidence_score(best["entail"], contradict, consistency)
        results.append(ClaimResult(
            text=claim.text, citations=claim.citations, entail=best["entail"], neutral=best["neutral"],
            contradict=contradict, best_source=best_sid, citation_correct=citation_correct,
            consistency=consistency, confidence=conf, label=verdict(conf, best["entail"], contradict),
            per_source=per_source,
        ))
    return results
