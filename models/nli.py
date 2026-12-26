"""NLI verifier (DeBERTa-v3): does a passage entail, contradict or say nothing about a claim?"""

from backend.veritas.config import settings


class NLI:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        # A GPU (NVIDIA CUDA or Apple-silicon MPS) is ~6x faster than CPU for this model (same outputs)
        device = device or settings.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        name = model_name or settings.nli_model
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self.device = device
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.idx = {"entail": labels["entailment"], "neutral": labels["neutral"], "contradict": labels["contradiction"]}
        self._cache: dict[tuple[str, str], dict] = {}

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict]:
        # length-sorted batches: short windows are not padded to the length of whole passages
        todo = sorted((p for p in dict.fromkeys(pairs) if p not in self._cache), key=lambda p: len(p[0]) + len(p[1]))
        if todo:
            self._cache.update(zip(todo, self.score(todo, batch_size)))
        return [self._cache[p] for p in pairs]

    def score(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict]:
        """Run the model on every pair, without the cache."""
        out = []
        for i in range(0, len(pairs), batch_size):
            part = pairs[i:i + batch_size]
            enc = self.tok([p for p, _ in part], [h for _, h in part], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
            out += [{k: pr[i] for k, i in self.idx.items()} for pr in probs]
        return out


_shared: NLI | None = None


def get_nli() -> NLI:
    """The verifier shared by the whole process, loaded on first use."""
    global _shared
    if _shared is None:
        _shared = NLI()
    return _shared


def use_nli(nli: NLI) -> None:
    """Replace the shared verifier (the Hugging Face deployment uses one that runs on a borrowed GPU)."""
    global _shared
    _shared = nli
