"""Starts the VERITAS backend on a free Hugging Face ZeroGPU Space.

The Space lends out a GPU for a few seconds at a time, so only the claim checker uses it.
Search and re-ranking run on the CPU. If no GPU is available (daily limit reached, queue
too long), the claim checker runs on the CPU too: slower, same results.
"""

import os

os.environ.setdefault("VERITAS_DEVICE", "cpu")

import spaces  # noqa: E402  (must be imported before torch)
import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from backend.api.main import app  # noqa: E402
from models.nli import NLI, use_nli  # noqa: E402

ON_ZERO_GPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
gpu_nli = NLI(device="cuda") if ON_ZERO_GPU else None


@spaces.GPU(duration=20)
def score_on_gpu(pairs: list[tuple[str, str]]) -> list[dict]:
    return gpu_nli.score(pairs, batch_size=32)


class SpaceNLI(NLI):
    def score(self, pairs, batch_size=16):
        if gpu_nli is not None:
            try:
                return score_on_gpu(pairs)
            except Exception as e:
                print(f"No GPU ({type(e).__name__}: {e}). Checking claims on the CPU instead.", flush=True)
        return super().score(pairs, batch_size)


use_nli(SpaceNLI(device="cpu"))


@app.get("/")
def root():
    return {"name": "VERITAS API", "docs": "/docs", "health": "/api/health"}


# Mounting a Gradio page is what switches ZeroGPU on for a custom server.
with gr.Blocks(title="VERITAS API") as page:
    gr.Markdown("The VERITAS API is running. This Space only serves the API; the website is hosted separately.")
app = gr.mount_gradio_app(app, page, path="/gradio", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
