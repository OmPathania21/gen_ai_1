"""The four models VERITAS uses. Which ones, and their settings, are in backend/veritas/config.py.

embedder  text -> vectors for search        (local)
reranker  question + passage -> relevance   (local)
nli       passage + claim -> support score  (local)
llm       writes the answers                (Groq API)

This folder holds the loading code. The weights are downloaded once by scripts/setup.py
into the Hugging Face cache, not into this project.
"""
