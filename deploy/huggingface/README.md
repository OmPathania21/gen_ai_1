---
title: VERITAS API
emoji: ✅
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
preload_from_hub:
  - sentence-transformers/all-MiniLM-L6-v2
  - cross-encoder/ms-marco-MiniLM-L-6-v2
  - MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
---

Backend of VERITAS: answers questions from uploaded documents and checks every claim against them.

Settings needed: secret `GROQ_API_KEY`, variable `FRONTEND_ORIGINS` (the website's address).
