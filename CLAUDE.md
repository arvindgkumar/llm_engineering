# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A personal fork of Ed Donner's "LLM Engineering" Udemy course (`upstream` = github.com/ed-donner/llm_engineering, `origin` = the user's fork). It is an 8-week sequence of Jupyter notebooks (`weekN/dayN.ipynb`) plus supporting Python modules. Work happens on the `dev` branch; course updates are pulled from `upstream` and committed as "Update weekN from course repo". When adapting a course notebook (e.g. to a different LLM provider), the user keeps the original and adds a sibling copy such as `week2/day1_for_deepseek.ipynb`.

## Environment & commands

- Python 3.12 managed by **uv** (`pyproject.toml`, `uv.lock`, `.venv/`). There is no system `python` on PATH: use `uv run <script>` or `.venv/Scripts/python.exe`.
- Install / sync deps: `uv sync`; add a package: `uv add <pkg>`.
- Notebooks run in the `.venv` kernel. To edit `.ipynb` files programmatically, use `.venv/Scripts/python.exe` with `json`/`nbformat`.
- API keys live in `.env` at the repo root and are loaded with `load_dotenv(override=True)`. The keys present include `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY` and `OPENROUTER_API_KEY`. Never read or print `.env` contents.
- Environment diagnostics: `setup/diagnostics.py` / `setup/diagnostics.ipynb`; troubleshooting in `setup/troubleshooting.ipynb`.
- There is no test suite, lint config or build step. The only "tests" are the week 5 RAG evaluation scripts (below).

## Architecture conventions

- **One OpenAI client, many providers.** Notebooks use the `openai` SDK for every provider by changing `base_url` (Anthropic `https://api.anthropic.com/v1/`, Gemini `https://generativelanguage.googleapis.com/v1beta/openai/`, DeepSeek `https://api.deepseek.com`, Ollama `http://localhost:11434/v1`, etc.). Follow this pattern rather than adding provider-specific SDKs.
- **Imports are relative to the week folder.** Modules like `scraper.py`, `agents/`, `pricer/`, `implementation/` are imported as top-level packages (`from scraper import ...`, `from agents.planning_agent import ...`), so scripts and notebooks must be run with the week directory as the working directory (e.g. `cd week8 && uv run price_is_right.py`).
- **UIs are Gradio** (`gradio<6`), launched with `.launch()` from notebooks or scripts.
- Notebooks freely use global variables (for example `system_message`) that later cells redefine. This is intentional course style.

## Big-picture project flow

- **Week 1–2:** prompting basics, `scraper.py` (`fetch_website_contents`, `fetch_website_links` using requests + BeautifulSoup, truncated to 2,000 chars), multi-model chat and Gradio apps.
- **Week 3:** HuggingFace / open-source models, mostly run on Google Colab (GPU).
- **Week 4:** code-generation tooling (`styles.py`, `system_info.py`).
- **Week 5 — RAG over `knowledge-base/` ("Insurellm"):**
  - `implementation/ingest.py` chunks the knowledge base into a Chroma DB at `week5/vector_db`; `implementation/answer.py` exposes `answer_question(question, history)`. `pro_implementation/` is an advanced variant with the same interface.
  - `app.py` is the Gradio chat UI; `evaluator.py` is a Gradio dashboard over `evaluation/eval.py` (MRR / nDCG / coverage plus LLM-judged answer scores against `evaluation/tests.jsonl`).
  - Run from `week5/`: `uv run implementation/ingest.py`, `uv run app.py`, `uv run evaluator.py`, or evaluate one test case with `uv run evaluation/eval.py <test_number>`.
- **Week 6–7 — product price prediction:** `pricer/` packages (items, loaders, preprocessor, evaluator, deep_neural_network) build datasets and baselines, then fine-tune frontier and open-source models (week 7 is on Colab).
- **Week 8 — autonomous "deal hunting" agent system:** `agents/` contains `Agent` subclasses (scanner, frontier/RAG, specialist (a Modal-hosted fine-tuned model), neural-network, ensemble, messaging, planning / autonomous planning). `deal_agent_framework.py` (`DealAgentFramework`) wires them together with a Chroma product DB and persists found deals to `memory.json`. `price_is_right.py` is the Gradio front end. `pricer_service*.py` / `pricer_ephemeral.py` deploy the specialist model to Modal (requires `modal` auth and a `huggingface-secret`).
- `guides/` contains standalone tutorial notebooks (Python, git, async, APIs/Ollama, etc.); `extras/` contains community and trading examples.
