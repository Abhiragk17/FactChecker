# LLM-Powered Fact Checker

Lightweight Retrieval-Augmented Generation (RAG) pipeline that extracts claims from short news or social media posts, retrieves matching evidence from a verified-fact base stored in Weaviate, and asks Gemini to classify each claim as ✅ True, ❌ False, or 🤷 Unverifiable.

## Features

- **Claim extraction** with spaCy heuristics.
- **Trusted fact base** of 40 PIB-style government statements (`data/verified_facts.csv`).
- **Chunking + embeddings** via `sentence-transformers` (`all-MiniLM-L6-v2`).
- **Vector storage** in an embedded Weaviate instance for fast similarity search.
- **LLM comparison** powered by Gemini (configurable model name).
- **CLI + Streamlit UI** for interactive fact checking.

## Quickstart

1. **Setup environment**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. **Configure environment**

   Create `.env` (or set shell vars):

   ```
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

3. **Ingest verified facts**

   ```bash
   python scripts/ingest_facts.py --data-file data/verified_facts.csv
   ```

   This spins up embedded Weaviate, recreates the `VerifiedFact` class, embeds every chunk, and stores it with metadata.

4. **Run the CLI**

   ```bash
   python main.py --text "The Indian government has announced free electricity to all farmers starting July 2025."
   ```

   Example output:

   ```json
   [
     {
       "claim": "The Indian government has announced free electricity to all farmers starting July 2025.",
       "verdict": "Unverifiable",
       "reasoning": "No retrieved statement confirms the start date or scope.",
       "evidence": [
         "MNRE expanded PM-KUSUM solar feeder program for small farmers in FY 2024-25."
       ],
       "confidence": 0.41
     }
   ]
   ```

5. **(Optional) Launch Streamlit UI**

   ```bash
   streamlit run app.py
   ```

## Project Layout

```
.
├── app.py                     # Streamlit interface
├── data/verified_facts.csv    # Seed facts (40 rows)
├── main.py                    # Typer CLI entrypoint
├── scripts/ingest_facts.py    # CSV -> embeddings -> Weaviate
├── src/fact_checker/          # Core package
│   ├── claim_extractor.py
│   ├── config.py
│   ├── llm.py
│   ├── pipeline.py
│   └── retriever.py
└── tests/
    └── test_claim_extractor.py
```

## Configuration

| Variable            | Default             | Description                                  |
|---------------------|---------------------|----------------------------------------------|
| `GEMINI_API_KEY`    | _required_          | Google Generative AI key                     |
| `GEMINI_MODEL`      | `gemini-2.5-flash`  | Model used for verdict reasoning             |
| `WEAVIATE_PORT`     | `8079`              | Port for embedded server (if using network)  |
| `FACT_CLASS`        | `VerifiedFact`      | Weaviate class name                          |

Defaults live in `src/fact_checker/config.py` and can be overridden via env vars or CLI flags.

## Version Control & Large Files (Important) ⚠️

- This repository may include local model snapshots (for test/debugging) under `my_models/` and a virtual environment directory such as `venv/` or `.venv/`. These directories are large and often environment-specific.
- A `.gitignore` has been added to avoid committing local virtual environments, model snapshots, and other temporary or large items. Please ensure sensitive values such as API keys are stored in environment variables or a `.env` file that remains excluded from version control.

Common items ignored by `.gitignore`:
- `venv/`, `.venv/`, `my_models/`, `.env`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.DS_Store`.

If you need to share a model snapshot or dataset, use a release or separate data storage (e.g., cloud object store) and reference it in your documentation rather than committing large files to the repo.

## Development Notes

- The ingestion script intentionally recreates the Weaviate class to keep experiments deterministic. Comment out `client.schema.delete_class` if you want to append instead.
- Gemini responses are coerced into JSON; if the API returns Markdown, the parser strips fencing and retries.
- Streamlit UI exposes a feedback switch to simulate “Was this helpful?” logging.

## Testing

```
pytest
```
Tip: If you use a virtual environment, activate it first before running `pytest` so your interpreter and dependencies match what's declared in `requirements.txt`.

The included unit test covers claim extraction heuristics. Add more tests around retrieval or the LLM stub as needed.

## Next Steps

- Expand the trusted fact dataset via PIB RSS scraping.
- Add background tasks to refresh embeddings on a cadence.
- Plug in a local open-source LLM (e.g., `llama.cpp`) for air-gapped deployments.

