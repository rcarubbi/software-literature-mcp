# Software Literature MCP

Local MCP server for indexing and searching technical books (PDF/EPUB) with hybrid semantic and full-text search. Source books remain on your machine. The repository includes a prebuilt index of 29 well-known software books, including *Clean Architecture*, *Clean Code*, *Design Patterns*, *Designing Data-Intensive Applications*, *Domain-Driven Design*, and *Refactoring*.

The index is stored at `data/index.sqlite3` with Git LFS. Install Git LFS before cloning (`git lfs install`); a regular clone then downloads it. On first run, the server copies this bundled index to the user's writable data directory and searches it with the matching local FastEmbed model—no reindexing needed. `LITERATURE_DATA_DIRECTORY` can override the writable index location.

## Requirements

- Python 3.11+
- Python packages from `requirements.txt`
- An API key only if indexing with a hosted embeddings provider

## Install

```bash
git clone https://github.com/rcarubbi/software-literature-mcp.git
cd software-literature-mcp
python -m venv .venv
```

Activate the virtual environment, then:

```bash
python -m pip install -r requirements.txt
```

## Index your own books

Put PDF/EPUB files under `~/Books` or set `BOOKS_DIRECTORY`. The server can add your books to a separate index; do not point `LITERATURE_DATA_DIRECTORY` at the tracked `data/` directory. Each index is tied to its embedding provider and model, so use a different data directory when changing them.

### Local (private, no API charge)

FastEmbed downloads `BAAI/bge-small-en-v1.5` on first use and runs locally. Book text is not sent to an embedding service.

```powershell
$env:BOOKS_DIRECTORY = "$HOME\Books"
$env:LITERATURE_DATA_DIRECTORY = "$HOME\.local\share\software-literature-mcp\my-library"
$env:EMBEDDING_PROVIDER = "local"
$env:EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
```

### OpenAI

```powershell
$env:LITERATURE_DATA_DIRECTORY = "$HOME\.local\share\software-literature-mcp\my-openai-library"
$env:EMBEDDING_PROVIDER = "openai-compatible"
$env:EMBEDDING_BASE_URL = "https://api.openai.com/v1"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:EMBEDDING_API_KEY = "your-openai-api-key"
```

### Google Gemini

Gemini's OpenAI-compatible endpoint works with the same API backend:

```powershell
$env:LITERATURE_DATA_DIRECTORY = "$HOME\.local\share\software-literature-mcp\my-gemini-library"
$env:EMBEDDING_PROVIDER = "openai-compatible"
$env:EMBEDDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:EMBEDDING_MODEL = "gemini-embedding-001"
$env:EMBEDDING_API_KEY = "your-gemini-api-key"
```

### OpenCode Console

```powershell
$env:LITERATURE_DATA_DIRECTORY = "$HOME\.local\share\software-literature-mcp\my-opencode-library"
$env:EMBEDDING_PROVIDER = "openai-compatible"
$env:EMBEDDING_BASE_URL = "https://opencode.ai/inference/openai/v1"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
```

Set `OPENCODE_API_KEY`, or let the server read the OpenCode provider credential from `auth.json`.

Any provider with an OpenAI-compatible embeddings endpoint can use this backend by setting its URL, model, and API key. `EMBEDDING_URL` can override the default `{EMBEDDING_BASE_URL}/embeddings` path. `EMBEDDING_API_KEY_HEADER` and `EMBEDDING_API_KEY_PREFIX` customize authentication headers; `EMBEDDING_EXTRA_PARAMS` adds provider-specific JSON request parameters (for example, dimensions). Native APIs with a different request/response format need a provider adapter; they are not automatically compatible.

The `index_books` tool can estimate, index, and report status for your library. Run an estimate first, then execute with an explicit cost ceiling. Batch size is configurable with `EMBEDDING_BATCH_SIZE`. Keep API keys out of committed files. Hosted providers receive text for embedding; review their pricing, quotas, and data-use terms.

## OpenCode MCP configuration

Add a server entry to your OpenCode config (`opencode.json`), adjusting paths and environment variables:

```json
{
  "mcp": {
    "software-literature": {
      "type": "local",
      "command": ["C:\\path\\to\\software-literature-mcp\\.venv\\Scripts\\python.exe", "C:\\path\\to\\software-literature-mcp\\server.py"],
      "environment": {
        "BOOKS_DIRECTORY": "C:\\Users\\you\\Books",
        "EMBEDDING_PROVIDER": "local",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5"
      },
      "timeout": {
        "execution": 3600000
      }
    }
  }
}
```

On macOS/Linux, set `command` to the venv Python executable and server path, and use your books directory. Keep secrets in the process environment rather than this config file.

The one-hour execution timeout lets OpenCode finish local extraction for large libraries before returning an estimate. OpenCode timeouts use milliseconds; see its [MCP timeout docs](https://opencode.ai/docs/mcp-servers/#timeouts).

## Tools

- `index_books(action="estimate")`: extract books locally and estimate token count/cost; does not call the embedding API.
- `index_books(action="status")`: show indexed books, provider/model, total indexed chunks, and indexed paths whose source files are missing. Checks indexed paths only; does not extract or embed.
- `index_books(action="remove", book="relative/path.pdf")`: preview removal from the index. Confirm with `confirm_remove=true`; the source file is never deleted.
- `index_books(action="execute", confirm_cost=true, max_cost_usd=...)`: index only if the estimate is within the explicitly supplied ceiling.
- `search_books(query, top_k=8, book=...)`: hybrid semantic/full-text search with book, source path, page/chapter, and excerpts. Contents, indexes, and glossaries remain searchable but rank below substantive passages.

## OpenCode skill

The reusable skill is in `skills/software-literature/SKILL.md`. Copy it to your
OpenCode skills directory (for example,
`~/.config/opencode/skills/software-literature/SKILL.md`) to have OpenCode use
the indexed books during software-development work. Ensure the MCP server name
is `software-literature`, so the skill's tool reference resolves correctly.

Cost estimate uses `EMBEDDING_PRICE_PER_MILLION_TOKENS` (default `$0` for local embeddings; `$0.02` for the OpenCode-compatible API default). Set it to your provider's price. The ceiling is a guard, not a guarantee of provider billing.

The bundled index is copied to the OS user data directory on first run; `LITERATURE_DATA_DIRECTORY` overrides the writable location. An index is tied to its embedding provider and model; use a separate data directory when changing either.

`EMBEDDING_PROVIDER` is `local` for FastEmbed or `openai-compatible` for hosted compatible APIs. `EMBEDDING_BATCH_SIZE` controls the number of chunks per embedding batch (default `32`).

## Test

```bash
python -m unittest discover -s tests -v
```

## Search relevance evaluation

Run the manually judged query set against the configured index and embedding model:

```bash
python -m evaluation.evaluate_search --top-k 8
```

Compare the same judged passages using the manual English query variants:

```bash
python -m evaluation.evaluate_search --top-k 8 --query-field query_en
```

Run only the separately curated validation cases:

```bash
python -m evaluation.evaluate_search --top-k 8 --split validation
```

The report includes hit@1, precision@k, recall@k, reciprocal rank, per-language
metrics, and each query's relevant-result position. Cases judge passage text
with a distinctive `text_contains` phrase rather than counting every chunk in
a relevant chapter. English cases use the same text in both query fields;
Portuguese cases use a manually written English translation for comparison.
New cases default to the development split; validation cases are separately
curated and should not be used to tune ranking. These remain curated challenges,
not production query logs. Update `evaluation/search_cases.json` when the bundled
index changes.

## License

MIT. See [LICENSE](LICENSE).
