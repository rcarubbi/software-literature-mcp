# Software Literature MCP

Local MCP server for indexing and searching technical books (PDF/EPUB) with hybrid semantic and full-text search. Source books remain on your machine. The prebuilt index is included in this repository; new text sent for embeddings goes to your configured provider.

The prebuilt local index is stored at `data/index.sqlite3` with Git LFS. Install Git LFS before cloning (`git lfs install`); regular clone then downloads the index. When this database is present, the server defaults to its local FastEmbed model and bundled index, so searching does not require reindexing. `LITERATURE_DATA_DIRECTORY` can override the index location.

## Requirements

- Python 3.11+
- An OpenAI-compatible embeddings API, or the optional local FastEmbed backend
- Provider API key (only for an API-backed embedding provider)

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

Put PDF/EPUB files under `~/Books` (or configure `BOOKS_DIRECTORY`). Set `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, and `EMBEDDING_MODEL` for your provider. Defaults target OpenCode Console and `text-embedding-3-small`.

For no-API-cost local embeddings, set `EMBEDDING_PROVIDER=local`. FastEmbed downloads `BAAI/bge-small-en-v1.5` on first use and runs it on your machine; book text is not sent to an embedding API. Use a separate data directory because each model produces incompatible vectors.

For OpenCode Console users, the server can read the `opencode` key from OpenCode's `auth.json` on Windows or macOS/Linux. Alternatively, set `OPENCODE_API_KEY`. For other providers, use `EMBEDDING_API_KEY`; optionally set `OPENCODE_AUTH_PROVIDER` and `OPENCODE_AUTH_FILE` if using a compatible OpenCode auth entry.

Google Gemini's OpenAI-compatible embeddings endpoint works with `gemini-embedding-001`:

```text
EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
EMBEDDING_MODEL=gemini-embedding-001
OPENCODE_AUTH_PROVIDER=google
EMBEDDING_PRICE_PER_MILLION_TOKENS=0
```

Google's free tier has rate limits and may use submitted content to improve its products. Check current terms and quotas before indexing; reduce `EMBEDDING_BATCH_SIZE` (for example, to `16`) to stay below token-per-minute limits. Provider quotas can stop a run before the library is complete.

The local backend avoids cloud rate limits and data sharing.

Example PowerShell:

```powershell
$env:BOOKS_DIRECTORY = "$HOME\Books"
$env:EMBEDDING_BASE_URL = "https://opencode.ai/inference/openai/v1"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:EMBEDDING_API_KEY = "your-provider-key"
```

Do not commit API keys. Any text submitted for indexing or search is sent to the configured provider for embedding; review that provider's privacy and pricing terms.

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
- `index_books(action="status")`: show indexed books.
- `index_books(action="execute", confirm_cost=true, max_cost_usd=...)`: index only if the estimate is within the explicitly supplied ceiling.
- `search_books(query, top_k=8, book=...)`: hybrid semantic/full-text search with book, source path, page/chapter, and excerpts.

## OpenCode skill

The reusable skill is in `skills/software-literature/SKILL.md`. Copy it to your
OpenCode skills directory (for example,
`~/.config/opencode/skills/software-literature/SKILL.md`) to have OpenCode use
the indexed books during software-development work. Ensure the MCP server name
is `software-literature`, so the skill's tool reference resolves correctly.

Cost estimate uses `EMBEDDING_PRICE_PER_MILLION_TOKENS` (default `$0.02`, OpenCode Console `text-embedding-3-small`). Set it to your provider's price; set to `0` for a free/local endpoint. The ceiling is a guard, not a guarantee of provider billing.

When a bundled `data/index.sqlite3` exists, the server uses it; otherwise the index defaults to the OS user data directory. Override with `LITERATURE_DATA_DIRECTORY`. An index is tied to its embedding provider and model; use a separate data directory when changing either.

`EMBEDDING_PROVIDER` is `openai-compatible` (default) or `local`. `EMBEDDING_BATCH_SIZE` controls the number of chunks per embedding batch (default `32`).

## Test

```bash
python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
