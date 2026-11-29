# keenable-haystack

[Keenable](https://keenable.ai) web search + page fetch for
[Haystack](https://haystack.deepset.ai) 2.x, as two components:

- **`KeenableWebSearch`** — searches the web and returns `documents` +
  `links`, the same output shape as Haystack's built-in `SerperDevWebSearch` /
  `SearchApiWebSearch`, so it is drop-in for pipelines wired to those.
- **`KeenableFetcher`** — fetches a list of URLs and returns `documents` whose
  content is the page's main text as markdown (Keenable extracts it server-side,
  so you don't need a separate `LinkContentFetcher` + `HTMLToDocument` step).

**Keyless by default**: with no API key the keyless public endpoints are used.
Provide a key to use the authenticated endpoints: a key lifts the keyless hourly
cap; the per-second rate limit stays.

## Install

```bash
pip install keenable-haystack
```

## Usage

```python
from haystack_integrations.components.websearch.keenable import KeenableWebSearch
from haystack_integrations.components.fetchers.keenable import KeenableFetcher

# No key -> keyless public endpoints. Set KEENABLE_API_KEY to lift the hourly cap.
websearch = KeenableWebSearch(top_k=5)
hits = websearch.run(query="latest developments in AI agents")
print(hits["links"])

fetcher = KeenableFetcher()
pages = fetcher.run(urls=hits["links"][:2])
print(pages["documents"][0].content)
```

In a pipeline (drop-in for any web-search component):

```python
from haystack import Pipeline
from haystack.components.builders import PromptBuilder

pipe = Pipeline()
pipe.add_component("search", KeenableWebSearch(top_k=5))
pipe.add_component("prompt", PromptBuilder(template="Answer using:\n{{ documents }}"))
pipe.connect("search.documents", "prompt.documents")
```

`top_k` (constructor, 1 to 50) is sent to the API as `max_results`; fewer results
come back if fewer pages match, and leaving it unset uses the API's default count.

`KeenableWebSearch.run` accepts optional per-query filters (`site`,
`exclude_domains`, `published_after/before`, `acquired_after/before`,
`query_time`, `mode`, `objective`); blank values are not sent.

- `exclude_domains` is a list of host names to leave out; each also excludes its
  subdomains (`"yahoo.com"` covers `finance.yahoo.com`).
- `published_after/before` and `acquired_after/before` take a date (`YYYY-MM-DD`),
  an ISO 8601 timestamp, or a relative offset such as `7d`. Use `published_after`
  for recent results.
- `query_time` searches the index as it stood at a moment: pages acquired after it
  are left out. It sets no lower bound, so it is not a recency filter. It takes an
  ISO 8601 timestamp, a `YYYY-MM-DD` date, a Unix epoch, or an offset such as `7d`.

`objective` (optional, at most 1,000 characters) says what the search is for (what the
query leaves out, what earlier searches found); pass it for multi-step or ambiguous questions. Keenable ranks results by `query` and `objective` together; retrieval reads only `query`, so put the words that matter in `query`. The objective is sent to Keenable together with the query, so keep retrieved private content out of it (or do not expose `objective` to the model).

## Configuration

- **API key (optional).** `api_key=Secret.from_token(...)` / the default
  `Secret.from_env_var("KEENABLE_API_KEY", strict=False)`. Blank/unset → keyless
  public endpoints. Serializes by env-var name, never the key value.
- **Endpoint (optional).** `KEENABLE_API_URL` overrides the base URL (HTTPS
  enforced; plain `http` only for loopback). The endpoint is never a component
  argument the model can set, so it cannot be used to redirect requests.

`KeenableFetcher` sends URLs in batches of up to 20 per request, rejects
non-`http(s)` schemes and private/internal hosts client-side before sending, and
(like `LinkContentFetcher`) skips failed URLs by default — set
`raise_on_failure=True` to surface errors instead. Each Document's `meta` carries
the page fields Keenable returns (`url`, `title`, `description`, `author`,
`image`, `favicon`, ...).

## License

MIT © Keenable
