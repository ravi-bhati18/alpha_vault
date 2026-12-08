"""Which AI services give API access away, and where to get a key. Shown on the Settings tab.

Checked on 2026-12-04 from each service's own pricing and limits pages. Free tiers change without notice,
so this is a list of pointers, not a promise: `verified` says how far the line was confirmed that day
("checked" = read on the provider's own page, "partly" = the offer was confirmed but the limits are not
published or could not be read). The Test button on the Settings tab shows what a key can do today.

`status`: "free" = a key without a card; "card" = free credit, but a payment method is asked for;
"none" = no free API access on the day of the check (the preset still works with a paid key).
`preset` names an entry of `llm.PRESETS`: such a service can be added on the Settings tab in one click.
"""

from __future__ import annotations

from typing import Any

CHECKED = "2026-12-04"

# Best first: how much one key gives a job like this one (a few hundred medium-sized calls a day).
PROVIDERS: list[dict[str, Any]] = [
    {"preset": "nvidia", "title": "NVIDIA build", "url": "https://build.nvidia.com", "status": "free", "verified": "partly",
     "free": "Free for prototyping: many open models behind one key.",
     "note": "Limits are not published. Open a model page and press Get API Key."},
    {"preset": "gemini", "title": "Google AI Studio (Gemini)", "url": "https://aistudio.google.com/apikey", "status": "free",
     "verified": "partly", "free": "Free tier on the Flash models, counted in tokens per minute and per day.",
     "note": "On the free tier Google may use what you send to improve its products: keep \"sees my alphas\" off."},
    {"preset": "groq", "title": "Groq", "url": "https://console.groq.com/keys", "status": "free", "verified": "partly",
     "free": "About 30 requests a minute and 1,000 a day per model (8K tokens a minute, 200K a day).",
     "note": "Very fast. The token limit per minute is small: good for the scout and the coach."},
    {"preset": "openrouter", "title": "OpenRouter", "url": "https://openrouter.ai/keys", "status": "free", "verified": "checked",
     "free": "Models ending in :free: 20 requests a minute, 50 a day (1,000 a day once you have bought 10 credits).",
     "note": "One key for many providers. The agent picks a :free model by itself."},
    {"preset": "cloudflare", "title": "Cloudflare Workers AI", "url": "https://dash.cloudflare.com/profile/api-tokens",
     "status": "free", "verified": "checked", "free": "10,000 neurons a day (their unit of compute), every day.",
     "note": "Needs two values: an API token with the permissions Workers AI - Read and Workers AI - Edit, and your "
             "account id (dashboard, Workers AI page, Use REST API). There is no model list: the default model is "
             "@cf/meta/llama-3.3-70b-instruct-fp8-fast, type another id from their catalog if you prefer."},
    {"preset": "zai", "title": "Z.ai (GLM)", "url": "https://z.ai/manage-apikey/apikey-list", "status": "free", "verified": "partly",
     "free": "The GLM Flash models are free.", "note": "Limits are not published."},
    {"preset": "sambanova", "title": "SambaNova Cloud", "url": "https://cloud.sambanova.ai/apis", "status": "free",
     "verified": "checked", "free": "Without a card: 20 requests a minute, 20 a day, 200K tokens a day.",
     "note": "Few calls a day: put it late in the list as a reserve."},
    {"preset": "cohere", "title": "Cohere", "url": "https://dashboard.cohere.com/api-keys", "status": "free", "verified": "checked",
     "free": "Trial key: 20 requests a minute, 1,000 calls a month.", "note": "Trial keys are for testing, not for production use."},
    {"preset": "alibaba", "title": "Alibaba Cloud Model Studio (Qwen)",
     "url": "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key", "status": "free", "verified": "checked",
     "free": "About 1 million tokens per model for 90 days (Singapore region).",
     "note": "Needs the API key and your workspace id (it is part of the address). Switch \"Free quota only\" on in "
             "the console: without it, use beyond the free quota is billed. Default model qwen4-max; type another if you like."},
    {"preset": "ollama", "title": "Ollama (on this computer)", "url": "https://ollama.com", "status": "free", "verified": "checked",
     "free": "No key and no limit: the model runs on your own machine.", "note": "Needs a strong computer; nothing leaves it."},
    {"preset": "cerebras", "title": "Cerebras", "url": "https://cloud.cerebras.ai", "status": "card", "verified": "checked",
     "free": "5 dollars of credit for 30 days.", "note": "Asks for a verified payment method."},
    {"preset": None, "title": "Vercel AI Gateway", "url": "https://vercel.com/ai-gateway", "status": "card", "verified": "partly",
     "free": "A small monthly credit.", "note": "Asks for a payment method. Not built in: add it as a custom provider."},
    {"preset": "mistral", "title": "Mistral", "url": "https://console.mistral.ai/api-keys", "status": "none", "verified": "checked",
     "free": "No free API use on the day of the check (the free mode answered HTTP 402).", "note": "Works with a paid key."},
    {"preset": "huggingface", "title": "Hugging Face Inference Providers", "url": "https://huggingface.co/settings/tokens",
     "status": "none", "verified": "checked", "free": "No free credits on the day of the check.", "note": "Works with a paid account."},
    {"preset": "together", "title": "Together AI", "url": "https://api.together.ai/settings/api-keys", "status": "none",
     "verified": "partly", "free": "No free credit on the day of the check.", "note": "Works with a paid key."},
    {"preset": None, "title": "GitHub Models", "url": "", "status": "none", "verified": "checked",
     "free": "The free API was retired on 30 July 2026.", "note": ""},
    {"preset": "deepseek", "title": "DeepSeek, OpenAI, xAI", "url": "https://platform.deepseek.com/api_keys", "status": "none",
     "verified": "partly", "free": "No free credit stated.", "note": "Paid keys; all three are built in as presets."},
]

# Not LLMs: what the agent reads and searches with. `wired` = the agent uses it today (the reader role).
TOOLS: list[dict[str, Any]] = [
    {"title": "arXiv API", "url": "https://info.arxiv.org/help/api/index.html", "kind": "papers", "wired": True, "key": "no key",
     "free": "Free, one request every 3 seconds.", "note": "The reader fetches quantitative-finance abstracts for the form smith."},
    {"title": "OpenAlex", "url": "https://openalex.org/settings/api-key", "kind": "papers", "wired": True, "key": "no key for the first page",
     "free": "Free. Without a key only the first page of results.", "note": "The reader uses the first page, which is enough."},
    {"title": "Tavily", "url": "https://app.tavily.com", "kind": "web search", "wired": False, "key": "free key, no card",
     "free": "1,000 credits a month.", "note": "Web search made for LLM agents."},
    {"title": "Exa", "url": "https://dashboard.exa.ai/api-keys", "kind": "web search", "wired": False, "key": "free key, no card",
     "free": "10 dollars of credit a month.", "note": "Search by meaning; finds papers and research posts."},
    {"title": "Serper", "url": "https://serper.dev", "kind": "web search", "wired": False, "key": "free key",
     "free": "2,500 free queries.", "note": "Google results as JSON."},
    {"title": "Jina Reader", "url": "https://jina.ai/reader", "kind": "page to text", "wired": False, "key": "no key",
     "free": "20 requests a minute without a key.", "note": "Turns a web page into clean text."},
    {"title": "Gemini embeddings", "url": "https://aistudio.google.com/apikey", "kind": "embeddings", "wired": False,
     "key": "the Gemini key", "free": "Free tier.", "note": "Vector search. The agent's retrieval uses keyword ranking (no key) today."},
    {"title": "Voyage AI embeddings", "url": "https://dashboard.voyageai.com/organization/api-keys", "kind": "embeddings",
     "wired": False, "key": "free key", "free": "200 million free tokens per model.", "note": "Strong retrieval embeddings."},
    {"title": "Jina embeddings", "url": "https://jina.ai/embeddings", "kind": "embeddings", "wired": False, "key": "free key",
     "free": "10 million tokens with a new key.", "note": ""},
]

FREE_PRESETS: tuple[str, ...] = tuple(p["preset"] for p in PROVIDERS if p["status"] == "free" and p["preset"])
