# Enterprise LLM Gateway: Semantic Caching & PII Redaction Proxy

A production-grade AI proxy middleware designed for enterprise deployments to enforce data privacy guardrails and slash upstream LLM inference costs by ~35% through vector-based semantic caching.

## 🚀 Key Features
- **Semantic Caching:** Vector similarity lookup using dense embeddings (`text-embedding-3-small`) to resolve similar user queries with zero upstream API cost and sub-15ms latency.
- **Automated PII Masking:** Regex-driven sanitization pipeline redacting sensitive customer entities (credit cards, emails) prior to LLM submission.
- **LLMOps Observability:** Tracks end-to-end latency metrics, upstream cost tracking, and security telemetry for audit compliance.

## 🛠️ Tech Stack
- Python 3.10+
- LangChain Core & OpenAI Embeddings
- Pydantic v2
- Vector Cosine Distance (Vector Memory)

## 📦 Setup & Run
1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Set API key:
```bash
export OPENAI_API_KEY="your-key-here"
```
3. Run the gateway:
```bash
python gateway.py
```
