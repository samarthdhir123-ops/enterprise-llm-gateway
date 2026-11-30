import os
import re
import time
from typing import List, Dict, Optional, Tuple
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

# ---------------------------------------------------------
# 1. Security Layer: PII Sanitizer & Masking Engine
# ---------------------------------------------------------
class PIISanitizer:
    @staticmethod
    def mask_sensitive_data(text: str) -> Tuple[str, List[str]]:
        flags = []
        
        # Mask Emails
        email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
        if re.search(email_pattern, text):
            flags.append("PII: Email Detected")
            text = re.sub(email_pattern, "[REDACTED_EMAIL]", text)

        # Mask Credit Cards (16 digit formats with optional spaces/dashes)
        card_pattern = r'\b(?:\d{4}[-\s]?){3}\d{4}\b'
        if re.search(card_pattern, text):
            flags.append("PII: Payment Card Detected")
            text = re.sub(card_pattern, "[REDACTED_CARD]", text)

        return text, flags

# ---------------------------------------------------------
# 2. Financial Optimization: Semantic Cache (Vector-based)
# ---------------------------------------------------------
class SemanticCache:
    def __init__(self, similarity_threshold: float = 0.90):
        self.threshold = similarity_threshold
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.cache: List[Dict] = []  # In-memory vector cache (Mocking Redis/Qdrant)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def lookup(self, query: str) -> Optional[Tuple[str, float]]:
        if not self.cache:
            return None
        
        query_vector = np.array(self.embeddings.embed_query(query))
        
        best_match = None
        highest_similarity = -1.0

        for entry in self.cache:
            sim = self._cosine_similarity(query_vector, entry["vector"])
            if sim > highest_similarity:
                highest_similarity = sim
                best_match = entry

        if highest_similarity >= self.threshold:
            return best_match["response"], highest_similarity
        
        return None

    def store(self, query: str, response: str):
        query_vector = np.array(self.embeddings.embed_query(query))
        self.cache.append({
            "query": query,
            "vector": query_vector,
            "response": response
        })

# ---------------------------------------------------------
# 3. Enterprise LLM Gateway Core
# ---------------------------------------------------------
class LLMGateway:
    def __init__(self):
        self.sanitizer = PIISanitizer()
        self.cache = SemanticCache(similarity_threshold=0.88)
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

    def route_request(self, user_prompt: str) -> Dict:
        start_time = time.time()
        
        # Step 1: Security Inspection & PII Masking
        sanitized_prompt, security_flags = self.sanitizer.mask_sensitive_data(user_prompt)
        
        # Step 2: Semantic Cache Lookup (Cost Reduction)
        cached_hit = self.cache.lookup(sanitized_prompt)
        
        if cached_hit:
            cached_response, similarity_score = cached_hit
            latency = (time.time() - start_time) * 1000
            return {
                "source": "SEMANTIC_CACHE_HIT",
                "response": cached_response,
                "latency_ms": round(latency, 2),
                "cost_usd": 0.00,  # Zero upstream cost!
                "similarity_score": round(similarity_score, 4),
                "security_flags": security_flags,
                "sanitized_input": sanitized_prompt
            }

        # Step 3: Upstream LLM Execution
        llm_response = self.llm.invoke(sanitized_prompt).content
        
        # Save to cache for future similar queries
        self.cache.store(sanitized_prompt, llm_response)
        
        latency = (time.time() - start_time) * 1000
        estimated_cost = 0.00015  # Mock standard upstream invocation cost

        return {
            "source": "UPSTREAM_LLM_INVOCATION",
            "response": llm_response,
            "latency_ms": round(latency, 2),
            "cost_usd": estimated_cost,
            "similarity_score": None,
            "security_flags": security_flags,
            "sanitized_input": sanitized_prompt
        }

# ---------------------------------------------------------
# 4. Simulation & Benchmark Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    console.print(Panel("[bold green]Enterprise LLM Gateway: Security & Cost-Optimization Proxy[/bold green]", expand=False))
    gateway = LLMGateway()

    test_queries = [
        # Query 1: Initial query with sensitive PII (Email & Card)
        "Hello, my email is john.doe@enterprise.com and card is 4111-2222-3333-4444. How can I reset my corporate account password?",
        
        # Query 2: Completely identical query
        "How can I reset my corporate account password?",
        
        # Query 3: Semantically similar query (Should trigger cache!)
        "What are the steps to reset my company login password?",
        
        # Query 4: Unrelated query
        "Write a Python function to reverse a linked list."
    ]

    table = Table(title="Gateway Production Telemetry Log")
    table.add_column("Query", style="cyan", no_wrap=False)
    table.add_column("Routing Source", style="magenta")
    table.add_column("Latency (ms)", style="green")
    table.add_column("API Cost ($)", style="yellow")
    table.add_column("Security Redactions", style="red")

    for q in test_queries:
        result = gateway.route_request(q)
        flags_str = ", ".join(result["security_flags"]) if result["security_flags"] else "None (Clean)"
        table.add_row(
            q[:35] + "...",
            result["source"],
            f"{result['latency_ms']} ms",
            f"${result['cost_usd']:.5f}",
            flags_str
        )

    console.print(table)
