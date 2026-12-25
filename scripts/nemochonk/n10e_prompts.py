#!/usr/bin/env python3
"""Diverse, strictly split session bank and prompt utilities for N10-E.

Covers 9 workload categories with zero prompt overlap across train/val/test_fixed:
  coding, reasoning, general, prose, tool_call, structured, multiturn, transition, unseen.

Provides deterministic generation of hundreds of independent train sessions so
autonomous overnight collection can scale to 40K-80K tokens without repeating prompts
or letting a single reasoning prompt dominate the dataset.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SessionSpec:
    name: str
    split: str       # "train" | "val" | "test_fixed"
    domain: str      # one of the 9 categories
    prompt: str
    n_predict: int
    prompt_hash: str
    transition_hint: bool = False  # True if prompt explicitly pivots topic mid-stream

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def hash_prompt(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()[:16]


def make_session(name: str, split: str, domain: str, prompt: str,
                 n_predict: int = 128, transition_hint: bool = False) -> SessionSpec:
    return SessionSpec(
        name=name,
        split=split,
        domain=domain,
        prompt=prompt.strip(),
        n_predict=int(n_predict),
        prompt_hash=hash_prompt(prompt),
        transition_hint=bool(transition_hint),
    )


def ngram_repetition_ratio(token_ids: list[int], n: int = 4) -> float:
    """Fraction of n-grams that are duplicates of an earlier n-gram (0.0 = all unique)."""
    if len(token_ids) < n + 4:
        return 0.0
    seen = set()
    dups = 0
    total = len(token_ids) - n + 1
    for i in range(total):
        g = tuple(token_ids[i : i + n])
        if g in seen:
            dups += 1
        else:
            seen.add(g)
    return dups / max(total, 1)


def is_degenerate(token_ids: list[int], repeat_thresh: float = 0.45) -> tuple[bool, float]:
    """Detect looping/exhaustion outputs using 4-gram repetition ratio."""
    ratio = ngram_repetition_ratio(token_ids, n=4)
    return (ratio >= repeat_thresh), round(ratio, 4)


# Fixed held-out validation sessions (never enter train; guide early stopping & expansion gate)
VAL_SESSIONS: list[SessionSpec] = [
    make_session("v2_val_code", "val", "coding",
                 "Write a thread-safe bounded blocking queue in Python using threading.Condition supporting put, get, timeout, and graceful shutdown. Keep the code concise and explain deadlock edge cases.", 128),
    make_session("v2_val_math", "val", "reasoning",
                 "A cyclist rides uphill at 12 km/h and returns down the same hill at 36 km/h. Compute the average speed for the round trip, prove why it is the harmonic mean, and check the case where uphill distance is doubled.", 128),
    make_session("v2_val_general", "val", "general",
                 "A friend is deciding between upgrading from 16 GB to 32 GB of RAM or buying a faster NVMe SSD for local LLM inference. Give a clear, practical recommendation based on bottleneck type.", 128),
    make_session("v2_val_prose", "val", "prose",
                 "Write an analytical short essay on how mechanical telegraph networks changed newspaper deadlines and public perception of distance in the nineteenth century.", 128),
    make_session("v2_val_tool", "val", "tool_call",
                 "You are a CI triage assistant with tools: get_log(job_id), inspect_file(path, start, end), rerun_job(job_id), post_comment(pr, msg). Build 842 failed with undefined symbol cudaMemcpyAsync. Emit a concise sequence of JSON tool calls with brief justification.", 128),
    make_session("v2_val_struct", "val", "structured",
                 "Emit valid YAML describing a three-stage ML evaluation pipeline (collect, train, eval) with resource limits, retry backoff, artifact checksums, and alert thresholds.", 128),
    make_session("v2_val_multi", "val", "multiturn",
                 "User: Why does cosine learning rate decay often outperform a fixed learning rate?\nAssistant: A fixed rate keeps taking large steps near a sharp minimum, whereas cosine decay smoothly shrinks updates so parameters settle cleanly.\nUser: When would you add warmup steps before cosine decay, and how many?\nAssistant:", 128),
    make_session("v2_val_trans", "val", "transition",
                 "First give a 2-sentence explanation of B-tree page splitting in SQLite. Immediately after that, switch topics completely and write a short atmospheric description of rain falling on a copper roof at dusk.", 128, transition_hint=True),
]

# Fixed independent test set (NEVER enters training or checkpoint selection)
TEST_FIXED_SESSIONS: list[SessionSpec] = [
    make_session("tf_code", "test_fixed", "coding",
                 "Implement a compact C++17 ring-buffer logger that avoids heap allocation on the hot path, uses fixed-size char slots, and tracks dropped messages under contention. Explain memory ordering.", 128),
    make_session("tf_math", "test_fixed", "reasoning",
                 "Find all positive integers n such that n + 1 divides n^2 + 7. Show the algebraic reduction step by step and verify every solution directly.", 128),
    make_session("tf_general", "test_fixed", "general",
                 "Explain to a curious high-school student why noise-canceling headphones work well against steady airplane engine hum but struggle against sudden human speech.", 128),
    make_session("tf_prose", "test_fixed", "prose",
                 "Write a grounded fictional scene about a retired watchmaker teaching a teenager how to diagnose a sluggish mainspring without forcing any gear.", 128),
    make_session("tf_tool", "test_fixed", "tool_call",
                 "You are a database reliability agent with tools: explain_query(sql), check_indexes(table), sample_locks(), apply_migration(name). A checkout endpoint jumped from 15 ms to 900 ms p99 after adding a nullable filter column. Emit realistic JSON tool calls step by step.", 128),
    make_session("tf_struct", "test_fixed", "structured",
                 "Output a valid JSON schema (draft 2020-12) for a sensor telemetry event containing device_id, UTC timestamp, readings array, calibration status enum, and optional anomaly flags.", 128),
    make_session("tf_multi", "test_fixed", "multiturn",
                 "User: What is the difference between O_DIRECT and standard buffered file reads on Linux?\nAssistant: Buffered reads pass through the kernel page cache and may trigger readahead, while O_DIRECT transfers directly between storage and aligned user buffers.\nUser: Why can O_DIRECT still perform poorly if file offsets are not 4K-aligned?\nAssistant:", 128),
    make_session("tf_trans", "test_fixed", "transition",
                 "Start with a crisp SQL query finding the top 3 customers by 90-day spend excluding refunded orders. Then abruptly switch topics and compose a brief travel note about morning bread markets in Lyon.", 128, transition_hint=True),
    make_session("tf_unseen_bio", "test_fixed", "unseen",
                 "Explain how CRISPR-Cas9 guide RNA specificity is evaluated computationally to minimize off-target cleavage, mentioning seed-region mismatches and PAM constraints.", 128),
    make_session("tf_unseen_rtl", "test_fixed", "unseen",
                 "Describe how a synchronous FIFO in Verilog handles full and empty flag generation across different clock domains using Gray-coded read and write pointers.", 128),
    make_session("tf_unseen_law", "test_fixed", "unseen",
                 "Draft a concise explanation of the practical difference between indemnification, limitation of liability, and warranty disclaimers in a B2B software license agreement.", 128),
    make_session("tf_unseen_fin", "test_fixed", "unseen",
                 "Explain duration and convexity for a fixed-rate bond, show intuitively why longer-maturity zero-coupon bonds are more sensitive to yield shifts, and note a hedging limitation.", 128),
]


# Large diverse template library for deterministic train session scaling (40K-80K+ tokens)
_CODING_TOPICS = [
    ("a radix sort for 32-bit unsigned integers", "C++17"),
    ("an interval tree supporting overlap queries", "Python"),
    ("a streaming median tracker with two heaps", "Python"),
    ("a zero-copy CSV line tokenizer", "C++17"),
    ("a token-bucket rate limiter with monotonic clocks", "Go"),
    ("a union-find structure with path compression and union by rank", "Rust"),
    ("a trie with prefix counts and wildcard lookup", "Python"),
    ("a minimal HTTP/1.1 chunked transfer decoder", "C"),
    ("a consistent hashing ring with virtual nodes", "Go"),
    ("a CRC32C checksum routine with lookup table", "C++17"),
    ("an intrusive doubly linked list avoiding extra allocations", "C"),
    ("a topological sort with cycle witness extraction", "Python"),
    ("a slab allocator for fixed 64-byte objects", "C++17"),
    ("a Myers diff summary generator for short text files", "Python"),
    ("a fixed-size Bloom filter with double hashing", "Rust"),
    ("a streaming JSON string unescaper", "C++17"),
    ("a sliding-window quantile sketch", "Python"),
    ("a memory-mapped binary key-value index reader", "C++17"),
    ("a DAG task scheduler with bounded worker pool", "Go"),
    ("a Tarjan strongly connected components solver", "Python"),
]

_MATH_PROBLEMS = [
    "Prove that sqrt(3) is irrational and adapt the argument to show cube_root(2) is irrational.",
    "A bag holds 5 red, 4 blue, and 3 green marbles. Three marbles are drawn without replacement. Compute the probability that all three are different colors.",
    "Solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 2, a_1 = 5, and verify n = 2, 3, 4.",
    "Show that the product of any four consecutive positive integers plus one is always a perfect square.",
    "Two trains leave stations 210 km apart heading toward each other at 60 km/h and 80 km/h. A drone flies back and forth at 120 km/h until they meet. Find total distance flown and verify by summing the geometric series.",
    "Compute the number of trailing zeros in 1000! and find the last non-zero digit method.",
    "Find the minimum of f(x) = x^2 + 16/x for x > 0 using calculus and verify with AM-GM.",
    "How many 5-digit numbers have strictly increasing digits from left to right? Explain clearly.",
    "Use modular arithmetic to find the remainder when 7^2025 is divided by 13.",
    "Given triangle side lengths 7, 8, 9, compute its area via Heron's formula and find its circumradius.",
    "Prove that there are infinitely many primes congruent to 3 mod 4.",
    "A fair die is rolled until two consecutive sixes appear. Set up the Markov chain equations to compute the expected number of rolls.",
    "Evaluate the integral of x * e^(-2x) from 0 to infinity and connect it to the Gamma function.",
    "Three fair coins are flipped. Given that at least one is heads, compute the conditional probability that at least two are heads.",
    "Show that for any convex polygon with n sides, the sum of interior angles is (n - 2) * 180 degrees.",
    "Find the eigenvalues and eigenvectors of [[4, 1], [2, 3]] and diagonalize the matrix.",
    "Use the pigeonhole principle to prove that among any 7 integers, two have a difference divisible by 6.",
    "Determine the convergence radius of sum_{n=1}^inf (n^2 / 3^n) * x^n.",
    "Solve 2^x = 5 numerically to two decimal places using Newton's method starting at x = 2.",
    "Compute the expected number of fixed points in a uniformly random permutation of n elements.",
]

_GENERAL_QA = [
    "Why do cast-iron skillets retain heat better than thin aluminum pans, and how does that affect searing food?",
    "Compare the pros and cons of storing personal backups on an external SSD, a NAS with RAID-1, and encrypted cloud object storage.",
    "How does a refrigerator heat pump move warmth from a cold interior to a warmer kitchen without violating thermodynamics?",
    "What practical habits help prevent repetitive strain injury when typing for long engineering sessions?",
    "Why do airline ticket prices fluctuate dynamically even weeks before departure?",
    "Explain how GPS receivers determine altitude and why vertical error is usually larger than horizontal error.",
    "How do sourdough starters balance wild yeast and lactic acid bacteria over repeated feedings?",
    "What makes an optical zoom lens fundamentally sharper than digital cropping on a smartphone camera?",
    "Give a concise checklist for diagnosing slow home Wi-Fi that drops out during video calls.",
    "How do public libraries decide which older books to withdraw and which to archive?",
    "Why does salt lower the freezing point of water, and why does road salt stop working during extreme cold snaps?",
    "Explain the tradeoff between tread depth, rubber compound softness, and fuel economy in car tires.",
    "How can a small team run post-incident reviews that surface real fixes without turning into blame sessions?",
    "What is the difference between a passive radiator and a ported enclosure in compact Bluetooth speakers?",
    "Why do solar panels lose some efficiency on very hot summer afternoons compared with cool sunny spring days?",
    "How does circadian rhythm interact with blue light exposure and caffeine half-life?",
]

_PROSE_PROMPTS = [
    "Describe an early morning shift inside a coastal weather station where an aging barograph ink pen refuses to stay steady before a storm.",
    "Write a reflective essay on the craftsmanship of Japanese joinery and why interlocking timber resists earthquakes without metal nails.",
    "Continue this opening: Every autumn the canal lock keeper drained the basin and walked the stone floor with a brass lantern, cataloging what the boats had dropped.",
    "Write an analytical piece comparing the pacing of printed reference encyclopedias with instant hyperlink browsing.",
    "Paint a vivid sensory scene of a quiet municipal print shop at midnight as a final edition of a local newspaper rolls off the press.",
    "Write a short character sketch of an archivist who recognizes centuries-old scribes by the slant of their commas.",
    "Compose an evocative description of a desert canyon thirty minutes after a brief summer cloudburst.",
    "Write an essay examining how standardized shipping containers reshaped port cities far from their historic downtown wharves.",
    "Continue this narrative: The violin maker refused to sell the spruce plank until it had listened to twenty winters inside his attic.",
    "Describe the soundscape of a rural train station ten minutes before and ten minutes after the night freight passes through.",
    "Write a thoughtful reflection on maintaining old scientific instruments so students can still see the physical geometry behind measurements.",
    "Paint a quiet scene of a botanical conservatory just after opening, when warm glass meets crisp January air.",
    "Compare the visual rhythm of hand-drawn topographic contour maps with modern flat shaded satellite tiles.",
    "Continue this story: Inside the lighthouse basement, behind a shelf of rusted tins, lay a logbook dated three years before construction began.",
]

_TOOL_SCENARIOS = [
    ("Kubernetes pod OOMKilled in payments-api", "kubectl_logs(pod), describe_pod(pod), get_metrics(svc, window), patch_limits(dep, mem)"),
    ("High TLS handshake latency on edge proxy", "read_config(path), run_curl(url), check_cert(host), reload_proxy(node)"),
    ("Nightly ETL job stalled waiting on lock", "pg_stat_activity(), inspect_dag(id), cancel_pid(pid), trigger_retry(task)"),
    ("Spike in HTTP 502 responses after canary deploy", "get_diff(sha), query_errors(svc), set_canary_weight(pct), rollback(svc)"),
    ("Disk usage reached 96% on build runner", "df_report(), find_large_dirs(path), prune_cache(kind), notify_channel(msg)"),
    ("Unit tests flaky only in parallel mode", "run_pytest(args), grep_repo(pat), read_file(path), open_issue(title, body)"),
    ("DNS resolution timeouts in staging VPC", "dig_host(name), check_security_group(id), tail_coredns(), update_resolv(cfg)"),
    ("Model server VRAM leaked after aborted SSE stream", "gpu_stats(), fetch_server_log(tail), inspect_handler(path), restart_unit(name)"),
    ("Kafka consumer lag growing on order-events", "topic_lag(group), broker_io(), inspect_partition(p), scale_consumers(n)"),
    ("Git bisect needed to find regression commit", "git_log(n), git_bisect_start(bad, good), run_bench(cmd), write_report(md)"),
    ("SSL renewal cron failed with ACME rate limit", "read_cron_log(), check_dns_txt(domain), dry_run_certbot(), schedule_retry(ts)"),
    ("Prometheus scraper dropping samples under burst", "scrape_targets(), mem_profile(pod), edit_scrape_interval(s), apply_manifest(f)"),
]

_STRUCTURED_TASKS = [
    "valid JSON describing a GPU cluster scheduling policy with priority classes, preemption rules, and quota caps",
    "valid SQLite DDL + 2 analytical queries for tracking fleet battery health, charge cycles, and thermal anomalies",
    "valid YAML Kubernetes Deployment + Service + HorizontalPodAutoscaler for a stateless OCR microservice",
    "valid OpenAPI 3.1 snippet defining POST /v1/jobs, GET /v1/jobs/{id}, and standardized error responses",
    "valid JSON Lines (4 records) representing normalized log events from an auth gateway with trace IDs and latencies",
    "valid SQL schema + window-function query computing 7-day rolling retention cohorts for a subscription app",
    "valid TOML configuration file for a Rust telemetry collector with batching, backpressure, TLS, and exporters",
    "valid GraphQL schema for an academic paper library supporting authors, citations, tags, and paginated search",
    "valid JSON Patch (RFC 6902) sequence migrating a legacy API config object to a versioned schema",
    "valid CSV header + 8 realistic rows benchmarking NVMe queue depth, block size, IOPS, throughput, and p99 latency",
    "valid Markdown-free JSON resume parser output schema with experience entries, skill confidence, and validation warnings",
    "valid Terraform HCL block provisioning an encrypted S3-compatible bucket with lifecycle archival rules",
]

_MULTITURN_PAIRS = [
    ("How do B-trees differ from LSM-trees for write-heavy workloads?",
     "B-trees update pages in place causing random I/O, while LSM-trees buffer writes in memory and flush sorted immutable runs sequentially.",
     "What happens to read latency and compaction overhead when an LSM-tree has many unmerged levels?"),
    ("Why do floating-point sums lose precision when adding tiny values to a large accumulator?",
     "When exponents differ, mantissa bits of the small number shift out and round away during alignment.",
     "Walk through how Kahan compensated summation fixes this without moving to float64."),
    ("What is the difference between cooperative and preemptive multitasking?",
     "Cooperative tasks voluntarily yield control, while preemptive schedulers interrupt tasks on timer ticks to guarantee responsiveness.",
     "Give two bugs that arise in asyncio programs when someone treats an event loop like a preemptive scheduler."),
    ("Why does HTTP/3 switch from TCP to QUIC over UDP?",
     "TCP head-of-line blocks all multiplexed streams after one lost packet, whereas QUIC isolates loss per stream and integrates TLS 1.3.",
     "What middlebox or firewall challenges did QUIC deployment run into?"),
    ("How does gradient checkpointing reduce training VRAM?",
     "It discards intermediate activations during the forward pass and recomputes them during backward, trading compute for memory.",
     "How do you pick which layers to checkpoint to get the best memory-vs-speed tradeoff?"),
    ("Why is tail latency (p99) harder to keep low in microservices than average latency?",
     "If a request fans out to many backends, the user waits for the slowest dependency, amplifying rare stalls.",
     "Explain hedged requests and when they can accidentally make an outage worse."),
    ("What does copy-on-write mean in btrfs or ZFS snapshots?",
     "Metadata and data blocks are shared until modified; a write allocates a new block and leaves the snapshot intact.",
     "Why can heavy random 4K writes fragment a copy-on-write filesystem over time?"),
    ("Why do databases distinguish repeatable read from serializable isolation?",
     "Repeatable read prevents non-repeatable reads on rows already seen, while serializable also prevents write skew and phantom anomalies.",
     "Give a concrete booking-system example of write skew."),
]

_TRANSITION_PAIRS = [
    ("Explain how TCP slow start probes available bandwidth.",
     "Describe a busy bakery kitchen twenty minutes before sunrise."),
    ("Write a concise Python decorator that caches function calls with a max size.",
     "Summarize the ecological role of beaver dams in mountain streams."),
    ("Derive the formula for the sum of a finite geometric series.",
     "Write a polite message postponing a team design review until Thursday."),
    ("Compare hash joins and sort-merge joins inside a relational database.",
     "Describe the sound and feel of walking across fresh packed snow at night."),
    ("Emit a 6-line JSON status report for a failed disk SMART test.",
     "Explain why some antique maps show sea monsters near uncharted coastlines."),
    ("Write a short regular expression to validate semantic version strings.",
     "Give a quick chef's tip for balancing overly acidic tomato sauce."),
    ("Explain cache coherence with the MESI protocol in two sentences.",
     "Sketch a vivid setting inside a hilltop radio tower during fog."),
    ("Show how to compute dot-product attention scaling by 1/sqrt(d_k).",
     "List three practical reasons wooden boats require seasonal caulking."),
    ("Outline the steps to rebase a feature branch onto updated main safely.",
     "Write a brief reflective note about restoring an old film camera shutter."),
    ("Explain why bloom filters can return false positives but never false negatives.",
     "Describe a lively evening ferry crossing through an archipelago."),
]

_UNSEEN_TOPICS = [
    ("unseen_chem", "Explain how catalytic converters reduce CO, NOx, and unburned hydrocarbons using oxidation and reduction zones on honeycomb substrates."),
    ("unseen_geo", "Describe how seismic P-waves and S-waves refract through Earth's mantle and outer core to reveal that the outer core is liquid."),
    ("unseen_music", "Explain the acoustic difference between equal temperament and just intonation, and why keyboard instruments favor equal temperament."),
    ("unseen_med", "Summarize how pulse oximetry estimates blood oxygen saturation using differential absorption of red and infrared light."),
    ("unseen_aero", "Explain induced drag versus parasitic drag on a fixed-wing aircraft and why high-aspect-ratio wings improve glide efficiency."),
    ("unseen_agri", "Describe how nitrogen-fixing legumes cooperate with Rhizobium bacteria in root nodules and why crop rotation lowers fertilizer demand."),
    ("unseen_crypto", "Explain how elliptic-curve Diffie-Hellman establishes a shared secret without transmitting the private scalar, and note side-channel risks."),
    ("unseen_optics", "Explain Snell's law, critical angle, and total internal reflection inside single-mode versus multi-mode optical fibers."),
    ("unseen_power", "Compare synchronous inertia from spinning turbines with grid-forming inverters when stabilizing AC frequency after a generator trip."),
    ("unseen_ling", "Explain agglutinative, fusional, and isolating morphological typologies with brief concrete examples from different language families."),
    ("unseen_arch", "Describe how Roman pozzolanic concrete cures underwater and why modern Portland cement behaves differently in marine environments."),
    ("unseen_econ", "Explain adverse selection versus moral hazard in insurance markets and outline one contract design mechanism that mitigates each."),
]


def build_train_pool(max_sessions: int = 700, default_n_predict: int = 128) -> list[SessionSpec]:
    """Build a large, strictly balanced, non-duplicate training pool across all 9 categories.

    Order interleaves categories round-robin so every prefix (1K, 2K, 5K, 10K, 20K, 40K, 80K)
    stays balanced across domains instead of collecting one domain at a time.
    """
    buckets: dict[str, list[SessionSpec]] = {
        "coding": [],
        "reasoning": [],
        "general": [],
        "prose": [],
        "tool_call": [],
        "structured": [],
        "multiturn": [],
        "transition": [],
        "unseen": [],
    }
    for i, (topic, lang) in enumerate(_CODING_TOPICS):
        buckets["coding"].append(make_session(
            f"tr2_code_{i:03d}", "train", "coding",
            f"Write a clean, dependency-free {lang} implementation of {topic}. Include error handling, complexity notes, and two concise edge-case tests.",
            default_n_predict))
    for i, prob in enumerate(_MATH_PROBLEMS):
        buckets["reasoning"].append(make_session(
            f"tr2_math_{i:03d}", "train", "reasoning",
            f"Solve step by step and double-check the final answer: {prob}",
            default_n_predict))
    for i, q in enumerate(_GENERAL_QA):
        buckets["general"].append(make_session(
            f"tr2_gen_{i:03d}", "train", "general", q, default_n_predict))
    for i, p in enumerate(_PROSE_PROMPTS):
        buckets["prose"].append(make_session(
            f"tr2_prose_{i:03d}", "train", "prose", p, default_n_predict))
    for i, (inc, tools) in enumerate(_TOOL_SCENARIOS):
        buckets["tool_call"].append(make_session(
            f"tr2_tool_{i:03d}", "train", "tool_call",
            f"You are an autonomous SRE agent. Incident: {inc}. Available tools: {tools}. Diagnose systematically and emit sequential JSON tool calls with brief rationale.",
            default_n_predict))
    for i, st in enumerate(_STRUCTURED_TASKS):
        buckets["structured"].append(make_session(
            f"tr2_struct_{i:03d}", "train", "structured",
            f"Generate {st}. Keep formatting clean, syntactically valid, and realistic.",
            default_n_predict))
    for i, (u1, a1, u2) in enumerate(_MULTITURN_PAIRS):
        buckets["multiturn"].append(make_session(
            f"tr2_multi_{i:03d}", "train", "multiturn",
            f"User: {u1}\nAssistant: {a1}\nUser: {u2}\nAssistant:",
            default_n_predict))
    for i, (p1, p2) in enumerate(_TRANSITION_PAIRS):
        buckets["transition"].append(make_session(
            f"tr2_trans_{i:03d}", "train", "transition",
            f"First, briefly answer: {p1} Then abruptly change topics with no transition fluff and do this: {p2}",
            default_n_predict, transition_hint=True))
    for i, (tag, p) in enumerate(_UNSEEN_TOPICS):
        buckets["unseen"].append(make_session(
            f"tr2_{tag}_{i:03d}", "train", "unseen", p, default_n_predict))

    # Deterministic expansion variants for 20K-80K overnight budgets (distinct tasks, not copies)
    variant_styles = [
        ("v1", "Give a production-focused perspective with concrete failure modes: "),
        ("v2", "Contrast two competing approaches and justify the simpler choice: "),
        ("v3", "Explain using a worked numerical example and one counterexample: "),
        ("v4", "Summarize for an engineer debugging this under tight memory limits: "),
        ("v5", "Frame as a concise design review covering invariants and trade-offs: "),
    ]
    cat_order = list(buckets.keys())
    base_counts = {k: len(v) for k, v in buckets.items()}
    # Round-robin base set first
    interleaved: list[SessionSpec] = []
    max_base = max(base_counts.values())
    for r in range(max_base):
        for cat in cat_order:
            if r < base_counts[cat]:
                interleaved.append(buckets[cat][r])
    # Add distinct reframed follow-ups in round-robin order if needed for huge budgets
    for vtag, prefix in variant_styles:
        if len(interleaved) >= max_sessions:
            break
        for r in range(max_base):
            if len(interleaved) >= max_sessions:
                break
            for cat in cat_order:
                if len(interleaved) >= max_sessions:
                    break
                if r < base_counts[cat]:
                    base = buckets[cat][r]
                    if cat == "multiturn":
                        nprompt = base.prompt.replace(
                            "\nAssistant:",
                            "\nFollow-up constraint: keep the explanation concrete and mention one measurable metric.\nAssistant:"
                        ) if vtag == "v1" else base.prompt + f" ({prefix.strip().rstrip(':')})"
                    else:
                        nprompt = prefix + base.prompt
                    interleaved.append(make_session(
                        f"{base.name}_{vtag}", "train", cat, nprompt,
                        default_n_predict, transition_hint=base.transition_hint))

    # Strict deduplication check against val & test_fixed
    reserved_hashes = {s.prompt_hash for s in VAL_SESSIONS + TEST_FIXED_SESSIONS}
    seen_hashes = set()
    out: list[SessionSpec] = []
    for s in interleaved:
        if s.prompt_hash in reserved_hashes or s.prompt_hash in seen_hashes:
            continue
        seen_hashes.add(s.prompt_hash)
        out.append(s)
        if len(out) >= max_sessions:
            break
    return out


def verify_zero_leakage(train: list[SessionSpec], val: list[SessionSpec],
                        test: list[SessionSpec]) -> None:
    ht = {s.prompt_hash for s in train}
    hv = {s.prompt_hash for s in val}
    he = {s.prompt_hash for s in test}
    if ht & hv or ht & he or hv & he:
        raise ValueError(
            f"Prompt leakage detected: tr&va={len(ht&hv)} tr&te={len(ht&he)} va&te={len(hv&he)}"
        )


if __name__ == "__main__":
    tr = build_train_pool(max_sessions=700)
    verify_zero_leakage(tr, VAL_SESSIONS, TEST_FIXED_SESSIONS)
    from collections import Counter
    print(f"train_pool={len(tr)} val={len(VAL_SESSIONS)} test_fixed={len(TEST_FIXED_SESSIONS)}")
    print("train domains:", dict(Counter(s.domain for s in tr)))
    print("val domains:", dict(Counter(s.domain for s in VAL_SESSIONS)))
    print("test_fixed domains:", dict(Counter(s.domain for s in TEST_FIXED_SESSIONS)))
