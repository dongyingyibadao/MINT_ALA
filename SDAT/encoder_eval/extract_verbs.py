"""
Automatic Verb Extraction via LLM
===================================
Given a list of task descriptions, call an LLM API to extract atomic
verb phrases and build a verb-group JSON that can be consumed by the
verb-aware soft-target mechanism during training.

Usage:
  python -m SDAT.encoder_eval.extract_verbs \
      --task-ref SDAT/encoder_eval/task_reference.json \
      --output   SDAT/encoder_eval/verb_groups.json \
      --api-key  <key> \
      --base-url https://apicz.boyuerichdata.com/v1 \
      --model    gpt-4o

  # Or provide tasks directly via a plain-text file (one task per line):
  python -m SDAT.encoder_eval.extract_verbs \
      --task-file my_tasks.txt \
      --output    verb_groups.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

import requests


# ── default API config ──────────────────────────────────────────────────

DEFAULT_BASE_URL = "https://apicz.boyuerichdata.com/v1"
DEFAULT_MODEL = "gpt-4o"

SYSTEM_PROMPT = """\
You are a robotics language analyst.  Given a list of robot manipulation \
task descriptions, extract the **atomic action verb phrases** from each task.

### Rules
1. Focus ONLY on the verb/verb-phrase that describes physical manipulation.
   Ignore all object nouns.
2. For compound tasks (e.g. "pick up X and place it on Y"), extract every
   verb phrase in order: ["pick_up", "place"].
3. Normalise to snake_case canonical forms. Common mappings:
   - "pick up" → "pick_up"
   - "place"  → "place"
   - "put"    → "put"          (keep separate from pick_up+place;
                                  note the subsumption relation below)
   - "turn on" → "turn_on"
   - "push"   → "push"
   - "open"   → "open"
   - "close"  → "close"
   - "throw"  → "throw"
4. If "put X on/in Y" is semantically equivalent to "pick up X then
   place on/in Y", record a subsumption entry.
5. Output **only valid JSON** (no markdown fences) with this schema:

```
{
  "atomic_verbs": ["pick_up", "place", ...],     // global vocabulary
  "task_verbs": {
    "<full task string>": ["pick_up", "place"],   // ordered list per task
    ...
  },
  "subsumption": [
    {
      "short_verb": "put",
      "equivalent_to": ["pick_up", "place"],
      "reason": "put X on Y = pick up X then place on Y"
    }
  ]
}
```
"""


def _build_user_prompt(tasks: List[str]) -> str:
    numbered = "\n".join(f"{i}: {t}" for i, t in enumerate(tasks))
    return f"Here are the task descriptions:\n\n{numbered}"


def call_llm(
    tasks: List[str],
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = 120,
) -> dict:
    """Call LLM and return the parsed verb-extraction JSON."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(tasks)},
        ],
        "max_tokens": 4096,
        "temperature": 0,
    }
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]

    # Strip markdown fences if present
    if content.strip().startswith("```"):
        content = re.sub(r"^```[a-z]*\n?", "", content.strip())
        content = re.sub(r"\n?```$", "", content.strip())

    return json.loads(content)


def build_verb_groups_json(raw: dict) -> dict:
    """Normalise the LLM output into the canonical format consumed by training.

    Output schema:
    {
      "atomic_verbs": ["pick_up", "place", ...],
      "task_verbs": { "<task_text>": ["pick_up", "place"], ... },
      "subsumption": [ ... ]
    }
    """
    # Deduplicate atomic verbs
    all_verbs = set()
    task_verbs: Dict[str, List[str]] = {}

    raw_tv = raw.get("task_verbs", {})
    # raw_tv could be keyed by task text or by index string
    for key, verbs in raw_tv.items():
        # Deduplicate while preserving order
        seen = set()
        unique_verbs = []
        for v in verbs:
            v = v.strip().lower().replace(" ", "_")
            if v not in seen:
                seen.add(v)
                unique_verbs.append(v)
        task_verbs[key] = unique_verbs
        all_verbs.update(unique_verbs)

    atomic_verbs = sorted(all_verbs)
    subsumption = raw.get("subsumption", [])

    return {
        "atomic_verbs": atomic_verbs,
        "task_verbs": task_verbs,
        "subsumption": subsumption,
    }


def main():
    parser = argparse.ArgumentParser(description="LLM-based verb extraction from task descriptions")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--task-ref", type=str, help="Path to task_reference.json (libero format)")
    src.add_argument("--task-file", type=str, help="Plain text file with one task per line")
    parser.add_argument("--output", type=str, default="verb_groups.json", help="Output JSON path")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""),
                        help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: --api-key is required (or set OPENAI_API_KEY)", file=sys.stderr)
        sys.exit(1)

    # Load tasks
    if args.task_ref:
        with open(args.task_ref) as f:
            ref = json.load(f)
        tasks = [ref[str(i)]["task"] for i in range(len(ref))]
    else:
        with open(args.task_file) as f:
            tasks = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(tasks)} tasks")
    print(f"Calling {args.model} at {args.base_url} ...")

    raw = call_llm(tasks, api_key=args.api_key, base_url=args.base_url, model=args.model)
    result = build_verb_groups_json(raw)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to {args.output}")
    print(f"Atomic verbs ({len(result['atomic_verbs'])}): {result['atomic_verbs']}")
    print(f"Tasks mapped: {len(result['task_verbs'])}")
    if result["subsumption"]:
        print("Subsumption relations:")
        for s in result["subsumption"]:
            print(f"  {s['short_verb']} ≈ {s['equivalent_to']}")


if __name__ == "__main__":
    main()
