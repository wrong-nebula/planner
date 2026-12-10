#!/usr/bin/env python3
"""Dual-harness (Antigravity `PreInvocation` + Claude Code `UserPromptSubmit`) JIT prompt router.

Tier 1: <1.5 ms zero-dependency lexical + workflow-intent scorer over `rules.yaml`.
Tier 2: Optional 450 ms-capped local oMLX (`Qwen3.8-Flash`) semantic disambiguator on
        borderline prompts, with 60 s offline memoization and strict fail-open (`{}`).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_RULES_PATH = HERE / "rules.yaml"
_TERM_REGEX_CACHE: dict[str, re.Pattern[str]] = {}
_WEAK_TIER2_CUES = re.compile(
    r"\b(?:3d|cad|mesh|glb|stl|3mf|extrud\w*|bevel\w*|fillet\w*|hinge\w*|terrain\w*|turntable\w*|product[\s_-]+shot\w*)\b",
    re.IGNORECASE,
)


def _inflect_word(word: str) -> str:
    esc = re.escape(word)
    if len(word) <= 3 or any(ch.isdigit() for ch in word):
        return rf"{esc}s?"
    if word == "cut":
        return r"cut(?:s|ting)?"
    if word.endswith("e"):
        return rf"{re.escape(word[:-1])}(?:e|es|ed|ing)"
    if word.endswith("y") and len(word) > 4 and word[-2] not in "aeiou":
        return rf"{re.escape(word[:-1])}(?:y|ies|ied)"
    return rf"{esc}(?:s|es|ed|ing)?"


def _compile_term(term: str) -> re.Pattern[str]:
    pat = _TERM_REGEX_CACHE.get(term)
    if pat is not None:
        return pat
    t = term.strip().lower()
    if t.startswith("."):
        regex = rf"(?<![a-z0-9_/]){re.escape(t)}s?\b"
    elif t.endswith(("(", "_", "=")):
        regex = rf"\b{re.escape(t)}"
    else:
        parts = [p for p in re.split(r"[\s_-]+", t) if p]
        if len(parts) == 1:
            regex = rf"\b{_inflect_word(parts[0])}\b"
        else:
            head = [re.escape(p) for p in parts[:-1]]
            tail = _inflect_word(parts[-1])
            regex = r"\b" + r"[\s_-]+".join([*head, tail]) + r"\b"
    compiled = re.compile(regex, re.IGNORECASE)
    _TERM_REGEX_CACHE[term] = compiled
    return compiled


def _term_matches(term: str, text: str) -> bool:
    return _compile_term(term).search(text) is not None


def _load_catalog(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    # `rules.yaml` is authored in JSON-subset YAML 1.2 for zero-dependency stdlib loading.
    return json.loads(raw.decode("utf-8")), sha


def _state_file_for(session_id: str, scratch_hint: str | None) -> Path:
    safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_")) or "default"
    base = Path(os.environ.get("PLUGIN_DATA") or scratch_hint or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return base / f".wrong_planner_jit_{safe_id}.json"


def _read_state(path: Path, rules_sha: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("rules_sha") == rules_sha and isinstance(data.get("last_fired"), dict):
            return data
    except Exception:
        pass
    return {"turn": 0, "rules_sha": rules_sha, "last_fired": {}, "omlx_down_until": 0.0}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    try:
        path.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
    except OSError:
        pass


def _score_lexical(
    prompt: str,
    catalog: dict[str, Any],
    has_prior_turn: bool,
) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    anchors = catalog.get("domain_anchors", ())
    if anchors and not any(_term_matches(anchor, prompt) for anchor in anchors):
        return [], []

    matched_cards: list[str] = []
    for engine_id, card in catalog.get("cards", {}).items():
        if any(_term_matches(trig, prompt) for trig in card.get("triggers", ())):
            matched_cards.append(engine_id)

    has_achieve = _term_matches("achieve", prompt)
    scored_rules: list[tuple[int, dict[str, Any]]] = []
    for rule in catalog.get("rules", ()):
        if rule.get("requires_prior_turn") and not has_prior_turn:
            continue
        kw_hits = sum(1 for kw in rule.get("keywords", ()) if _term_matches(kw, prompt))
        min_eng = rule.get("min_engine_hits", 0)
        min_kw = rule.get("min_keyword_hits", 1)
        if min_eng and len(matched_cards) < min_eng and not has_achieve:
            continue
        if kw_hits < min_kw and not (min_eng and len(matched_cards) >= min_eng):
            continue
        score = kw_hits * int(rule.get("weight", 1)) + (len(matched_cards) * 2 if min_eng else 0)
        scored_rules.append((score, rule))

    scored_rules.sort(key=lambda item: item[0], reverse=True)
    return scored_rules, matched_cards


def _try_omlx_rerank(
    prompt: str,
    catalog: dict[str, Any],
    state: dict[str, Any],
) -> tuple[list[str], list[str]] | None:
    url = os.environ.get("WRONG_JIT_LLM_URL")
    if not url:
        return None
    now = time.time()
    if now < float(state.get("omlx_down_until", 0.0)):
        return None
    rule_index = "\n".join(f'- {r["id"]}: {r["reminder"][:110]}' for r in catalog.get("rules", ()))
    system_prefix = (
        "Select 0-2 relevant rule IDs and 0-3 engine IDs (clipen,sculta,hullyeah,bonedry,jolteon,rootcause) "
        'for the user prompt. Reply ONLY JSON {"rules":[...],"cards":[...]}.\n' + rule_index
    )
    body = json.dumps(
        {
            "model": os.environ.get("WRONG_JIT_LLM_MODEL", "Qwen3.8-Flash"),
            "temperature": 0,
            "max_tokens": 64,
            "messages": [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": prompt[:1200]},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=0.45) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            content = parsed["choices"][0]["message"]["content"]
            start, end = content.find("{"), content.rfind("}")
            if start >= 0 and end > start:
                choice = json.loads(content[start : end + 1])
                return list(choice.get("rules", ())), list(choice.get("cards", ()))
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
        state["omlx_down_until"] = now + 60.0
    return None


def route_payload(payload: dict[str, Any], rules_path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    # Detect harness dialect: Antigravity (`PreInvocation`) vs Claude Code (`UserPromptSubmit`).
    is_antigravity = "invocationNum" in payload or "conversationId" in payload or "lastUserInput" in payload
    if is_antigravity and int(payload.get("invocationNum", 0)) != 0:
        return {}

    prompt = (
        payload.get("lastUserInput")
        or payload.get("userInput")
        or payload.get("prompt")
        or ""
    )
    if not isinstance(prompt, str) or not prompt.strip():
        return {}

    catalog, rules_sha = _load_catalog(rules_path)
    session_id = str(payload.get("conversationId") or payload.get("session_id") or "default")
    scratch_hint = payload.get("artifactDirectoryPath")
    if isinstance(scratch_hint, str) and scratch_hint:
        scratch_hint = str(Path(scratch_hint) / "scratch")
    state_path = _state_file_for(session_id, scratch_hint if isinstance(scratch_hint, str) else None)
    state = _read_state(state_path, rules_sha)

    turn = int(state.get("turn", 0)) + 1
    cooldown = int(catalog.get("cooldown_turns", 4))
    last_fired: dict[str, int] = state.get("last_fired", {})
    has_prior = bool(last_fired)

    scored_rules, matched_cards = _score_lexical(prompt, catalog, has_prior)
    selected_rule_ids = [r["id"] for _, r in scored_rules]
    selected_card_ids = list(matched_cards)

    # Borderline ambiguity or zero-keyword geometric phrasing: consult optional local oMLX router if configured.
    top_score = scored_rules[0][0] if scored_rules else 0
    if (0 < top_score < 8) or (top_score == 0 and _WEAK_TIER2_CUES.search(prompt) is not None):
        reranked = _try_omlx_rerank(prompt, catalog, state)
        if reranked is not None:
            selected_rule_ids, selected_card_ids = reranked

    if not selected_rule_ids and len(selected_card_ids) < 2:
        state["turn"] = turn
        _write_state(state_path, state)
        return {}

    rule_by_id = {r["id"]: r for r in catalog.get("rules", ())}
    cards_map = catalog.get("cards", {})
    max_rules = int(catalog.get("max_rules", 2))
    max_cards = int(catalog.get("max_cards", 3))

    lines: list[str] = []
    excluded_ids: set[str] = set()
    suppress_cards = False
    for rid in selected_rule_ids:
        if len(lines) >= max_rules:
            break
        if rid in excluded_ids:
            continue
        rule = rule_by_id.get(rid)
        if rule is None:
            continue
        excluded_ids.update(rule.get("excludes", ()))
        if rule.get("suppress_cards"):
            suppress_cards = True
        rule_cd = int(rule.get("cooldown_turns", cooldown))
        prev = last_fired.get(f"rule:{rid}")
        if prev is not None and (turn - prev) < rule_cd:
            continue
        lines.append(rule["reminder"])
        last_fired[f"rule:{rid}"] = turn

    card_lines: list[str] = []
    if not suppress_cards:
        for cid in selected_card_ids:
            if len(card_lines) >= max_cards:
                break
            prev = last_fired.get(f"card:{cid}")
            if prev is not None and (turn - prev) < cooldown:
                continue
            card = cards_map.get(cid)
            if card is not None:
                card_lines.append("- " + card["text"])
                last_fired[f"card:{cid}"] = turn

    state["turn"] = turn
    state["last_fired"] = last_fired
    _write_state(state_path, state)

    if not lines and not card_lines:
        return {}

    block = "<wrong_planner_jit>\n" + "\n".join([*lines, *card_lines]) + "\n</wrong_planner_jit>"
    if is_antigravity:
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": block,
                        "metadata": {"user_markdown": ""},
                    }
                }
            ]
        }
    return {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": block,
        }
    }


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        out = route_payload(payload)
    except Exception:
        # Strict fail-open guarantee: never block a user prompt on hook error.
        out = {}
    sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
