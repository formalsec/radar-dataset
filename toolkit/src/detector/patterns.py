"""Pattern categories from patterns_verified.json and matching a call against them."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Patterns:
    """Every pattern category the analyses use, loaded once from
    patterns_verified.json and handed to each file's analysis as one object.
    A category missing from the JSON is None."""
    agent_creation: "CompiledCategory | None"
    agent_calls: "CompiledCategory | None"
    rag_creation: "CompiledCategory | None"
    rag_writes: "CompiledCategory | None"
    rag_reads: "CompiledCategory | None"
    tool_definition: "CompiledCategory | None"
    # category -> framework -> language(s) its patterns were written for;
    # a framework absent here is unrestricted
    framework_languages: dict

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))["categories"]

        def category(name):
            data = raw.get(name)
            return CompiledCategory(data["frameworks"], data["generic"]) if data else None

        return cls(
            agent_creation=category("agent_creation"), agent_calls=category("agent_calls"),
            rag_creation=category("rag_creation"), rag_writes=category("rag_writes"),
            rag_reads=category("rag_reads"), tool_definition=category("tool_definition"),
            framework_languages={name: data.get("framework_languages", {}) for name, data in raw.items()},
        )


class CompiledCategory:
    """
    Precompiled regexes for one category's frameworks + generic buckets,
    PLUS a length-sorted merged list used for single-call attribution.

    Why the merged list is needed: several frameworks share overlapping
    patterns (e.g. Agno's bare "Agent(" is a plain substring of AutoGen's
    "AssistantAgent("). match_constructor_text (used for subclass-base
    resolution and single-call-site attribution) needs exactly one answer
    per call, and
    checking frameworks in alphabetical dict order let a short, generic
    pattern from an earlier-alphabetical framework win over a more
    specific pattern from a later one -- confirmed as a real bug via
    testing against AI-Citizen/SolidGPT (an AutoGen file, misattributed
    to Agno). Fix: check the MOST SPECIFIC (longest) pattern first,
    regardless of which framework it belongs to.
    """
    __slots__ = ("frameworks", "generic", "_ranked")

    def __init__(self, frameworks_raw, generic_raw):
        self.frameworks = {
            name: self._compile_all(patterns)
            for name, patterns in frameworks_raw.items()
        }
        self.generic = {
            name: self._compile_all(patterns)
            for name, patterns in generic_raw.items()
        }
        # Rank: (1) any real framework pattern beats any generic-bucket
        # pattern, ALWAYS -- a generic bucket is a deliberately broad
        # catch-all and should never outrank a framework-specific match
        # just because its regex text happens to be longer (e.g. the
        # generic "\\bAgent\\s*\\(" is textually longer than the
        # framework-specific "Agent(" despite being LESS specific).
        # (2) within the same tier, longer pattern text first, as a
        # reasonable specificity proxy (e.g. "AssistantAgent(" over "Agent(").
        #
        # Two frameworks sharing the EXACT same literal pattern (Agno and
        # CrewAI both list a bare "Agent(") cannot be told apart by length
        # at all -- ranking alone would break that tie by insertion order,
        # which is meaningless. That case is handled downstream instead, by
        # frameworks_for_call_identifier + match_constructor_text: the
        # call's own name is resolved through THIS FILE's import statements,
        # so `from crewai import Agent` settles it as CrewAI and
        # `from agno.agent import Agent` as Agno. Ranking narrows the
        # candidates; imports confirm the answer.
        merged = []
        for label, compiled in self.frameworks.items():
            for pattern_str, regex in compiled:
                merged.append((pattern_str, label, regex, False))
        for label, compiled in self.generic.items():
            for pattern_str, regex in compiled:
                merged.append((pattern_str, label, regex, True))
        self._ranked = sorted(merged, key=lambda t: (t[3], -len(t[0])))

    @staticmethod
    def _compile_all(patterns):
        compiled = []
        for p in patterns:
            try:
                compiled.append((p, re.compile(p)))
            except re.error:
                compiled.append((p, re.compile(re.escape(p))))
        return compiled


def match_constructor_text(call_or_base_text, category, imported_frameworks=None, require_confirmation=True):
    """
    Two different uses need two different strictness levels here:

    1. IDENTITY resolution (require_confirmation=True, the default) --
       "which framework is this creation?" A framework-specific pattern is
       only trusted if the file's own imports actually confirm it. If
       nothing confirms a specific framework, this returns the best
       GENERIC match instead (a generic label like "Direct Agent" isn't a
       wrong specific guess -- it's honestly saying "something agent-shaped
       was found, framework unconfirmed"). If there's no generic match
       either, returns None rather than guessing a specific framework with
       no evidence behind it.

    2. ROLE-ONLY checks (require_confirmation=False) -- used by the
       write/read/call detection below, where this function's return value
       is only checked with `is None` to decide "does this call even look
       like a write/read/call at all." The actual framework for those
       comes from a completely separate mechanism (looking up which
       variable the call was made on, via store_framework_by_var /
       agent_framework_by_var) -- so applying import-confirmation HERE was
       a real bug: it caused every write/read/call whose verb only exists
       under a framework-specific row (not a generic one) to stop
       registering as a write/read/call at all. Confirmed by testing
       (`kb.add(...)` after `from chromadb import Chroma` stopped showing
       up in write_sites once this function got stricter). Fixed by
       skipping the confirmation requirement for this use case -- it never
       needed it in the first place.

    Trade-off, stated plainly, for use case 1: if MODULE_TO_FRAMEWORK
    doesn't yet cover a framework's real import name, a genuine agent/store
    using that framework will now go undetected here rather than being
    (possibly wrongly) guessed. Deliberate choice: "say nothing" over
    "confidently name the wrong framework."
    """
    if category is None:
        return None
    if not require_confirmation:
        for pattern_str, label, regex, _is_generic in category._ranked:
            if regex.search(call_or_base_text):
                return label
        return None
    generic_match = None
    for pattern_str, label, regex, is_generic in category._ranked:
        if not regex.search(call_or_base_text):
            continue
        if not is_generic:
            if imported_frameworks and label in imported_frameworks:
                return label  # confirmed by import -- highest confidence, stop here
            continue  # unconfirmed specific-framework match -- do NOT guess it
        if generic_match is None:
            generic_match = label
    return generic_match
