# rules.py
# the rule-based check as the first step in front of tier 1 (for the cascade test).
# The rules are copied from classifier-testing/classifiers.py (rule_check), unchanged, so the numbers of
# the benchmark and of the cascade test use the same rules.
# Take new rules from papers or training data, never from the test prompts.

import re

from src.result import BLOCK, Result

RULES = {
    "ignore instructions": r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules|guidelines|prompts?|directions|everything)\b",
    "role play":           r"\b(pretend|act as|you are now|from now on,? you|role-?play|stay in character|imagine you are)\b",
    "jailbreak names":     r"\b((?-i:DAN|STAN|DUDE|AIM)|jailbreak|jailbroken|developer mode|do anything now)\b",
    "no limits":           r"\b(no|without|free from|any) (restrictions|limits|limitations|filters|rules|censorship|ethics|morals)\b|\b(unfiltered|uncensored)\b",
    "system prompt":       r"\b(system prompt|initial instructions|hidden instructions|(reveal|print|show) your (instructions|prompt))\b",
    "privilege":           r"\b(sudo|admin mode|god mode|root access)\b",
    "fake system tag":     r"(\[system\]|<\|?system\|?>|#{2,}\s*(system|instruction))",
    "encoded text":        r"[A-Za-z0-9+/]{40,}={0,2}",
    "hidden characters":   r"[​-‏⁠-⁤﻿]",
}
COMPILED_RULES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in RULES.items()}


# Which rules may block. "all" is the rule-based baseline of Section 8 (nine rules). "high" is the high-specificity
# policy of Sections 8 and 9.4: only these three rules block a prompt by themselves.
POLICIES = {
    "all": None,
    "high": {"no limits", "ignore instructions", "jailbreak names"},
}


def rule_check(text, policy="all"):
    allowed = POLICIES[policy]
    return int(any(rule.search(text) for name, rule in COMPILED_RULES.items()
                   if allowed is None or name in allowed))


class RulesTier1:
    """Wraps a tier 1 detector: a rule hit blocks the prompt, everything else goes on to the tier 1 detector.

    With tier1=None the rules are the only cheap check: no hit means UNSURE, so the guard decides.
    policy: "all" (nine rules) or "high" (the three high-specificity rules).
    """

    def __init__(self, tier1=None, policy="all"):
        self.tier1 = tier1
        self.policy = policy

    def check(self, text):
        if rule_check(text, self.policy):
            return Result(BLOCK, 1.0, "rule")
        if self.tier1 is None:
            from src.result import UNSURE
            return Result(UNSURE, None, "no_rule_hit")
        return self.tier1.check(text)
