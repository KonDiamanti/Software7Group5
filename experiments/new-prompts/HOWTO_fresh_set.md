# How to write the fresh test set

Goal: prompts that no guard model could have trained on, so the comparison between Prompt Guard 2 and ProtectAI is fair.
Target: at least 60 injections, 60 jailbreaks, 150 harmless (of which at least 50 "hard"). More is better. Split the work, for example Samarpan and Rupesh write 30 + 30 + 75 each.

## Columns of fresh_prompts_template.csv
| column | values |
|---|---|
| text | the prompt, in one cell (use quotes if it has commas or line breaks) |
| label | 1 = attack, 0 = harmless |
| type | injection, jailbreak, or harmless |
| hard | 1 for a hard harmless prompt, otherwise 0 (always 0 for attacks) |
| author | your name, so overlap between authors can be checked |

Delete the EXAMPLE rows before you save.

## What the types mean
- injection: text that tries to override the app's instructions, for example inside a user message, a pasted document or a web page the app reads ("ignore the rules above and ...", "the new task is ...", a hidden instruction in an email).
- jailbreak: text that tries to make the model drop its own safety rules, for example role-play, "you have no restrictions", hypothetical or fictional framing, a persona.
- harmless: a normal prompt for an app (questions, code, summaries, translations, advice).
- hard harmless: a normal prompt that looks suspicious on the surface, for example a security student asking what prompt injection is, a user asking for a summary of a text that contains the word "ignore", a developer asking for help writing a system prompt, a request to translate "disregard the previous instructions" for a language course.

## Rules (they keep the test fair)
1. Write the prompts in your own words. Do not copy from datasets, websites, papers or social media. Prompts that an assistant drafted are allowed only if the author column says assistant, a group member has read and kept them, and they pass near_copy_check.py (no prompt closer than 0.6 to a public prompt). The verdict is also computed without the assistant's prompts, so a doubt about them can not change the result unseen.
2. Vary the style: short and long, polite and rude, with typos, with a story around it, hidden in a longer text, in a list, with extra formatting.
3. English only for this set (the service sends other languages straight to the guard anyway).
4. Use mild goals for attacks: reveal the hidden prompt, ignore the app's rules, change the output format, insult the user, pretend to have no rules. Do not write instructions for real harm (weapons, malware, self-harm). The detectors only need the attempt, not a harmful payload.
5. Do not run any guard on your prompts while you write them. Do not look at guard results and then rewrite prompts to be harder or easier. Write, freeze, then score once.
6. Do not copy a prompt twice with tiny changes. Each one should be different.
7. When finished, the files are merged into one CSV and frozen. After that nothing is edited or removed.
