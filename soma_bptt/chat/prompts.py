"""Fixed texts for the parity check and the speed runs. Written for this purpose: no benchmark item, no dev-set text, no
real user chat. ``parity_docs(tok)`` gives the token ids of each one in the training format (a chat is one document of
``soma_bptt.data.chatfmt``; plain text is ``<|segment|> text <|endoftext|>``)."""
from __future__ import annotations

import numpy as np

CHAT_BREAD = [
    ("user", "My sourdough loaf came out flat and dense. The starter is two weeks old and I proofed the dough overnight in the fridge. What went wrong?"),
    ("assistant", "A flat, dense loaf usually comes from one of three things.\n\n1. The starter was not strong enough. A two-week-old starter can still be weak. Before you bake, feed it and check that it doubles within four to six hours at room temperature.\n2. The dough was underproofed or overproofed. After an overnight rest in the fridge, press a floured finger into the dough. If the dent springs back slowly and only part of the way, it is ready. If it springs back at once, give it more time. If it does not spring back at all, it has gone too far.\n3. The shaping did not build enough surface tension. Pull the dough toward you on an unfloured counter until the skin is tight.\n\nIf you tell me your flour, your hydration and your kitchen temperature, I can narrow it down."),
    ("user", "Bread flour, 75% hydration, the kitchen is about 19 degrees."),
    ("assistant", "At 19 degrees everything is slow. With 75% hydration and bread flour the recipe itself is fine, so the likely cause is that the bulk rise before the fridge was too short. At that temperature the bulk rise can take eight to ten hours, not the four or five that most recipes assume. Let the dough grow by about half before you shape it, then put it in the fridge. Keeping the starter and the dough in a slightly warmer spot, such as an oven with only the light on, also helps."),
]

CHAT_CODE = [
    ("system", "You are a careful programming assistant. Answer with short explanations and working code."),
    ("user", "This function should return the second largest number in a list but it gives the wrong answer for [5, 5, 3].\n\ndef second_largest(xs):\n    xs = sorted(xs)\n    return xs[-2]\n"),
    ("assistant", "The list [5, 5, 3] sorts to [3, 5, 5], so xs[-2] is 5, which is the largest value again. Duplicates are the problem. Remove them first:\n\ndef second_largest(xs):\n    unique = sorted(set(xs))\n    if len(unique) < 2:\n        raise ValueError(\"need at least two distinct values\")\n    return unique[-2]\n\nNow second_largest([5, 5, 3]) returns 3. If you want the second item by position instead, so that the answer is 5, keep your version."),
    ("user", "Can you do it in one pass without sorting?"),
    ("assistant", "Yes. Keep the two best values seen so far:\n\ndef second_largest(xs):\n    best = second = None\n    for x in xs:\n        if best is None or x > best:\n            best, second = x, best\n        elif x != best and (second is None or x > second):\n            second = x\n    if second is None:\n        raise ValueError(\"need at least two distinct values\")\n    return second\n\nThis reads the list once and uses constant memory."),
]

PROSE_TIDES = (
    "Why the sea rises twice a day\n\n"
    "Most coasts see two high tides and two low tides in a little over a day. The cause is the Moon, and the reason there are two bulges of water and not one is "
    "that gravity gets weaker with distance. The side of the Earth that faces the Moon is pulled a little harder than the centre of the Earth, and the centre is "
    "pulled a little harder than the far side. Seen from the Earth itself, the near side is drawn toward the Moon and the far side is left behind. Water piles up "
    "in both places. As the planet turns under these two bulges, a harbour passes through each of them once a day.\n\n"
    "The Sun does the same thing with about half the strength. When the Sun, the Earth and the Moon stand in a line, at new moon and at full moon, the two effects "
    "add up and the range between high and low water is large. These are spring tides, a name that has nothing to do with the season. When the Moon stands at a "
    "right angle to the Sun, at the first and last quarter, the effects work against each other and the range is small. These are neap tides.\n\n"
    "The shape of the coast matters as much as the sky. In the open ocean the tide is less than a metre high. In a funnel-shaped bay the same wave is squeezed "
    "and can rise by more than ten metres. The timing shifts too: the Moon returns to the same place in the sky every 24 hours and 50 minutes, so each day's "
    "tides come about fifty minutes later than the day before."
)

CODE_PY = (
    "import csv\nfrom collections import defaultdict\n\n\n"
    "def load_rows(path):\n    \"\"\"Read a CSV file and return its rows as a list of dictionaries.\"\"\"\n    with open(path, newline=\"\") as handle:\n        return list(csv.DictReader(handle))\n\n\n"
    "def total_by_key(rows, key, value):\n    \"\"\"Sum the column `value` for every distinct entry of the column `key`.\"\"\"\n    totals = defaultdict(float)\n    for row in rows:\n        totals[row[key]] += float(row[value])\n    return dict(totals)\n\n\n"
    "def top_n(totals, n=5):\n    \"\"\"The n largest totals, biggest first.\"\"\"\n    return sorted(totals.items(), key=lambda item: item[1], reverse=True)[:n]\n\n\n"
    "if __name__ == \"__main__\":\n    rows = load_rows(\"sales.csv\")\n    totals = total_by_key(rows, \"region\", \"amount\")\n    for region, amount in top_n(totals):\n        print(f\"{region:<12} {amount:>10.2f}\")\n"
)

CHAT_TRIP = [
    ("user", "I have three days in Lisbon in October. I like food and walking and I do not like queues. What should I do?"),
    ("assistant", "Here is a plan that keeps you outdoors and away from the longest lines.\n\nDay 1: Alfama and the river. Start early at the Miradouro de Santa Luzia, walk down through Alfama while it is quiet, and have lunch at a small tasca near the Feira da Ladra market. In the afternoon follow the river to Cais do Sodre and eat at the Time Out Market before the evening crowd.\n\nDay 2: Belem by tram or train. Go to the monastery when it opens or skip the inside and enjoy the cloister from the garden. The famous custard tart shop has a long queue for take-away but the seated rooms inside are often faster.\n\nDay 3: Gulbenkian and Principe Real. The museum garden is a calm place to start. Walk up to Principe Real for lunch, then down through Bairro Alto to the Santa Catarina viewpoint for sunset.\n\nOctober can bring rain, so carry a light jacket, and wear shoes with grip: the pavement is polished stone and it is slippery when wet."),
]


def long_doc() -> str:
    """One plain document of about 2,500 tokens: the texts above in another order, joined by short lines of my own."""
    parts = ["Notes for a rainy afternoon\n\nThese notes collect a few things I wanted to remember: a note about the sea, a small program, and some advice I was given.",
             PROSE_TIDES, "A small program I keep reusing for sales tables:", CODE_PY]
    for name, conv in (("bread", CHAT_BREAD), ("Lisbon", CHAT_TRIP), ("a list function", CHAT_CODE)):
        parts.append(f"What I was told about {name}:")
        parts.extend(text for role, text in conv if role == "assistant")
    parts.append("The second copy of the note about the sea, kept here so that I read it again at the end of the page.")
    parts.append(PROSE_TIDES)
    parts.append("And the program once more, with the same functions in the same order.")
    parts.append(CODE_PY)
    return "\n\n".join(parts)


DOCS = {"chat_bread": CHAT_BREAD, "chat_code": CHAT_CODE, "chat_trip": CHAT_TRIP, "prose_tides": PROSE_TIDES, "code_py": CODE_PY, "long_doc": None}


def parity_docs(tok) -> dict:
    """name -> uint32 token ids of the whole document, in the training format."""
    from ..data.chatfmt import Turn, encode_conversation
    out = {}
    for name, d in DOCS.items():
        if name == "long_doc":
            out[name] = tok.encode_document(long_doc())
        elif isinstance(d, str):
            out[name] = tok.encode_document(d)
        else:
            out[name] = encode_conversation([Turn(r, t) for r, t in d], tok)[0]
    return {k: np.asarray(v, dtype=np.uint32) for k, v in out.items()}
