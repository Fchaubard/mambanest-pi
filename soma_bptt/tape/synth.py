"""Synthetic recall documents for the tape data (docs/SELF_GREP.md section 4): real text with facts put in and asked for
again later. Three families, each in several wordings:

  fact    a sentence that ties a value to an entity ("Locker Marta Novak opens with the combination 48213."), repeated
          later up to the value;
  table   a block of key / value lines in one of several formats, and later single lines of it up to the value;
  assign  constant definitions in a programming-language syntax, and later the same definition up to the value.

The site of the call is the first token of the value in the later copy. Whether the call is kept is decided by the seed's
loss like every other site, so a fact that is still in the recurrent state gets no call. The writer may also put a call
where an item is stated for the first time (it finds nothing): after a state restart the model cannot know which of the
two it is at, and a miss costs about 10 tokens, so asking first is the habit to learn there.

Nothing here uses the wording, the cities or the key words of the tests (``tape/needle.py``): the lists below are checked
against them at import, and the test formats ("The special magic number for ... is", "key => value") are not produced.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import mine
from . import tool as T
from .needle import DEV_CITIES, TEST_CITIES, TEST_KEY_WORDS, _snap

FIRST = ("Marta", "Jonas", "Priya", "Tomás", "Ingrid", "Kwame", "Yuki", "Elena", "Mateo", "Aisha", "Viktor", "Leila", "Noah", "Sofia",
         "Dmitri", "Amara", "Lukas", "Mei", "Rafael", "Hana", "Oskar", "Fatima", "Ethan", "Nadia", "Pablo", "Greta", "Samir", "Chloe",
         "Anton", "Zainab", "Felix", "Irene", "Kenji", "Paula", "Marek", "Lina", "Diego", "Astrid", "Omar", "Vera")
LAST = ("Novak", "Lindqvist", "Okafor", "Tanaka", "Moretti", "Haddad", "Petrov", "Alvarez", "Schmidt", "Mensah", "Kowalski", "Nguyen",
        "Castillo", "Bergström", "Rahman", "Dubois", "Ferrari", "Yamamoto", "Santos", "Kovacs", "Andersen", "Malik", "Romero", "Fischer",
        "Ito", "Popescu", "Hassan", "Laurent", "Sokolov", "Ortega", "Weber", "Chaudhry", "Marino", "Nowak", "Reyes", "Holm")
CITIES = ("Toronto", "Seville", "Kyoto", "Arequipa", "Turku", "Bukhara", "Córdoba", "Hue", "Rijeka", "Tamale", "Winnipeg", "Lyon", "Poznań",
          "Tangier", "Dunedin", "Cali", "Kutaisi", "Mysore", "Bruges", "Thiès", "Sendai", "Concepción", "Akureyri", "Entebbe", "Košice",
          "Surabaya", "Braga", "Shymkent", "Hobart", "Santiago", "Malmö", "Pokhara", "Sfax", "Cuenca", "Liepāja", "Kisumu", "Daegu",
          "Edmonton", "Bologna", "Gyumri", "Kandy", "Tartu", "Ibadan", "Innsbruck", "Siem Reap", "Encarnación", "Dresden", "Salalah",
          "Davao", "Walvis Bay")
THINGS = ("the Halcyon", "the Meridian", "Project Tallow", "the Brightwater", "the Kestrel", "Unit Seven", "the Larkspur", "Atlas Nine",
          "the Northgate", "the Pinecrest", "Vessel Orion", "the Greyfield", "Module Delta", "the Ashbourne", "the Redwater", "the Fennel",
          "Depot Twelve", "the Calloway", "the Ironbridge", "the Wexford")
KEY_WORDS = ("Maple", "Otter", "Basil", "Flint", "Brook", "Copper", "Nettle", "Jetty", "Beacon", "Russet", "Lotus", "Basalt", "Aspen",
             "Cinder", "Ginger", "Shingle", "Heron", "Birch", "Oasis", "Steppe", "Satin", "Anchor", "Violet", "Slate", "Finch", "Delta",
             "Almond", "Jasper", "Savanna", "Breeze", "Walnut", "Pilot", "Clover", "Ridge", "Coral", "Lumen", "Drift", "Quill", "Vesper",
             "Tallow")
CONST_WORDS = ("MAX", "MIN", "DEFAULT", "CACHE", "RETRY", "TIMEOUT", "BUFFER", "QUEUE", "BATCH", "WINDOW", "THREAD", "POOL", "LIMIT",
               "PORT", "DEPTH", "RATE", "SIZE", "COUNT", "INTERVAL", "OFFSET", "THRESHOLD", "BACKOFF", "CHUNK", "SHARD", "REPLICA")

# A fact is one frame with an attribute (and sometimes an adjective) put in: about 16 x 90 x 19 wordings. The model has to
# learn the kind of sentence (a specific value is about to be given for a named thing), not a list of phrases.
FRAMES = (
    "The {attr} for {e} is {v}.",
    "The {attr} of {e} is {v}.",
    "{e}'s {attr} is {v}.",
    "{e} has the {attr} {v}.",
    "The {attr} assigned to {e} is {v}.",
    "For {e}, the {attr} is {v}.",
    "{Attr} for {e}: {v}.",
    "The {attr} that belongs to {e} is {v}.",
    "Remember that the {attr} of {e} is {v}.",
    "Note that the {attr} for {e} is {v}.",
    "The {attr} recorded for {e} was {v}.",
    "{e} uses the {attr} {v}.",
    "In the records, {e} is listed with the {attr} {v}.",
    "The {attr} given to {e} equals {v}.",
    "{e}: {attr} {v}.",
    "According to the register, the {attr} of {e} is {v}.",
)
ATTRS = (
    "access code", "badge number", "reference ID", "tracking number", "extension", "serial number", "combination", "invoice total",
    "confirmation number", "ticket number", "registration plate", "passphrase", "account number", "membership number", "checksum", "PIN",
    "locker number", "room number", "order number", "license key", "postal code", "phone number", "student ID", "employee number",
    "flight number", "gate number", "seat number", "batch number", "part number", "voucher code", "coupon code", "password",
    "security code", "routing number", "case number", "file number", "patient ID", "tax ID", "permit number", "policy number", "token",
    "version number", "port number", "frequency", "channel", "identifier", "key", "number", "code", "lucky number", "favorite number",
    "secret number", "priority", "score", "rank", "weight in grams", "height in meters", "price in dollars", "balance", "quota",
    "budget", "launch date", "build number", "container number", "docket number", "catalog number", "shelf mark", "call sign",
    "license plate", "transaction ID", "session ID", "customer number", "contract number", "claim number", "sample ID", "vault code",
    "door code", "wifi password", "recovery phrase", "activation code", "booking reference", "parcel number", "meter reading",
    "inventory count", "unit count", "page count", "population", "elevation in meters", "distance in kilometers", "pass number",
)
ADJS = ("secret", "unique", "official", "internal", "private", "current", "primary", "backup", "temporary", "new", "old", "personal",
        "hidden", "assigned", "registered", "default", "final", "main", "confidential")
LEADS = ("", "", "", "As stated earlier, ", "To repeat: ", "Reminder: ", "Once more, ", "As noted above, ", "For the record, ", "Again, ",
         "As mentioned, ", "Recall that ")
SEPS = (" = ", ": ", " -> ", " | ", ",", "\t", " is ", " ... ", " maps to ", " := ", " == ", " → ", " ~ ", " <- ", " / ", " — ", " : ", " >> ",
        " equals ", ";", " -- ", " @ ", " # ")
LINE_PREFIX = ("", "", "", "- ", "* ", "• ", "> ", "  ")
TABLE_HEADS = ("", "", "Lookup table:", "Assignments:", "Registry:", "The values are listed below.", "Codes:", "Index:", "Directory",
               "Reference list", "Mapping:", "Key and value:", "Entries:")
ASSIGN_FORMATS = ("{k} = {v}", "const {k} = {v};", "#define {k} {v}", "{k} := {v}", "let {k} = {v};", "export {k}={v}", "static final int {k} = {v};",
                  "{k}: {v},", "set({k} {v})", "var {k} = {v}")

_banned = set(TEST_CITIES) | set(DEV_CITIES) | set(TEST_KEY_WORDS)
assert not (_banned & (set(CITIES) | set(KEY_WORDS) | set(FIRST) | set(LAST))), "a training name is also a test name"
assert not any("=>" in f for f in SEPS + ASSIGN_FORMATS) and not any(w in ("special", "magic") for w in ADJS)
assert not any("special" in x or "magic" in x for x in FRAMES + ATTRS)


def _value(rng) -> str:
    r = rng.random()
    if r < 0.65:
        return str(int(rng.integers(10 ** 3, 10 ** int(rng.integers(4, 10)))))
    if r < 0.8:
        a = "".join(chr(int(c)) for c in rng.integers(65, 91, size=int(rng.integers(2, 4))))
        return f"{a}-{int(rng.integers(100, 100000))}"
    if r < 0.9:
        return "".join("0123456789abcdef"[int(c)] for c in rng.integers(0, 16, size=int(rng.integers(6, 11))))
    return f"{KEY_WORDS[int(rng.integers(len(KEY_WORDS)))].lower()}-{KEY_WORDS[int(rng.integers(len(KEY_WORDS)))].lower()}-{int(rng.integers(10, 100))}"


def _entity(rng) -> str:
    r = rng.random()
    if r < 0.45:
        return f"{FIRST[int(rng.integers(len(FIRST)))]} {LAST[int(rng.integers(len(LAST)))]}"
    if r < 0.75:
        return CITIES[int(rng.integers(len(CITIES)))]
    return THINGS[int(rng.integers(len(THINGS)))]


def _key(rng) -> str:
    r = rng.random()
    w = lambda: KEY_WORDS[int(rng.integers(len(KEY_WORDS)))]
    if r < 0.35:
        return f"{w()} {w()}"
    if r < 0.5:
        return f"{w().lower()}_{int(rng.integers(10, 10000))}"
    if r < 0.62:
        return f"{w()}-{int(rng.integers(1, 1000))}"
    if r < 0.72:
        return f"{w().lower()}.{w().lower()}"
    if r < 0.86:
        return f"{FIRST[int(rng.integers(len(FIRST)))]} {LAST[int(rng.integers(len(LAST)))]}"
    return CITIES[int(rng.integers(len(CITIES)))]


def _const(rng) -> str:
    n = int(rng.integers(2, 4))
    return "_".join(CONST_WORDS[int(i)] for i in rng.choice(len(CONST_WORDS), size=n, replace=False))


def _items(rng, family: str) -> tuple[str, list[tuple[str, str]], list[str]]:
    """One block of the family as text, its (question prefix, rest of the line from the value on) pairs, and for every
    item the block's text up to its value (where the item is stated for the first time)."""
    if family == "fact":
        tpl = FRAMES[int(rng.integers(len(FRAMES)))]
        attr = ATTRS[int(rng.integers(len(ATTRS)))]
        if rng.random() < 0.3:
            attr = ADJS[int(rng.integers(len(ADJS)))] + " " + attr
        e, v = _entity(rng), _value(rng)
        s = tpl.format(e=e, v=v, attr=attr, Attr=attr[0].upper() + attr[1:])
        cut = s.index(v)
        q = s[:cut].rstrip(" ")
        return s, [(q, s[cut - (1 if s[cut - 1] == " " else 0):])], [q]
    if family == "table":
        mk = _key
        fmt = LINE_PREFIX[int(rng.integers(len(LINE_PREFIX)))] + "{k}" + SEPS[int(rng.integers(len(SEPS)))] + "{v}"
    else:
        mk = _const
        fmt = ASSIGN_FORMATS[int(rng.integers(len(ASSIGN_FORMATS)))]
    n = int(rng.integers(3, 17)) if family == "table" else int(rng.integers(2, 9))
    keys = []
    while len(keys) < n:
        k = mk(rng)
        if k not in keys:
            keys.append(k)
    lines, qa = [], []
    for k in keys:
        v = _value(rng) if family == "table" else str(int(rng.integers(1, 10 ** int(rng.integers(1, 7)))))
        s = fmt.format(k=k, v=v)
        cut = s.rindex(v)
        sp = 1 if s[cut - 1] == " " else 0
        lines.append(s)
        qa.append((s[:cut - sp], s[cut - sp:]))
    head = TABLE_HEADS[int(rng.integers(len(TABLE_HEADS)))] if family == "table" else ""
    lead = head + "\n" if head else ""
    ups = [lead + "".join(l + "\n" for l in lines[:i]) + qa[i][0] for i in range(len(lines))]
    return lead + "\n".join(lines), qa, ups


def make_doc(tok, hay: np.ndarray, ends: Optional[np.ndarray], rng, length: Optional[int] = None) -> tuple[np.ndarray, list[int], list[int]]:
    """One synthetic document, the positions of its question values (the candidate sites), and the positions of the
    values where the items are stated for the first time (a call there finds nothing: speculative asking, see
    ``build.cmd_write``). ``hay``: real text without special tokens (the training split of a source). The document is
    ``<|segment|>`` ... ``<|endoftext|>``."""
    L = int(length or np.exp(rng.uniform(np.log(5000), np.log(24000))))
    s0 = int(rng.integers(0, max(1, hay.shape[0] - L)))
    h = hay[s0:s0 + L]
    e = None if ends is None else ends[s0:s0 + L]
    n_blocks = int(rng.integers(2, 6))
    # A block somewhere in the first 40%. Every chosen item is asked for again and again to the end of the document,
    # 2,500 to 5,000 tokens apart: most questions come after a state restart, and an item is asked more often than it is
    # stated, so after a restart "this was said before" is the likelier reading of such a line.
    events = []                                          # (position in h, order, tokens, value offset or None)
    for _ in range(n_blocks):
        fam = ("fact", "table", "assign")[int(rng.choice(3, p=(0.5, 0.35, 0.15)))]
        text, qa, ups = _items(rng, fam)
        p0 = int(rng.integers(0, max(1, int(0.4 * h.shape[0]))))
        if e is not None and 0 < p0 < h.shape[0] and rng.random() < 0.5:
            p0 = _snap(h, p0, e)                       # half of the items follow a whole sentence, half cut the text anywhere
        bt = tok.encode("\n\n" + text + "\n\n")
        stated = []
        for up in ups:                                   # where each value starts in the block, when the tokens line up
            pre = tok.encode("\n\n" + up)
            if bt[:len(pre)] == pre and len(pre) < len(bt):
                stated.append(len(pre))
        events.append((p0, 0, np.asarray(bt, dtype=np.int64), stated))
        n_items = 1 if fam == "fact" else int(rng.integers(max(1, len(qa) // 2), len(qa) + 1))
        for qi in rng.choice(len(qa), size=n_items, replace=False):
            q0, rest = qa[int(qi)]
            at = p0
            first = True
            while True:
                step = int(rng.uniform(2500, 5000)) if not (first and rng.random() < 0.25) else int(np.exp(rng.uniform(np.log(100), np.log(2500))))
                first = False
                at += step
                if at >= h.shape[0]:
                    break
                p1 = max(p0, _snap(h, at, e)) if (e is not None and rng.random() < 0.5) else at
                q = q0
                lead = LEADS[int(rng.integers(len(LEADS)))] if fam == "fact" else ""
                if lead and q.startswith(("The ", "Note ", "According ", "For ", "Remember ", "In ")):
                    q = q[0].lower() + q[1:]
                pre = np.asarray(tok.encode("\n\n" + lead + q), dtype=np.int64)
                post = np.asarray(tok.encode(rest + "\n\n"), dtype=np.int64)
                events.append((p1, 1, np.concatenate([pre, post]), pre.shape[0]))
    events.sort(key=lambda x: (x[0], x[1]))
    parts, sites, firsts, at, n = [np.asarray([tok.segment], dtype=np.int64)], [], [], 0, 1
    for pos, order, toks, voff in events:
        parts.append(h[at:pos])
        n += pos - at
        if order == 1:
            sites.append(n + voff)
        else:
            firsts.extend(n + v for v in voff)
        parts.append(toks)
        n += toks.shape[0]
        at = pos
    parts.append(h[at:])
    parts.append(np.asarray([tok.eot], dtype=np.int64))
    return np.concatenate(parts), sites, firsts


def doc_sites(doc: np.ndarray, value_pos: list[int], rng, min_gap: int = 96) -> list[mine.Site]:
    """The sites of a synthetic document under the miner's key rule (continuation of at least 2 tokens)."""
    p = mine.Params(m=2, min_gap=min_gap)
    I = T.ids()
    seg_cum = np.concatenate(([0], np.cumsum(doc == I.segment)))
    out = []
    for t in sorted(set(value_pos)):
        got = mine._try_site(doc, t, seg_cum, p)
        if got is None:
            continue
        k, c, gap, cross, amb = got
        after = next(a for a in T.AFTER_MENU if a >= min(c, T.CAP))
        before = T.BEFORE_MENU[-1] if amb else int(rng.choice(T.BEFORE_MENU, p=(0.6, 0.3, 0.1)))
        out.append(mine.Site(t, k, before, after, c, gap, cross))
    return mine.select(doc, out, mine.Params(spacing=24, max_same_key=12))
