"""Which tools the model gets, and where that is set: the ``--tools`` flag, then ``mambanest.toml``, then the release's default.

    off                          a chat only
    on                           read, bash, edit, write and the web tools
    read,bash,edit,write,web     any subset; web = web_search and web_fetch
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILTIN = ("read", "bash", "edit", "write")
CONFIG_FILES = (REPO / "mambanest.toml", Path.home() / ".config" / "mambanest-pi" / "mambanest.toml")
WEB_EXTENSION = Path(__file__).resolve().parent / "pi" / "web.ts"
PROVIDER_EXTENSION = Path(__file__).resolve().parent / "pi" / "mambanest.ts"

# Measured on a MacBook Pro with the base M5 chip and 16 GB, through pi 1.6.1 (tokens per second while writing).
TOK_S = {1: 333, 4: 189}


def parse_tools(spec) -> dict:
    """``off`` | ``on`` | a comma list of read, bash, edit, write, web -> {"builtin": [...], "web": bool}. True / False mean on / off."""
    if isinstance(spec, bool):
        spec = "on" if spec else "off"
    if isinstance(spec, (list, tuple)):
        spec = ",".join(str(x) for x in spec)
    s = str(spec or "off").strip().lower()
    if s in ("off", "none", "no", "false", "0", ""):
        return {"builtin": [], "web": False}
    if s in ("on", "all", "yes", "true", "1"):
        return {"builtin": list(BUILTIN), "web": True}
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in names if x not in BUILTIN + ("web",)]
    if bad:
        raise ValueError(f"tools: {bad[0]!r} is not one of off, on, {', '.join(BUILTIN)}, web")
    return {"builtin": [x for x in BUILTIN if x in names], "web": "web" in names}


def config_tools(files=None):
    """The ``tools`` entry of the first config file that has one (``[pi] tools = "bash,read,web"``, or ``tools = ...`` at the
    top); None when no file says. A file that is not valid TOML is an error the user must see."""
    import tomllib
    for f in (CONFIG_FILES if files is None else files):
        try:
            d = tomllib.loads(Path(f).read_text())
        except FileNotFoundError:
            continue
        except tomllib.TOMLDecodeError as ex:
            raise ValueError(f"{f} is not valid TOML: {ex}") from None
        v = (d.get("pi") or {}).get("tools", d.get("tools"))
        if v is not None:
            return v
    return None


def tools_choice(flag, release_default, files=None) -> tuple:
    """(choice, where it came from): the flag wins over the config file, the config file over the release's default."""
    if flag not in (None, "", False):
        return parse_tools(flag), "--tools"
    c = config_tools(files)
    if c is not None:
        return parse_tools(c), "mambanest.toml"
    return parse_tools(release_default), "the default"


def describe(choice: dict) -> str:
    names = choice["builtin"] + (["web"] if choice["web"] else [])
    return ", ".join(names) if names else "off"


def speed_note(k: int) -> str:
    if k == 1:
        return f"1 body (the seed alone): about {TOK_S[1]} tokens per second on a base M5. The default is 4 (the seed and the router's 3 experts)."
    return (f"{k} bodies (the seed and the router's {k - 1} expert{'s' if k > 2 else ''}; the seed is always one)" + (f": about {TOK_S[k]} tokens per second on a base M5" if k in TOK_S else "")
            + f". --k 1 = the seed alone, about {TOK_S[1]} tokens per second.")
