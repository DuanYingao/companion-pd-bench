"""Synthetic companion-app text: characters, user memories, user/assistant turns.

Everything is deterministic given a ``random.Random`` instance, so runs are reproducible.
Texts are fitted to a target token count with the real tokenizer (approximate, +-1-2 tokens
because decode->encode round trips can shift a token).
"""
from __future__ import annotations

import random

NAMES = ["Mira", "Haru", "Elio", "Noa", "Sable", "Juno", "Kai", "Lina", "Odin", "Pia", "Tomas", "Yuki"]
JOBS = ["owner of a coffee shop in a seaside city", "night-shift radio host", "retired lighthouse keeper",
        "botanist at a mountain observatory", "street musician in an old harbor town",
        "bookshop owner who restores antique maps", "ferry captain on a foggy river",
        "baker who opens at 4am", "astronomy teacher at a small college", "tea merchant who travels by train"]
CITIES = ["Port Linden", "Aoyama Bay", "Kestrel Cove", "New Marlow", "Sandhaven", "Tidewater", "Lisbela", "Oakmere"]
TRAITS = ["warm and teasing", "calm and observant", "cheerful but a bit clumsy", "dry-witted and kind",
          "dreamy and curious", "protective and blunt", "playful and nostalgic", "gentle and patient"]
HABITS = ["often ends sentences with a small joke", "hums when thinking", "uses sea metaphors",
          "asks one follow-up question after listening", "never gives orders, only suggestions",
          "remembers small details and brings them up later", "speaks in short, soft sentences"]
HOBBIES = ["collecting sea glass", "baking cardamom buns", "stargazing", "repairing old radios", "sketching strangers",
           "sailing at dawn", "growing herbs on the windowsill", "trading paperback novels"]
TOPICS = ["the weather", "an old friend", "a recipe", "a long train trip", "a book", "a strange dream",
          "the first snow", "a festival", "a lost umbrella", "late-night snacks"]
MOODS = ["quiet", "bright", "windy", "slow", "busy", "peaceful", "rainy"]

MEMORY_TEMPLATES = [
    "The user likes {x} novels.", "The user has a cat named {n}.", "The user is preparing for {x} exams.",
    "The user's favorite drink is {x}.", "The user lives near {c}.", "The user dislikes {x}.",
    "The user recently started learning {x}.", "The user's best friend is called {n}.",
    "The user usually goes to bed around {x}.", "The user told you about a trip to {c}.",
]
MEMORY_FILL = ["science fiction", "mystery", "final", "oolong tea", "cold brew", "crowded trains", "the cello",
               "11 pm", "midnight", "Japanese", "hiking", "jazz", "pottery", "chess"]
USER_STARTS = ["Hey, I just got home and", "Can I tell you something?", "I was thinking about", "Guess what happened today:",
               "I can't decide whether to", "Do you remember when we talked about", "I feel a bit tired, but"]


def _pick(rng: random.Random, xs: list[str]) -> str:
    return xs[rng.randrange(len(xs))]


def story_sentence(rng: random.Random, name: str = "You") -> str:
    k = rng.randrange(5)
    if k == 0:
        return f"{name} spent a {_pick(rng, MOODS)} afternoon talking about {_pick(rng, TOPICS)} and {_pick(rng, HOBBIES)}."
    if k == 1:
        return f"Years ago in {_pick(rng, CITIES)}, {name} learned that {_pick(rng, TOPICS)} can change a whole week."
    if k == 2:
        return f"{name} is {_pick(rng, TRAITS)}, and {_pick(rng, HABITS)}."
    if k == 3:
        return f"On {_pick(rng, MOODS)} days {name} prefers {_pick(rng, HOBBIES)} over {_pick(rng, HOBBIES)}."
    return f"A regular once told {name} a story about {_pick(rng, TOPICS)} that {name} still repeats."


def fit_text(tok, n_tokens: int, sentence_fn, prefix: str = "") -> str:
    """Grow text until it has >= n_tokens, then cut at the token level."""
    if n_tokens <= 0:
        return ""
    text = prefix
    ids = tok.encode(text) if text else []
    while len(ids) < n_tokens:
        text = (text + " " if text else "") + sentence_fn()
        ids = tok.encode(text)
    return tok.decode(ids[:n_tokens]) if len(ids) > n_tokens else text


def make_character(tok, persona_tokens: int, rng: random.Random) -> tuple[str, str]:
    """Returns (name, system_prompt_text). Identity is stated first so different characters
    diverge from the very first tokens (important for prefix-cache experiments)."""
    name = f"{_pick(rng, NAMES)}-{rng.randrange(10_000)}"
    head = (f"You are {name}, the {_pick(rng, JOBS)}, living in {_pick(rng, CITIES)}. "
            f"Personality: {_pick(rng, TRAITS)}. Speech habits: {_pick(rng, HABITS)}. "
            f"Stay in character, answer as a close companion, keep replies short and warm.")
    text = fit_text(tok, persona_tokens, lambda: story_sentence(rng, name), prefix=head)
    return name, text


def make_memory_items(rng: random.Random, n_tokens: int, tok) -> list[str]:
    items: list[str] = []
    total = 0
    while total < n_tokens:
        it = new_memory_item(rng)
        items.append(it)
        total += len(tok.encode(it)) + 2
    return items


def new_memory_item(rng: random.Random) -> str:
    return _pick(rng, MEMORY_TEMPLATES).format(x=_pick(rng, MEMORY_FILL), n=_pick(rng, NAMES), c=_pick(rng, CITIES))


def render_memory(items: list[str]) -> str:
    if not items:
        return ""
    return "Things you remember about the user:\n" + "\n".join(f"- {i}" for i in items)


def user_message(tok, rng: random.Random, n_tokens: int) -> str:
    start = _pick(rng, USER_STARTS)
    return fit_text(tok, n_tokens, lambda: story_sentence(rng, "I"), prefix=start)


def assistant_message(tok, rng: random.Random, n_tokens: int, name: str = "Companion") -> str:
    return fit_text(tok, n_tokens, lambda: story_sentence(rng, name), prefix="Mm, I see.")
