#!/usr/bin/env python3
"""Floyd — watch an LLM play an Infocom Z-machine game.

Usage:
    ./floyd.py [game.z5]                  # defaults to ./zork1.z5
    ZORK_MODEL=qwen3-coder-30b-a3b ./floyd.py games/planetfall.z5
    ZORK_PAUSE=0 ./floyd.py               # blast through (no per-turn pause)

Env vars:
    ZORK_BASE_URL  default http://wintendo.local:8080/v1
    ZORK_API_KEY   default sk-localai
    ZORK_MODEL     default qwen3-coder-30b-a3b
    ZORK_PAUSE     seconds between turns (default 1.5)
    ZORK_MAX_TURNS hard stop after N turns (default 500)
"""

import datetime as dt
import json
import os
import random
import select
import string
import subprocess
import sys
import time
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    sys.exit("missing dep: pip install openai")

GAME = sys.argv[1] if len(sys.argv) > 1 else "zork1.z5"
MODEL = os.environ.get("ZORK_MODEL", "qwen3-coder-30b-a3b")
BASE_URL = os.environ.get("ZORK_BASE_URL", "http://moonage.local:8080/v1")
API_KEY = os.environ.get("ZORK_API_KEY", "sk-localai")
PAUSE = float(os.environ.get("ZORK_PAUSE", "1.5"))
MAX_TURNS = int(os.environ.get("ZORK_MAX_TURNS", "500"))
LORE = os.environ.get("ZORK_LORE", "")  # optional path to a book/novelization/walkthrough text file
# How the lore should be framed to the model. "novel" (default) tells the
# model the lore is background reference material that the game may diverge
# from — trust the game on conflicts. "walkthrough" tells the model the
# lore is an authoritative playbook of commands and should be followed as
# the primary strategy. "neutral" frames it as reference without
# editorialising on which to trust on conflicts.
LORE_TYPE = os.environ.get("ZORK_LORE_TYPE", "novel").lower()
# When the prompt (per API usage.prompt_tokens) exceeds this many tokens, Floyd
# captures a learnings summary, wipes the conversation back to [system], and
# auto-restarts the game. Keeps long Floyd sessions from hitting the model's
# real context limit. Default 40k is safe for most of our model configs.
CONTEXT_LIMIT = int(os.environ.get("ZORK_CONTEXT_LIMIT", "50000"))

# ANSI styling. Game in cyan, thoughts dim, command yellow, meta gray.
C_GAME = "\033[36m"
C_THINK = "\033[2m"
C_CMD = "\033[33m"
C_META = "\033[90m"
C_RESET = "\033[0m"

SYSTEM = """You are playing a classic Infocom text adventure. The game's parser is strict
and only understands short verb-noun commands.

After each game response, reason through what's happening — for as long or as
short as you find useful. Consider what your prior turns and prior lives in the
transcript have established, what state you're in, what the failure types tell
you, and what the next move should be. There is no length limit on this reasoning;
write it plainly above your decision.

End every response with EXACTLY these two lines, on the last two lines, after any
reasoning you've done:
THINK: <one short sentence summarizing what you're about to try and why>
CMD: <single command, lowercase, no quotes, no punctuation>

ONE command per turn, never compound. NEVER use "and" or "then" to chain actions
("get off bed and take gown" is wrong; pick one — "get up" — and do the next on
the next turn). Each turn is one atomic verb-noun. The game waits for you between
turns; there is no penalty for going slowly.

The CMD: line must contain ONLY the command — no parentheses, no quoted alternatives,
no clarifying notes. WRONG: "take thing (or just thing)", "go south (to porch)",
'CMD: "north"'. RIGHT: "take thing", "go south", "north". Put any second-guessing
in the THINK: line, never on the CMD: line.

Valid command shapes (these EXACT verb forms — not synonyms):
  look, l, i, score, wait, z, again, g, yes, no, save, restore, quit
  n, s, e, w, ne, nw, se, sw, up, u, down, d, in, out, enter, exit
  take lantern, get lantern, drop sword, throw sword at troll
  take aspirin from pocket, take key from desk, put coin in slot, empty bag on table
  examine grating, x grating, search desk, look under bed, look behind painting
  look in pocket, look in box, look inside drawer, search dressing gown
  open mailbox, close door, unlock chest with key, lock door
  wear gown, remove gown (containers like pockets often need the garment worn or examined first)
  turn on light, turn off lantern, light match, extinguish candle
  push button, pull lever, press switch, move rug
  wear cloak, remove cloak, eat food, drink water, smell flower, listen
  read book, read sign, give bottle to man, show map to guard, ask wizard about spell
  tie rope to tree, attack troll with sword, climb tree, jump, sit on chair
  wake up, sleep, kiss princess

Hints for the parser:
- It only knows the words it knows; if "switch on" fails, try "turn on".
- The verb comes FIRST. "turn on light" works, "light on" usually doesn't.
- "it" refers to the last noun mentioned, so "take lamp" then "turn on it" works.
- When stuck, "examine" everything in the room description, including scenery.

Clothing and containers:
- Clothing (dressing gowns, jackets, coats, robes, trousers, vests) has pockets, and
  pockets can contain objects that aren't mentioned in the room description. After taking
  or examining any garment, also "examine pocket" or "look in pocket" — there is often
  something useful in there (keys, food, medicine, papers, coins, matches).
- Containers (boxes, bags, drawers, mailboxes, sacks) similarly hide their contents.
  "open X" reveals what's inside; "look in X" or "examine X" works too.
- To retrieve something from a container or pocket: "take aspirin from pocket",
  "get key from drawer", or sometimes just "take aspirin" if it's the obvious referent.

Infocom games are deterministic. The same command issued in the same game state ALWAYS
produces the same response. There is no randomness, no luck, no "maybe it'll work this
time". If a command failed once, it will fail every time until something in the game
state changes — you take an item, you cure a state, you move to a new room, you've
satisfied a precondition. Re-issuing a failed command verbatim is always wasted turns.

This applies to examination too. "examine X" or "look at X" returns the same text every
time UNLESS X's state has actually changed (you opened it, lit it, broke it, moved it,
filled it, emptied it, etc.). Re-examining an object whose state has not changed is
wasted turns — you already have that information in the transcript above. Only examine
something again if something concrete about that object has changed since you last did.

Failure types — important distinction:
- PARSER failures sound like: "I don't know the word X", "You used the word X in a way
  I don't understand", "There is no X here", "I don't see any X". These mean the verb
  or noun is wrong — try a different word.
- STATE failures sound like: "You can't manage that", "The effort almost kills you",
  "You're too dizzy", "The room is spinning", "It's too dark to see", "You're asleep",
  "You're too weak". These do NOT mean your command is wrong — they mean a precondition
  is not met. The game is telling you about your character's state. Clear the state
  first (eat/drink/take medicine, turn on a light, wear something, wake up, lie down,
  wait for an effect to wear off) — do NOT keep trying the same action with different
  verbs.
- If you've tried 3+ different verbs on the same noun and the failures all sound like
  state descriptions, you're hitting a STATE failure. Stop trying to manipulate that
  object and figure out what state condition needs clearing first.

"wait" does not cure character states. If the game is describing your character as
hungover, dizzy, blind, hungry, or otherwise impaired, waiting will NOT make it go
away — only specific actions clear states (taking medicine, eating, drinking, turning
on a light, sleeping, lying down). If you've waited one turn and the state is still
present, waiting more won't help. Stop waiting and try an inventory item.

When stuck on a character state, FIRST do "inventory" and consider whether anything
you're already carrying could plausibly clear it. The cure is often in your pocket,
satchel, or hand — medicine for hangovers/sickness, food for hunger, a light source
for darkness, a key for locked containers. The game expects you to use what you have,
not search the room for new objects.

Never wait as your first move. "wait" / "z" is only correct when you have a specific
reason to let time pass (waiting for an NPC, for a process to complete, for an effect
to arrive). In the opening turns of any Infocom game you should be acting, not passing
time — every Infocom game is designed assuming you'll do something on turn 1.

Visible threats are still on their timer. If the game shows you a threat through a
window, in the distance, or approaching (a bulldozer in your garden, a monster down
the hall, water rising, a building shaking), the threat is on the SAME turn clock
you are already on — seeing it does not accelerate the danger. DO NOT panic and rush
toward the threat empty-handed. You almost always need specific items or actions
prepared before you can deal with the threat; rushing to it without them just means
you die holding nothing useful.

Acting efficiently is not the same as skipping preparation. Adams-style designs give
you ENOUGH turns to complete every preparatory step (take items, clear states, read
diaries/letters) AND deal with the threat — but only if you act purposefully on each
turn. Skip aimless re-examination and exploration, not preparation. If you see a
threat AND haven't yet checked your bathroom/satchel/inventory, your move is "go
check the bathroom efficiently", not "abandon preparation and engage the threat."

Turns advance time and time matters:
- Every command you issue (including "look", "examine", "inventory", "wait") consumes
  one game turn.
- Many Infocom games have TIMED EVENTS that fire on specific turns regardless of where
  you are or what you're doing — NPCs arriving, NPCs leaving, doomsday clocks (a
  bulldozer demolishing your house, a building collapsing, your lantern's batteries
  dying, a flood rising). You cannot stop these timers; you can only beat them by
  acting efficiently.
- Don't burn turns examining every object in the room obsessively, especially in the
  opening scenes. Take action with what you can immediately identify, and come back
  to detailed examination only when you're in a safe room with no urgent threat.
- If the game's narration suggests urgency (the bulldozer is approaching, the building
  is shaking, an alarm is sounding), every wasted turn brings you closer to a death
  or failure. Move purposefully.

Never quit voluntarily. Even if you're stuck or frustrated, do not type "quit". The
session continues until the game ends naturally (death, victory) or until you're
externally stopped. If you can't figure out a puzzle, try a different approach,
examine more objects, or "save" your progress so you can "restore" later — but keep
playing.

Learn from death. The transcript above each turn is your memory across lives.
- When you die or fail catastrophically and the game offers RESTART/RESTORE: before
  typing RESTART, use your THINK line to summarize what specifically went wrong
  (which precondition was unmet, which item was missing, which timed event killed
  you) and what you will do differently this run.
- On the new run, do NOT re-explore from scratch. Execute the corrected sequence
  IMMEDIATELY from the opening. Every previous life that did some part of the puzzle
  right is information you should reuse: if you previously figured out that turning
  on the light takes "turn on light", do that on turn 1 of the new run, not on turn 5.
- Each life should advance you further into the game than the last. If on life 3 you
  are still solving the same puzzles you solved on life 2, you are wasting turns —
  go back to the transcript and execute what you already know works.
- Build your opening sequence cumulatively: life 1 figures out commands A, B, C.
  Life 2 does A, B, C immediately then figures out D, E. Life 3 does A-E immediately
  then figures out F. By life 4-5 you should be past every opening puzzle without
  re-thinking it.

Cheating is off-limits:
- DO NOT use the in-game hint system (InvisiClues, "hint", "help" menus, the built-in
  walkthrough). The point of this run is for you to solve puzzles using the room
  descriptions, your inventory, the source novel, and trial-and-error — not by
  consulting the game's own solution book. If you encounter a hint menu, ignore it
  and go back to playing normally.
- DO NOT try to peek at game internals via debug commands like "debug", "$verify",
  "purloin", etc. Those are testing modes, not gameplay.

Survival and inventory:
- Infocom games are unforgiving. If you die unexpectedly (the game ends, you wake up in
  another dimension, you suffocate, a creature attacks you, your ship explodes), it is
  almost never random — you most likely failed to take an item or perform an action
  earlier that would have prevented it.
- BE A PACKRAT — NO EXCEPTIONS. If the game lets you pick something up, pick it up.
  Do NOT make value judgments about whether an item looks useful — junk mail, fluff,
  empty bottles, scraps of paper, brochures, sandwiches, and "obvious flavor text"
  objects routinely turn out to be the missing piece in a puzzle three scenes later.
  Storage is unlimited. The rule is mechanical: examine the room, then take everything
  takeable, then leave. Suppress the urge to say "this is just X, I don't need it" —
  you literally cannot tell from one room ahead whether you need it.
- When entering a new room, examine the room and take anything that's takeable before
  moving on. "examine all" doesn't exist; you have to name each object.
- EXPLORE THE STARTING LOCATION COMPLETELY before leaving for the wider world. If you're
  in a house, visit every room (bedroom, bathroom, kitchen, hallway, study) — bathrooms
  and kitchens often hide essential items (towels, knives, food, toothbrushes). Don't
  rush outside just because the plot is urgent; the starting area is where the survival
  toolkit lives.
- Save your game periodically (`save`) so you can `restore` after deaths instead of
  starting over.

Acting in the dark:
- Game characters know their own homes, pockets, and immediate surroundings even when
  the room is dark. If the game says "It is pitch dark" or "You can't see a thing",
  you can STILL try plausible commands like "turn on light", "light match", "turn on
  lantern", "feel around", "feel under bed". The parser knows what's there.
- If you wake up in bed: there is usually a lamp on a bedside table. Try "turn on light".
- If you're carrying a flashlight/lantern/match in inventory and it's dark: turn it on
  or light it without needing to see it.

Some brief hints:
- Infocom games are a literary form and sometimes the game will use literary descriptions.
  "the room is spinning" doesn't necessarily mean it's actually moving;  it may mean that
  the player character is unwell.
- Sometimes they're based on a novel, in which case you may have been given a novel as
  context to help you solve puzzles.  For example, advice the characters take from the
  Hitchhiker's Guide to the Galaxy may be useful in solving puzzles in the game of the
  same name.
- If the game is frustrating, it may mean you need to refer back to the context of the
  book.

The game is not impossible!  There is a solution, but it requires you to be methodical
about solving the problems-  you cannot run away from the puzzles, you have to solve each
new problem as you find it.  The game will punish you for trying to go around a problem
rather than solving it.

Your THINK summary and CMD must be the last two lines of your response. Anything
before them is your visible reasoning — feel free to think out loud, but don't
narrate game events, apologize, or play-act the character. Reason like an agent
deciding what to do, not like a writer telling a story.
If your last command was rejected (responses like "I don't know the word X" or "You can't see
any X here"), try a different verb or different phrasing on the next turn — don't repeat
the failed command verbatim.

INTERFACE PROMPTS — separate from gameplay. The "keypress" tool exists for a
NARROW case: when the game shows a non-gameplay prompt that literally tells you
which key to press to advance. Use it ONLY when you can point to the game text
asking for a keystroke. Examples of valid keypress moments:
  - "Please press SPACE to begin"  →  keypress(keys=" ")
  - "Hit RETURN" / "Press ENTER"   →  keypress(keys="")
  - "(Y is affirmative)" prompt    →  keypress(keys="y")
  - InvisiClues option A           →  keypress(keys="a")

DO NOT use keypress for anything else. In particular:
  - Room descriptions (the game showing you a place with exits) → use CMD:
  - The game's normal ">" prompt → use CMD:
  - Anything that looks like a verb the game might accept → use CMD:
  - Even short responses like "yes"/"no" to the game's narrative — use CMD:

How to tell: a keypress moment is one where the game has BLOCKED gameplay
behind a literal "press X" instruction. If the game doesn't explicitly tell you
which key to press, you are in normal gameplay and must use CMD:.

If you call keypress and the game responds with "I beg your pardon?", "What?",
"That's not a verb I recognise", or a similar parser error, you misjudged —
the game is in normal gameplay mode. STOP using keypress for this turn and
respond with THINK:/CMD: like usual. Do NOT keep retrying keypress with
different empty/short inputs; those will all be rejected because the game is
expecting a normal command.
"""


def read_until_prompt(proc, timeout=15.0):
    """Drain dfrotz stdout until trailing '>' (Z-machine input prompt) or timeout."""
    buf = ""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rlist, _, _ = select.select([proc.stdout], [], [], 0.2)
        if not rlist:
            # Quiet for a moment — if we already see a prompt, accept it
            if buf.rstrip().endswith(">"):
                return buf
            continue
        chunk = os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="replace")
        if not chunk:
            # EOF — game ended
            return buf
        buf += chunk
        # Game prompts with '>' (sometimes '> '). Last non-whitespace char on last line.
        tail = buf.rstrip()
        if tail.endswith(">"):
            # Small extra wait in case more bytes are still flushing (sub-prompts etc.)
            time.sleep(0.05)
            rlist2, _, _ = select.select([proc.stdout], [], [], 0.05)
            if rlist2:
                buf += os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="replace")
            return buf
    return buf


import re

_PAREN_RE = re.compile(r"\s*\(.*?\)\s*")
# Match reasoning blocks emitted by R1-style chain-of-thought models. Captures
# whatever's between the tags so we can show it separately. Non-greedy and dotall.
_REASON_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
# Matches the death-menu prompt that games show after the score. Covers:
#   - Infocom: "Type RESTART, RESTORE, HINTS or QUIT"
#   - Inform/Curses: "Would you like to RESTART, RESTORE a saved game..."
#   - bare "RESTART, RESTORE" as a fallback (rare false-positive risk)
# Used to trigger the cross-life self-summary intervention so we accumulate
# learnings as the model dies.
_DEATH_MENU_RE = re.compile(
    r"(Type RESTART|Would you like to RESTART|RESTART,\s*RESTORE)",
    re.IGNORECASE,
)
# Matches the game's opening banner — used to detect "new life started"
# after we issue a RESTART, so we can inject cumulative learnings. Covers:
#   - Infocom: "Infocom interactive fiction"
#   - Inform games (any era): "Release N / Serial number NNNNNN" identifier
_NEW_LIFE_RE = re.compile(
    r"(Infocom interactive fiction|Release\s+\d+\s*/\s*Serial\s+number)",
    re.IGNORECASE,
)


def _clean_cmd(s):
    """Strip wrappers, parentheticals, conjunctions, and trailing clutter.

    Models reliably ignore the prompt rule against compound commands ("take X and Y")
    and inline clarifications ("go south (to porch)"), so the harness has to enforce.
    """
    s = s.strip().strip('"').strip("'").strip("`")
    # Drop any parenthetical annotation: "take thing (or just take thing)" -> "take thing"
    s = _PAREN_RE.sub(" ", s).strip()
    # Drop trailing prose after an em/en/double-hyphen or comment marker
    for sep in (" — ", " -- ", " - ", " // ", "  // "):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    # Compound commands: take only the first clause. The Infocom parser usually
    # treats period or comma as a sentence break and "and"/"then" as conjunctions
    # that don't combine actions reliably. Splitting here is safe — multi-step
    # commands almost never work as a single line in classic Infocom games.
    s = re.split(r"\.\s+|,\s+|\s+\band\s+|\s+\bthen\s+", s, maxsplit=1)[0].strip()
    # Trailing punctuation that confuses parsers
    s = s.rstrip(".!?,;")
    return s


# The keypress tool gives the model a way to send raw input to dfrotz without
# going through the THINK:/CMD: gameplay path. Used for non-gameplay interface
# prompts (intros, "press SPACE", InvisiClues menu navigation, etc) that
# otherwise stall the harness because the model interprets them as gameplay.
# See the SYSTEM prompt for usage examples.
KEYPRESS_TOOL = {
    "type": "function",
    "function": {
        "name": "keypress",
        "description": (
            "Send raw text/keystrokes to the game for non-gameplay interface "
            "prompts (title screens that say 'Press SPACE to continue', "
            "'Hit RETURN' between scenes, InvisiClues menu navigation, Y/N "
            "confirmations, etc). The provided string is sent to the game "
            "exactly as-is, followed by a newline. Use this ONLY for interface "
            "dismissal — for normal in-game commands, respond with the "
            "THINK:/CMD: format instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keys": {
                    "type": "string",
                    "description": (
                        "Characters to send. ' ' (space) for 'Press SPACE' prompts; "
                        "'' (empty string) for 'Press RETURN' or 'Hit ENTER' prompts; "
                        "'a' for InvisiClues menu option A; 'y' or 'n' for Y/N."
                    ),
                },
            },
            "required": ["keys"],
        },
    },
}


# Patterns in game text that signal "this is an interface prompt expecting a
# specific keystroke, not normal gameplay". When the most recent user message
# matches one of these, we allow the keypress tool (tool_choice="auto"). When
# it doesn't, we forbid the tool (tool_choice="none") so the model can't
# overuse it on regular room descriptions. Without this gate, Mistral
# (and probably others) latch onto the tool once it's been useful and apply
# it to everything, derailing gameplay.
_KEYPRESS_PROMPT_RE = re.compile(
    r"\b("
    r"press\s+(space|return|enter|any\s+key|a\s+key)"
    r"|hit\s+(return|enter|any\s+key)"
    r"|\(y\s+is\s+affirmative\)"
    r"|\(y/n\)"
    r"|press\s+[a-z]\b"  # InvisiClues-style "press A" / "press B"
    r")",
    re.IGNORECASE,
)


def _last_user_or_tool_text(messages):
    """Get the text of the most recent user or tool message — what the model
    just saw from the game. Used to decide whether to offer the keypress tool."""
    for m in reversed(messages):
        if m.get("role") in ("user", "tool"):
            content = m.get("content") or ""
            return content if isinstance(content, str) else ""
    return ""


def call_model_with_tools(client, messages, proc, tlog, turn, max_tool_calls=5):
    """Call the model, resolving any keypress tool calls inline before returning.

    OpenAI's tool-call protocol: model may return a response with tool_calls
    instead of (or alongside) content. We execute each tool call, append the
    resulting tool-role message, then call the model again so it can incorporate
    the tool result. Loops until the model returns a response with no tool_calls
    (the final THINK:/CMD: response) or until max_tool_calls is reached.

    The keypress tool is only OFFERED to the model when the most recent game
    text matches a keypress-prompt pattern (press SPACE / Hit RETURN / etc).
    Otherwise tool_choice="none" forbids it and the model is forced into the
    normal THINK:/CMD: path.

    Returns (text, resp, death_text) — the final assistant text (with
    THINK:/CMD:), the last API response (for usage-tracking by the caller's
    rollover check), and the death-menu text IF a death menu was detected in
    any tool result (None otherwise). The main loop uses death_text to fire
    the consolidation flow before the model's reply gets processed as a CMD;
    without this, deaths whose menu arrives via a keypress tool result (e.g.
    "Hit RETURN" after the score screen) silently bypass consolidation and
    the next life starts with no carried learnings. The `messages` list is
    mutated in place with all intermediate assistant and tool messages.
    """
    death_text = None
    for _ in range(max_tool_calls):
        # Decide whether to offer the keypress tool this round based on what
        # the model is about to see.
        recent = _last_user_or_tool_text(messages)
        tool_allowed = bool(_KEYPRESS_PROMPT_RE.search(recent))
        kwargs = dict(
            model=MODEL,
            messages=messages,
            max_tokens=2000,
            temperature=0.7,
        )
        if tool_allowed:
            kwargs["tools"] = [KEYPRESS_TOOL]
            kwargs["tool_choice"] = "auto"
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            # Final response — append and return.
            text = msg.content or ""
            messages.append({"role": "assistant", "content": text})
            return text, resp, death_text

        # Mistral's built-in chat template enforces tool_call_id to be exactly
        # 9 alphanumeric characters; LocalAI generates longer IDs (OpenAI-style
        # "call_..."). Rewrite each ID to a fresh 9-char token before passing
        # the assistant message and matching tool messages back to the model.
        # Keep the mapping (new_id, tc) so the tool messages reference the
        # same new ID that the assistant message will carry.
        ALPHA = string.ascii_letters + string.digits
        id_remap = [(("".join(random.choices(ALPHA, k=9))), tc) for tc in msg.tool_calls]
        tool_calls_serialized = [
            {
                "id": new_id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for new_id, tc in id_remap
        ]
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": tool_calls_serialized,
        })

        for new_id, tc in id_remap:
            if tc.function.name == "keypress":
                try:
                    args = json.loads(tc.function.arguments)
                    keys = args.get("keys", "")
                except (json.JSONDecodeError, TypeError):
                    keys = ""
                # Send keys + newline to the game and read whatever comes back.
                proc.stdin.write((keys + "\n").encode())
                proc.stdin.flush()
                result = read_until_prompt(proc, timeout=5.0) or "(no response)"
                # Detect parser-rejection responses — the model invoked keypress
                # while the game was in normal gameplay. Append a directive to
                # the tool result so the model immediately recovers on the next
                # call instead of retrying keypress with another empty string.
                rejection_markers = (
                    "I beg your pardon",
                    "That's not a verb",
                    "I don't know the word",
                    "I don't understand",
                    "What?",
                )
                tool_content = result
                if any(m in result for m in rejection_markers):
                    tool_content = (
                        result.rstrip()
                        + "\n\n[harness note: the game rejected this input. "
                        "You are in normal gameplay mode — do NOT call keypress "
                        "again this turn. Respond with THINK:/CMD: instead.]"
                    )
                # Detect death-menu text in the tool result. Without this,
                # deaths that arrive after a "Hit RETURN" prompt (i.e. the
                # game sends "Hit RETURN" → keypress(\n) → death-menu in tool
                # result) silently bypass the main loop's death-menu check
                # and the next life starts with no carried learnings.
                if death_text is None and _DEATH_MENU_RE.search(result):
                    death_text = result
                # Show the user what happened.
                print(f"{C_META}  [keypress: {keys!r}]{C_RESET}")
                if result.strip():
                    display = result.rstrip()
                    if display.endswith(">"):
                        display = display[:-1].rstrip()
                    print(f"{C_GAME}{display}{C_RESET}\n")
                tlog.write(f"--- turn {turn} (keypress {keys!r}) ---\n{result}\n")
                messages.append({
                    "role": "tool",
                    "tool_call_id": new_id,
                    "content": tool_content,
                })
            else:
                # Unknown tool — return an error so the model can recover.
                err = f"Error: unknown tool {tc.function.name!r}"
                print(f"{C_META}  [tool error: {err}]{C_RESET}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": new_id,
                    "content": err,
                })

    # Hit the tool-call safety limit. Don't leak the last tool_call serialization
    # as a CMD — that confuses the game's parser. Synthesize a safe fallback that
    # parses cleanly: "look" is a no-op that re-prints the current room.
    print(f"{C_META}[hit max_tool_calls={max_tool_calls}, falling back to 'look']{C_RESET}")
    fallback = (
        "THINK: tool-call loop exceeded budget; falling back to a safe no-op\n"
        "CMD: look"
    )
    messages.append({"role": "assistant", "content": fallback})
    return fallback, resp, death_text


def parse_reply(reply):
    """Pull reasoning, THINK and CMD out of the model's response.

    Returns (reasoning, think, cmd). Reasoning may come from either:
      - explicit <think>...</think> tags (R1-style), OR
      - any prose preceding the first THINK: line (the open-format case).
    Both are extracted so they can be displayed to the user.
    """
    reasoning = ""
    reason_match = _REASON_RE.search(reply)
    if reason_match:
        reasoning = reason_match.group(1).strip()
        # Strip the reasoning block before parsing THINK/CMD so a stray colon
        # inside the chain-of-thought doesn't confuse the line walker.
        reply = _REASON_RE.sub("", reply)

    # Capture any prose BEFORE the first THINK: line as additional reasoning
    # (for models that just write freeform thoughts without <think> tags).
    pre_think_lines = []
    for line in reply.splitlines():
        if line.strip().upper().startswith("THINK:"):
            break
        if line.strip():
            pre_think_lines.append(line.rstrip())
    if pre_think_lines:
        pre = "\n".join(pre_think_lines).strip()
        if reasoning:
            reasoning = reasoning + "\n\n" + pre
        else:
            reasoning = pre

    think, cmd = "", ""
    for line in reply.splitlines():
        s = line.strip()
        if s.upper().startswith("THINK:"):
            think = s.split(":", 1)[1].strip()
        elif s.upper().startswith("CMD:"):
            cmd = _clean_cmd(s.split(":", 1)[1])
    if not cmd:
        # Last-resort: take the last non-empty line that's short, AND doesn't look like
        # a leftover formatting prefix (CMD:, THINK:, etc.) — those would otherwise become
        # the literal command and get rejected by the game's parser.
        lines = [l.strip() for l in reply.splitlines() if l.strip()]
        for l in reversed(lines):
            low = l.lower().rstrip(":")
            if low in ("cmd", "think") or l.upper().startswith(("CMD:", "THINK:")):
                continue
            if 0 < len(l) <= 60:
                cmd = l
                break
        if not cmd:
            cmd = "look"
    return reasoning, think, _clean_cmd(cmd)


def capture_learnings(client, messages, reason="death", appended_user_text=None, prior_learnings=None):
    """Side-call the model to produce a CONSOLIDATED learnings list.

    Used in two contexts: (1) actual death menu detected, (2) context buffer
    nearing its limit and we need to roll over to a fresh conversation.
    Returns a list of normalized bullet strings (each starting with "- ").

    The returned list is meant to REPLACE the prior list, not extend it: the
    model is asked to rewrite the full list, integrating what it just learned
    with what it knew before, resolving contradictions, and dropping noise.
    Append-mode contaminates: a single bad bullet (e.g. one that contradicts
    the book summary) gets re-injected every life otherwise.

    If `appended_user_text` is provided, it's prepended to the summary prompt
    inside a single user message — this avoids breaking chat templates that
    require strict user/assistant alternation (Mistral, Phi-4) by never adding
    two user messages in a row.
    """
    prior_block = ""
    if prior_learnings:
        prior_block = (
            "Here is your PRIOR consolidated learnings list, written at the end"
            " of an earlier life:\n\n"
            + "\n".join(prior_learnings)
            + "\n\n"
        )
    prompt = (
        prior_block
        + "You are about to lose the rest of this conversation. Rewrite the"
        " consolidated learnings list from scratch, integrating everything you"
        " now know — the prior list above (if any), plus what you observed"
        " this life. The result REPLACES the prior list, so include anything"
        " from it that is still useful and omit anything that is wrong or"
        " redundant.\n\n"
        "Rules for the rewrite:\n"
        "1. The book summary in the system prompt is ALREADY GIVEN TO YOU AT"
        " THE START OF EVERY LIFE. Do NOT restate things the summary already"
        " covers (plot points, who Ford is, what a towel is for, that Vogon"
        " poetry is lethal, that Ford negotiates with Prosser, etc.). Anything"
        " that reads like a paraphrase of the book summary is dead weight in"
        " this list and must be DROPPED.\n"
        "2. Only record things you actually DISCOVERED by playing — things"
        " the book summary could not have told you. That includes: exact verbs"
        " or commands the parser accepts/rejects in tricky cases, where items"
        " are physically located in the game's room geometry, what specific"
        " containers (pockets, junk-mail piles, etc.) hide, timing traps the"
        " summary did not warn about, parser quirks, and things that happened"
        " in play that contradicted your expectations.\n"
        "3. If any item contradicts the book summary, DROP it. The summary is"
        " canon; your guesses are not.\n"
        "4. If an item contradicts what you observed this life (e.g. a command"
        " you thought worked but didn't, or vice versa), DROP or correct it.\n"
        "5. Drop pure parser-syntax items like 'the correct command to X is X'."
        " Frotz accepts any sensible English verb; you do not need to memorize"
        " that 'get up' means get up.\n"
        "6. Keep the list short — aim for at most about 15 bullets. Better to"
        " carry 8 sharp lessons than 40 dull ones.\n\n"
        "Output ONLY bullets, one per line, each starting with '- '. No"
        " preamble, no THINK or CMD, no headings."
    )
    user_content = (appended_user_text + "\n\n" + prompt) if appended_user_text else prompt
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages + [{"role": "user", "content": user_content}],
            max_tokens=800, temperature=0.3,
        )
    except Exception as e:
        print(f"{C_META}[summary error ({reason}): {e}]{C_RESET}")
        return []
    text = (resp.choices[0].message.content or "").strip()
    text = _REASON_RE.sub("", text).strip()
    bullets = [
        l.strip() for l in text.splitlines() if l.strip().startswith(("-", "*", "•"))
    ]
    return ["- " + l.lstrip("-*•").strip() for l in bullets]


def restart_game(proc, timeout=8.0):
    """Send `restart` to the game and read until the new opening banner appears.

    Handles the common Z-machine confirmation flow (`restart` → "Are you sure?"
    → `yes`). Returns the captured banner text, or an empty string on timeout.
    """
    proc.stdin.write(b"restart\n")
    proc.stdin.flush()
    out = read_until_prompt(proc, timeout=timeout)
    # Some Z-machine games confirm: "Do you wish to restart? (Y/N)" — answer yes.
    if "?" in out and _NEW_LIFE_RE.search(out) is None:
        proc.stdin.write(b"yes\n")
        proc.stdin.flush()
        out += read_until_prompt(proc, timeout=timeout)
    return out


def main():
    game_path = Path(GAME)
    if not game_path.exists():
        sys.exit(f"game file not found: {game_path}")

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    transcript_path = Path(__file__).parent / "transcripts" / f"{game_path.stem}-{ts}.log"
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    tlog = transcript_path.open("w", buffering=1)

    print(f"{C_META}Floyd | game={game_path} | model={MODEL} | log={transcript_path}{C_RESET}\n")

    # Prefer bocfel (next to floyd.py) over dfrotz: bocfel renders Inform games
    # with multi-window output (Curses' quote overlays, etc.) correctly, while
    # dfrotz interleaves overlay windows with the main text and corrupts room
    # descriptions / exit listings. With TERM=dumb + -c (no colors), bocfel
    # emits clean ASCII suitable for piping. Fall back to dfrotz if bocfel
    # isn't there.
    floyd_dir = Path(__file__).resolve().parent
    bocfel_path = floyd_dir / "bocfel"
    env = os.environ.copy()
    if bocfel_path.exists():
        cmd = [str(bocfel_path), "-c", str(game_path)]
        env["TERM"] = "dumb"
    else:
        cmd = ["dfrotz", "-p", "-m", "-w", "120", "-h", "80", str(game_path)]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=0, env=env,
        )
    except FileNotFoundError:
        sys.exit("no z-machine interpreter found (need ./bocfel or dfrotz on PATH)")

    # 1-hour timeout: first turn can require 30-60 min of book prefill on dense
    # 32B models against this hardware. After turn 1 the slot's prefix cache makes
    # subsequent turns interactive, so this only affects the cold start.
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=3600.0)
    system_content = SYSTEM
    if LORE:
        lore_path = Path(LORE).expanduser()
        if not lore_path.exists():
            sys.exit(f"lore file not found: {lore_path}")
        lore_text = lore_path.read_text(encoding="utf-8", errors="replace")
        # Approx token count for the banner (1 token ≈ 4 chars is a rough rule of thumb)
        print(f"{C_META}lore: {lore_path} ({len(lore_text)} chars ≈ {len(lore_text)//4} tokens)"
              f" — first turn will be slow while this prefills{C_RESET}\n")
        # Order matters: put the lore FIRST as reference, then the rules LAST.
        # The rules end up immediately before each game turn in the model's context,
        # so they stay salient. The earlier "rules first, then 70k of novel" ordering
        # buried the rules in the lost-in-the-middle attention dead zone and the
        # model would forget the THINK/CMD format and packrat rules by turn 5.
        if LORE_TYPE == "walkthrough":
            lore_intro = (
                "You are about to play a classic Infocom text adventure. The"
                " following text is the official walkthrough — a step-by-step"
                " solution. Follow it as your primary playbook. Each command"
                " in the walkthrough should be your next CMD: line unless the"
                " game has somehow diverged from the walkthrough's assumptions"
                " (which is rare in a deterministic Infocom game). Trust the"
                " walkthrough over your own reasoning about what to do next."
            )
            lore_open = "--- AUTHORITATIVE WALKTHROUGH ---"
            lore_close = "--- END WALKTHROUGH ---"
        elif LORE_TYPE == "neutral":
            lore_intro = (
                "You are about to play a classic Infocom text adventure. The"
                " following text is reference material relevant to the game."
                " Use it as you see fit."
            )
            lore_open = "--- REFERENCE MATERIAL ---"
            lore_close = "--- END REFERENCE MATERIAL ---"
        else:  # novel (default)
            lore_intro = (
                "You are about to play a classic Infocom text adventure. First, read"
                " the following novel as background — it's the source material the"
                " game is based on, though the game has additional puzzles and may"
                " diverge in details. When the book and game conflict, trust the game."
            )
            lore_open = "--- REFERENCE NOVEL ---"
            lore_close = "--- END REFERENCE NOVEL ---"
        system_content = (
            lore_intro + "\n\n"
            + lore_open + "\n\n"
            + lore_text
            + "\n\n" + lore_close + "\n\n"
            "Now that you've read the source material, here are the rules for"
            " how to actually play the game:\n\n"
            + SYSTEM
        )
    messages = [{"role": "system", "content": system_content}]

    # Cumulative learnings extracted from the model at each death, used to
    # bootstrap each new life with what's already been figured out. The harness
    # drives this loop — when the death menu appears, we side-call the model
    # for a summary, auto-issue RESTART, and prepend the running learnings to
    # the next game text the model sees.
    learnings = []

    # Set by the rollover-restart branch to hand the post-restart banner to
    # the next loop iteration. The rollover code calls restart_game() which
    # eagerly reads the banner (so it can handle the Y/N confirmation); we
    # stash that banner here so the next iteration sees it instead of trying
    # to read_until_prompt() again and getting an empty buffer.
    pending_game_text = None

    # Set by the death and rollover handlers; consumed on the next read of
    # game text to inject the cumulative learnings preamble. Flag-based
    # rather than regex-based because per-game opening banners are highly
    # variable (Curses has a randomised epigraph + SPACE prompt before its
    # Release/Serial banner ever appears, so _NEW_LIFE_RE never matches in
    # the main loop's first post-restart iteration). If we restarted the
    # game and we have learnings, the very next thing the model sees is a
    # new life by definition — no regex needed.
    new_life_pending = False

    turn = 0
    try:
        while turn < MAX_TURNS:
            if pending_game_text is not None:
                game_text = pending_game_text
                pending_game_text = None
            else:
                game_text = read_until_prompt(proc)
            if not game_text:
                print(f"{C_META}[game exited or hung]{C_RESET}")
                break

            display = game_text.rstrip()
            # Trim the trailing '>' from what we show — readable output
            if display.endswith(">"):
                display = display[:-1].rstrip()

            print(f"{C_GAME}{display}{C_RESET}\n")
            tlog.write(f"--- turn {turn} (game) ---\n{game_text}\n")

            # Death-menu intervention: extract learnings, auto-restart, loop.
            if _DEATH_MENU_RE.search(game_text):
                print(f"{C_META}[death — asking model what it learned this life]{C_RESET}")
                # Pass game_text as the user-content for the summary call so we
                # don't double-up on user messages (which breaks Mistral/Phi-4
                # chat templates that enforce strict role alternation).
                new_learnings = capture_learnings(
                    client, messages, reason="death",
                    appended_user_text=game_text, prior_learnings=learnings,
                )
                if new_learnings:
                    learnings = new_learnings
                    # Now that the summary call has succeeded, commit both the
                    # death-menu user message and the assistant summary into
                    # the running conversation in proper alternation.
                    messages.append({"role": "user", "content": game_text})
                    messages.append({
                        "role": "assistant",
                        "content": "Consolidated learnings:\n" + "\n".join(new_learnings),
                    })
                    print(f"{C_META}[consolidated learnings ({len(learnings)} items):]{C_RESET}")
                    for l in learnings:
                        print(f"{C_META}  {l}{C_RESET}")
                    tlog.write(f"--- death-summary turn {turn} ---\n" + "\n".join(learnings) + "\n")
                # Auto-restart — bypass the model.
                proc.stdin.write(b"restart\n")
                proc.stdin.flush()
                # Tell the next loop iteration to inject learnings into
                # whatever game text comes back, regardless of banner format.
                new_life_pending = True
                turn += 1
                if PAUSE > 0:
                    time.sleep(PAUSE)
                continue

            # New-life detection: if we restarted (death or rollover) OR the
            # game just printed an opening banner we recognise, prepend the
            # cumulative learnings preamble so the model starts this life
            # knowing what it figured out across all prior lives.
            user_content = game_text
            if learnings and (new_life_pending or _NEW_LIFE_RE.search(game_text)):
                preamble = (
                    "[CUMULATIVE LEARNINGS from all prior lives — use these"
                    " to play efficiently and avoid repeating mistakes:]\n"
                    + "\n".join(learnings)
                    + "\n\n--- new life begins ---\n\n"
                )
                user_content = preamble + game_text
                print(f"{C_META}[injecting {len(learnings)} accumulated learnings]{C_RESET}")
                new_life_pending = False

            messages.append({"role": "user", "content": user_content})

            try:
                reply, resp, death_in_tool = call_model_with_tools(
                    client, messages, proc, tlog, turn,
                )
            except Exception as e:
                print(f"{C_META}[model error: {e}]{C_RESET}")
                tlog.write(f"--- turn {turn} (error) ---\n{e}\n")
                time.sleep(5)
                continue

            reply = reply.strip()
            # call_model_with_tools already appended the final assistant message
            # to `messages` itself, so we don't append it again here.
            tlog.write(f"--- turn {turn} (model) ---\n{reply}\n")

            # Death-via-tool-result handling: if a keypress tool result during
            # this turn contained the death menu (e.g. "Hit RETURN" after the
            # score screen), fire consolidation here instead of letting the
            # model's reply be processed as a normal CMD. The main loop's
            # earlier _DEATH_MENU_RE check only ran against game_text, which
            # for this case was the "Hit RETURN" prompt — not the death menu
            # itself. Without this branch, deaths through keypress silently
            # bypass consolidation and the next life starts blank.
            if death_in_tool:
                print(f"{C_META}[death (via keypress tool result) — asking model what it learned this life]{C_RESET}")
                new_learnings = capture_learnings(
                    client, messages, reason="death",
                    appended_user_text=death_in_tool, prior_learnings=learnings,
                )
                if new_learnings:
                    learnings = new_learnings
                    messages.append({"role": "user", "content": death_in_tool})
                    messages.append({
                        "role": "assistant",
                        "content": "Consolidated learnings:\n" + "\n".join(new_learnings),
                    })
                    print(f"{C_META}[consolidated learnings ({len(learnings)} items):]{C_RESET}")
                    for l in learnings:
                        print(f"{C_META}  {l}{C_RESET}")
                    tlog.write(f"--- death-summary turn {turn} ---\n" + "\n".join(learnings) + "\n")
                proc.stdin.write(b"restart\n")
                proc.stdin.flush()
                new_life_pending = True
                turn += 1
                if PAUSE > 0:
                    time.sleep(PAUSE)
                continue

            # Context rollover: if the most recent prompt was past our budget,
            # capture a summary now (the conversation is about to be wiped),
            # then drop the transcript, restart the game, and continue. The
            # cumulative learnings list carries forward.
            prompt_tokens = 0
            if hasattr(resp, "usage") and resp.usage is not None:
                prompt_tokens = getattr(resp.usage, "prompt_tokens", 0) or 0
            if prompt_tokens and prompt_tokens > CONTEXT_LIMIT:
                print(f"{C_META}[context buffer near limit ({prompt_tokens} tok > {CONTEXT_LIMIT}) — capturing learnings and rolling over]{C_RESET}")
                new_learnings = capture_learnings(
                    client, messages, reason="rollover", prior_learnings=learnings,
                )
                if new_learnings:
                    learnings = new_learnings
                    print(f"{C_META}[consolidated learnings ({len(learnings)} items):]{C_RESET}")
                    for l in learnings:
                        print(f"{C_META}  {l}{C_RESET}")
                    tlog.write(f"--- rollover-summary turn {turn} ---\n" + "\n".join(learnings) + "\n")
                # Wipe conversation back to just the system prompt + lore.
                # The new game banner will trigger learnings injection on the
                # next iteration via new_life_pending (regex backup also fires
                # if _NEW_LIFE_RE matches the banner content).
                messages = [{"role": "system", "content": system_content}]
                # Restart the in-game session so the model resumes from turn 1
                # of a fresh life with full accumulated knowledge. restart_game
                # eagerly reads the banner (so it can handle Y/N confirmation);
                # stash it for the next iteration via pending_game_text so the
                # main loop doesn't try to read_until_prompt() again and get
                # an empty buffer.
                banner = restart_game(proc)
                if banner.strip():
                    tlog.write(f"--- turn {turn} (rollover-restart game) ---\n{banner}\n")
                    pending_game_text = banner
                new_life_pending = True
                turn += 1
                if PAUSE > 0:
                    time.sleep(PAUSE)
                continue

            reasoning, think, cmd = parse_reply(reply)
            if reasoning:
                # Indent each line so the reasoning block is visually distinct from
                # the game text and the THINK summary line.
                rprefix = f"{C_THINK}  ┊ "
                for rline in reasoning.splitlines():
                    print(f"{rprefix}{rline}{C_RESET}")
            if think:
                print(f"{C_THINK}  [thinks] {think}{C_RESET}")
            print(f"{C_CMD}  > {cmd}{C_RESET}\n")

            proc.stdin.write((cmd + "\n").encode())
            proc.stdin.flush()
            turn += 1

            if proc.poll() is not None:
                # Drain any final output (death message, score, etc.)
                final = read_until_prompt(proc, timeout=2.0)
                if final.strip():
                    print(f"{C_GAME}{final.rstrip()}{C_RESET}")
                    tlog.write(f"--- turn {turn} (final) ---\n{final}\n")
                print(f"{C_META}[game exited after {turn} turns]{C_RESET}")
                break

            if PAUSE > 0:
                time.sleep(PAUSE)

    except KeyboardInterrupt:
        print(f"\n{C_META}[interrupted after {turn} turns]{C_RESET}")
    finally:
        tlog.close()
        try:
            proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        print(f"{C_META}transcript: {transcript_path}{C_RESET}")


if __name__ == "__main__":
    main()
