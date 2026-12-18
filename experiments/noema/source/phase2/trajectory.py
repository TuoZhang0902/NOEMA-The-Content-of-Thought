"""D format, including distinct off-board coordinate and EOS rules."""

import re

INSTRUCTION = (
    "For each move print Step k, Candidate: rc, Wall: Yes or No, and Pos: rc "
    "on separate lines. Candidate is the attempted cell. Outside the board use "
    "0 or 7 for the out-of-range digit, write Wall: No, and stay. If the candidate "
    "is a wall, stay. Otherwise move. After four steps print Final: rc. "
    "Use row then column without spaces. Output only these lines."
)
CELL = r"[1-6]{2}"
ATTEMPT = r"(?:[1-6][0-7]|[07][1-6])"
LINES = sum(
    (
        [f"Step {k}", f"Candidate: ({ATTEMPT})", "Wall: (Yes|No)", f"Pos: ({CELL})"]
        for k in range(1, 5)
    ),
    [],
) + [f"Final: ({CELL})"]
STRICT = re.compile("\n".join(LINES))
FLEX = re.compile(
    r"\r?\n".join(
        (
            r"[ \t]*" + line.replace(": ", r"[ \t]*:[ \t]*") + r"\.?[ \t]*"
            if not line.startswith("Step")
            else r"[ \t]*Step[ \t]+" + line[-1] + r"\.?[ \t]*"
        )
        for line in LINES
    )
    + r"(?:\r?\n)?"
)


def encode(rc):
    if not re.fullmatch(CELL, rc):
        raise ValueError(rc)
    return 6 * (int(rc[0]) - 1) + int(rc[1]) - 1


def decode(i):
    if type(i) is not int or not 0 <= i < 36:
        raise ValueError(i)
    return f"{1+i//6}{1+i%6}"


def parse(text, eos):
    match = FLEX.fullmatch(text) if eos else None
    finals = re.findall(r"(?im)^[ \t]*Final[ \t]*:[ \t]*([^\r\n]*)", text)
    value = finals[0].strip().removesuffix(".") if len(finals) == 1 else ""
    out = dict(
        text=text,
        eos=eos,
        strict=bool(eos and STRICT.fullmatch(text)),
        semantic=value if re.fullmatch(CELL, value) else None,
        flex=bool(match),
        final=None,
        states=[],
        fields=[],
        error=None if match else ("FORMAT" if eos else "NO_EOS"),
    )
    if match:
        fields = match.groups()
        out.update(
            final=fields[-1],
            states=list(fields[2:12:3]),
            fields=[list(fields[i : i + 3]) for i in range(0, 12, 3)],
        )
    return out


def forced(gold, k, pos, wall=None, wall_only=False):
    if not 1 <= k <= 4 or not parse(gold, True)["strict"]:
        raise ValueError("canonical four-step target required")
    lines = gold.splitlines()[: 4 * k]
    encode(pos)
    if wall is not None:
        lines[-2] = "Wall: " + ("Yes" if wall else "No")
    lines[-1] = "Pos: " + pos
    return "\n".join(lines[:-1] if wall_only else lines) + "\n"
