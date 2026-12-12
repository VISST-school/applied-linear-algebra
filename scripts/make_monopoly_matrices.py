"""Build Monopoly transition matrices and write them to data/ as CSVs.

Convention: A[to, from], so every COLUMN sums to 1 and the steady state is
the eigenvector of A with eigenvalue 1 (A x = x).

Outputs:
  monopoly_transition.csv                              blank 40x40 grid (headers only)
  monopoly_transition_solutions_cards_use_turn.csv     40 squares, simple jail, drawing a card uses up a turn
  monopoly_transition_solutions_basic.csv              40 squares, simple jail, cards act immediately
  monopoly_transition_solutions_full_jail.csv          43 states, full jail rules, no rolling again on doubles
  monopoly_transition_solutions_full_jail_doubles.csv  43 states, full jail + doubles rules

Card decks are modelled as drawing with replacement (each card 1/16).

Run from the repo root:  uv run python scripts/make_monopoly_matrices.py
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

NAMES = [
    "Go", "Mediterranean Avenue", "Community Chest 1", "Baltic Avenue", "Income Tax",
    "Reading Railroad", "Oriental Avenue", "Chance 1", "Vermont Avenue", "Connecticut Avenue",
    "Jail / Just Visiting", "St. Charles Place", "Electric Company", "States Avenue", "Virginia Avenue",
    "Pennsylvania Railroad", "St. James Place", "Community Chest 2", "Tennessee Avenue", "New York Avenue",
    "Free Parking", "Kentucky Avenue", "Chance 2", "Indiana Avenue", "Illinois Avenue",
    "B&O Railroad", "Atlantic Avenue", "Ventnor Avenue", "Water Works", "Marvin Gardens",
    "Go To Jail", "Pacific Avenue", "North Carolina Avenue", "Community Chest 3", "Pennsylvania Avenue",
    "Short Line", "Chance 3", "Park Place", "Luxury Tax", "Boardwalk",
]
JAIL, GO_TO_JAIL = 10, 30
CHANCE, COMMUNITY_CHEST = {7, 22, 36}, {2, 17, 33}
RAILROADS, UTILITIES = [5, 15, 25, 35], [12, 28]
SENT_TO_JAIL = "sent to jail"

ROLLS = [(a, b) for a in range(1, 7) for b in range(1, 7)]  # 36 equally likely outcomes
DICE = defaultdict(float)  # total -> probability
for a, b in ROLLS:
    DICE[a + b] += 1 / 36


def next_of(pos, options):
    """The next square in `options` ahead of `pos`, wrapping past Go."""
    return min([o for o in options if o > pos], default=min(options))


def chance_destinations(s):
    """The 10 Chance cards that move you (the other 6 do not); 'go back 3' is last."""
    return [0, 24, 11, 5, 39, SENT_TO_JAIL, next_of(s, UTILITIES),
            next_of(s, RAILROADS), next_of(s, RAILROADS), (s - 3) % 40]


def resolve(s):
    """Where you end up after landing on square s, acting on any card immediately."""
    if s == GO_TO_JAIL:
        return {SENT_TO_JAIL: 1.0}
    out = defaultdict(float)
    if s in COMMUNITY_CHEST:
        out[0] += 1 / 16
        out[SENT_TO_JAIL] += 1 / 16
        out[s] += 14 / 16
    elif s in CHANCE:
        *direct, back3 = chance_destinations(s)
        for t in direct:
            out[t] += 1 / 16
        for t, q in resolve(back3).items():  # back 3 from Chance 3 lands on Community Chest 3
            out[t] += q / 16
        out[s] += 6 / 16
    else:
        out[s] = 1.0
    return out


def save(A, labels, filename):
    assert np.allclose(A.sum(axis=0), 1), filename
    # exact zeros as "0" so the sparsity pattern is easy to see; everything else to 10 decimals
    as_text = [["0" if x == 0 else f"{x:.10f}" for x in row] for row in A]
    df = pd.DataFrame(as_text, index=labels, columns=labels)
    df.index.name = "to \\ from"
    df.to_csv(DATA / filename)


def simple():
    """40 squares. Jail is treated like any other square (no doubles rules)."""
    A = np.zeros((40, 40))
    for j in range(40):
        for r, p in DICE.items():
            for t, q in resolve((j + r) % 40).items():
                A[JAIL if t == SENT_TO_JAIL else t, j] += p * q
    return A


def cards_use_turn():
    """40 squares, simple jail. Landing on Chance / Community Chest / Go To Jail ends
    your turn there; next turn the card moves you. A card that doesn't move you
    means you just roll from that square as normal."""
    A = np.zeros((40, 40))

    def roll_from(j, weight):
        for r, p in DICE.items():
            A[(j + r) % 40, j] += weight * p

    for j in range(40):
        if j == GO_TO_JAIL:
            A[JAIL, j] = 1
        elif j in COMMUNITY_CHEST:
            A[0, j] += 1 / 16
            A[JAIL, j] += 1 / 16
            roll_from(j, 14 / 16)
        elif j in CHANCE:
            for t in chance_destinations(j):
                A[JAIL if t == SENT_TO_JAIL else t, j] += 1 / 16
            roll_from(j, 6 / 16)
        else:
            roll_from(j, 1)
    return A


def full_jail(doubles=True):
    """43 states: the 40 squares (square 10 = Just Visiting) plus 3 In Jail states.
    One step = one whole turn, including extra rolls after doubles.
    - Doubles: roll again; a third double sends you to jail.
      With doubles=False this rule is skipped (every turn is one roll), which
      keeps the matrix sparse. Doubles still get you out of jail either way.
    - In jail: doubles get you out (move, no extra roll); otherwise stay. After
      the 3rd failed roll you pay $50 and move. (Strategy: stay as long as possible.)
    The steady state is where you END a turn, not every square you land on."""
    labels = NAMES.copy()
    labels[JAIL] = "Just Visiting"
    labels += ["In Jail (0 failed rolls)", "In Jail (1 failed roll)", "In Jail (2 failed rolls)"]
    J0, J1, J2 = 40, 41, 42

    def turn(s, n_doubles):
        out = defaultdict(float)
        for a, b in ROLLS:
            p = 1 / 36
            if doubles and a == b and n_doubles == 2:
                out[J0] += p
                continue
            for t, q in resolve((s + a + b) % 40).items():
                if t == SENT_TO_JAIL:
                    out[J0] += p * q
                elif a == b and doubles:
                    for u, r in turn(t, n_doubles + 1).items():
                        out[u] += p * q * r
                else:
                    out[t] += p * q
        return out

    def from_jail(stay_state):
        out = defaultdict(float)
        for a, b in ROLLS:
            p = 1 / 36
            if a == b or stay_state is None:
                for t, q in resolve((JAIL + a + b) % 40).items():
                    out[J0 if t == SENT_TO_JAIL else t] += p * q
            else:
                out[stay_state] += p
        return out

    A = np.zeros((43, 43))
    for j in range(40):
        for t, p in turn(j, 0).items():
            A[t, j] += p
    for j, stay in [(J0, J1), (J1, J2), (J2, None)]:
        for t, p in from_jail(stay).items():
            A[t, j] += p
    return A, labels


if __name__ == "__main__":
    blank = pd.DataFrame("", index=NAMES, columns=NAMES)
    blank.index.name = "to \\ from"
    blank.to_csv(DATA / "monopoly_transition.csv")
    save(cards_use_turn(), NAMES, "monopoly_transition_solutions_cards_use_turn.csv")
    save(simple(), NAMES, "monopoly_transition_solutions_basic.csv")
    save(*full_jail(doubles=False), "monopoly_transition_solutions_full_jail.csv")
    save(*full_jail(), "monopoly_transition_solutions_full_jail_doubles.csv")
    print("Wrote 5 CSVs to", DATA)
