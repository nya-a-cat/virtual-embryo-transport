"""Board definitions: validation boards (truth known, anchors published) and the P3 test boards.

Working-copy sizes were inferred from panels/index.json: the organisers score against a ~5% uniform
subsample of the target stage and use a ~10% subsample of the reference stage (T3: KO replicate 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Board:
    key: str
    task: str
    setting: str           # rna / embryo / heart / ko
    panel: str
    target: tuple | None   # (setting, stage) of the truth, None for test boards
    ref: tuple             # (setting, stage) of the DE reference / floor
    truth_cells: int = 0
    ref_cells: int = 0
    max_cells: int = 5000
    min_cells: int = 1000
    needs_coords: bool = True
    train: list = field(default_factory=list)   # stages a method may use, (setting, stage)


VAL = {
    "T1:val": Board("T1:val", "T1", "rna", "T1__val", ("rna", 10.5), ("rna", 9.5), 1249, 1706, 5118, 1000,
                    False, [("rna", 8.5), ("rna", 9.5)]),
    "T2:embryo:val_interp": Board("T2:embryo:val_interp", "T2", "embryo", "T2__embryo__val_interp",
                                  ("embryo", 7.5), ("embryo", 7.25), 583, 1330, 5000, 583, True,
                                  [("embryo", 6.75), ("embryo", 7.25), ("embryo", 8.0)]),
    "T2:heart:val_extrap": Board("T2:heart:val_extrap", "T2", "heart", "T2__heart__val_extrap",
                                 ("heart", 10.5), ("heart", 9.5), 8393, 5374, 25179, 1000, True,
                                 [("heart", 8.25), ("heart", 8.75), ("heart", 9.5)]),
    "T2:heart:val_interp": Board("T2:heart:val_interp", "T2", "heart", "T2__heart__val_interp",
                                 ("heart", 8.5), ("heart", 8.25), 1185, 5872, 17616, 1000, True,
                                 [("heart", 8.25), ("heart", 8.75), ("heart", 9.5)]),
    "T3:gata4": Board("T3:gata4", "T3", "ko", "T3__gata4", ("gata4", 8.75), ("heart", 8.75), 2320, 2483,
                      7449, 1000, True, [("heart", 8.75), ("heart", 9.5), ("mab21l2", 9.5)]),
}

# Analog folds (truth known, no published anchors -> measured anchors). They mimic a test board's step size:
# T1/heart test is a 2-day extrapolation from the last observed stage; embryo test is a quarter-day
# interpolation between two observed stages.
FOLDS = {
    "T1:fold_8.5_to_10.5": Board("T1:fold_8.5_to_10.5", "T1", "rna", "T1__val", ("rna", 10.5), ("rna", 8.5),
                                 1249, 1679, 5118, 1000, False, [("rna", 8.5)]),
    "T2:heart:fold_8.75_to_10.5": Board("T2:heart:fold_8.75_to_10.5", "T2", "heart", "T2__heart__val_extrap",
                                        ("heart", 10.5), ("heart", 8.75), 8393, 2483, 25179, 1000, True,
                                        [("heart", 8.25), ("heart", 8.75)]),
    "T2:embryo:fold_7.25": Board("T2:embryo:fold_7.25", "T2", "embryo", "T2__embryo__val_interp",
                                 ("embryo", 7.25), ("embryo", 6.75), 665, 709, 5000, 583, True,
                                 [("embryo", 6.75), ("embryo", 7.5)]),
    # Reference two stages back: the test boards' max_cells suggest the reference is the last ORIGINAL
    # training stage (E9.5 for T1/heart, E7.25 for embryo), not the validation stage. Unconfirmed.
    "T1:fold_ref8.5": Board("T1:fold_ref8.5", "T1", "rna", "T1__val", ("rna", 10.5), ("rna", 8.5),
                            1249, 1679, 5118, 1000, False, [("rna", 8.5), ("rna", 9.5)]),
    "T2:heart:fold_ref8.75": Board("T2:heart:fold_ref8.75", "T2", "heart", "T2__heart__val_extrap",
                                   ("heart", 10.5), ("heart", 8.75), 8393, 2483, 25179, 1000, True,
                                   [("heart", 8.25), ("heart", 8.75), ("heart", 9.5)]),
    "T2:embryo:fold_ref6.75": Board("T2:embryo:fold_ref6.75", "T2", "embryo", "T2__embryo__val_interp",
                                    ("embryo", 7.5), ("embryo", 6.75), 583, 709, 5000, 583, True,
                                    [("embryo", 6.75), ("embryo", 7.25), ("embryo", 8.0)]),
    # T3 cross-genotype folds (2026-11-13): same official working-copy fractions as T3:gata4 (truth ~5% of the
    # KO sample, reference ~10% of the matched WT stage); measured anchors.
    "T3:mab21l2": Board("T3:mab21l2", "T3", "ko", "T3__gata4", ("mab21l2", 9.5), ("heart", 9.5), 2515, 5374,
                        7449, 1000, True, [("heart", 8.75), ("heart", 9.5), ("gata4", 8.75)]),
    "T3:gata4_r1": Board("T3:gata4_r1", "T3", "ko", "T3__gata4", ("gata4_r1", 8.75), ("heart", 8.75), 2113, 2483,
                         7449, 1000, True, [("heart", 8.75), ("heart", 9.5), ("mab21l2", 9.5)]),
}
VAL.update(FOLDS)

# Test boards: the reference is our best reading of "the preceding stage" (assumption, see docs).
TEST = {
    "T1:test": Board("T1:test", "T1", "rna", "T1__test", None, ("rna", 10.5), 0, 0, 5118, 638, False,
                     [("rna", 8.5), ("rna", 9.5), ("rna", 10.5)]),
    "T2:heart:test_extrap": Board("T2:heart:test_extrap", "T2", "heart", "T2__heart__test_extrap", None,
                                  ("heart", 10.5), 0, 0, 34641, 1000, True,
                                  [("heart", 8.25), ("heart", 8.5), ("heart", 8.75), ("heart", 9.5),
                                   ("heart", 10.5)]),
    "T2:embryo:test_interp": Board("T2:embryo:test_interp", "T2", "embryo", "T2__embryo__test_interp", None,
                                   ("embryo", 7.5), 0, 0, 5000, 1000, True,
                                   [("embryo", 6.75), ("embryo", 7.25), ("embryo", 7.5), ("embryo", 8.0)]),
    "T3:bcatenin": Board("T3:bcatenin", "T3", "ko", "T3__bcatenin", None, ("heart", 8.75), 0, 0, 7449, 1000,
                         True, [("heart", 8.75), ("heart", 9.5), ("mab21l2", 9.5), ("gata4", 8.75)]),
}
