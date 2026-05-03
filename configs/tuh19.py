CHANNEL_NAMES = [
    "FP1-REF", "FP2-REF", "F3-REF", "F4-REF",
    "C3-REF", "C4-REF", "P3-REF", "P4-REF",
    "O1-REF", "O2-REF", "F7-REF", "F8-REF",
    "T3-REF", "T4-REF", "T5-REF", "T6-REF",
    "FZ-REF", "CZ-REF", "PZ-REF"
]

REGION_IDS = [
    0, 0, 0, 0, 4, 4, 1, 1, 3, 3, 0, 0, 2, 2, 2, 2, 0, 4, 1
]

REGION_TOPOLOGY = {
    0: ["FP1-REF", "F7-REF", "F3-REF", "FZ-REF", "F4-REF", "F8-REF", "FP2-REF"],
    4: ["C3-REF", "CZ-REF", "C4-REF"],
    1: ["P3-REF", "PZ-REF", "P4-REF"],
    3: ["O1-REF", "O2-REF"],
    2: ["T3-REF", "T5-REF", "T6-REF", "T4-REF"]
}