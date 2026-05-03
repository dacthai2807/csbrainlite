CHANNEL_NAMES = [
    "FP1", "F7", "T3", "T5", 
    "FP2", "F8", "T4", "T6",
    "FP1", "F3", "C3", "P3", 
    "FP2", "F4", "C4", "P4"
]

REGION_IDS = [
    0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 4, 1, 0, 0, 4, 1
]

REGION_TOPOLOGY = {
    0: ["FP1", "F3", "F7", "FZ", "F4", "F8", "FP2"],  # Frontal
    4: ["C3", "CZ", "C4"],  # Central
    1: ["P3", "PZ", "P4"],  # Parietal
    2: ["T3", "T5", "T6", "T4"],  # Temporal
    3: ["O1", "O2"],  # Occipital
}