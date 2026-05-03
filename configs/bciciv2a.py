CHANNEL_NAMES = [
    "Fz",
    "FC3", "FC1", "FCZ", "FC2", "FC4",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP3", "CP1", "CPZ", "CP2", "CP4",
    "P1", "PZ", "P2", "POZ"
]

REGION_IDS = [
    0, # 'Fz'
    4, # 'FC3'
    4, # 'FC1'
    4, # 'FCZ'
    4, # 'FC2'
    4, # 'FC4'
    4, # 'C5'
    4, # 'C3'
    4, # 'C1'
    4, # 'CZ'
    4, # 'C2'
    4, # 'C4'
    4, # 'C6'
    4, # 'CP3'
    4, # 'CP1'
    4, # 'CPZ'
    4, # 'CP2'
    4, # 'CP4'
    1, # 'P1'
    1, # 'PZ'
    1, # 'P2'
    1, # 'POZ'
]

REGION_TOPOLOGY = {
    0: ["Fz"],
    4: ["FC3", "FC1", "FCZ", "FC2", "FC4",
        "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
        "CP3", "CP1", "CPZ", "CP2", "CP4"],
    1: ["P1", "PZ", "P2", "POZ"]
}