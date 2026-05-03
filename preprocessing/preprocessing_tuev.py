import mne
import numpy as np
import os
import pickle
import shutil
from tqdm import tqdm

"""
https://github.com/Abhishaike/EEG_Event_Classification
"""


def BuildEvents(signals, times, EventData):
    [numEvents, z] = EventData.shape
    fs = 200.0
    [numChan, numPoints] = signals.shape

    features = np.zeros([numEvents, numChan, int(fs) * 5])
    offending_channel = np.zeros([numEvents, 1])
    labels = np.zeros([numEvents, 1])

    offset = signals.shape[1]
    signals = np.concatenate([signals, signals, signals], axis=1)

    for i in range(numEvents):
        chan = int(EventData[i, 0])
        start = np.where((times) >= EventData[i, 1])[0][0]
        end = np.where((times) >= EventData[i, 2])[0][0]

        features[i, :] = signals[
            :, offset + start - 2 * int(fs): offset + end + 2 * int(fs)
        ]
        offending_channel[i, :] = int(chan)
        labels[i, :] = int(EventData[i, 3])

    return [features, offending_channel, labels]


def convert_signals(signals, Rawdata):
    signal_names = {
        k: v
        for (k, v) in zip(
            Rawdata.info["ch_names"], list(range(len(Rawdata.info["ch_names"])))
        )
    }

    new_signals = np.vstack((
        signals[signal_names["EEG FP1-REF"]] - signals[signal_names["EEG F7-REF"]],
        signals[signal_names["EEG F7-REF"]] - signals[signal_names["EEG T3-REF"]],
        signals[signal_names["EEG T3-REF"]] - signals[signal_names["EEG T5-REF"]],
        signals[signal_names["EEG T5-REF"]] - signals[signal_names["EEG O1-REF"]],
        signals[signal_names["EEG FP2-REF"]] - signals[signal_names["EEG F8-REF"]],
        signals[signal_names["EEG F8-REF"]] - signals[signal_names["EEG T4-REF"]],
        signals[signal_names["EEG T4-REF"]] - signals[signal_names["EEG T6-REF"]],
        signals[signal_names["EEG T6-REF"]] - signals[signal_names["EEG O2-REF"]],
        signals[signal_names["EEG FP1-REF"]] - signals[signal_names["EEG F3-REF"]],
        signals[signal_names["EEG F3-REF"]] - signals[signal_names["EEG C3-REF"]],
        signals[signal_names["EEG C3-REF"]] - signals[signal_names["EEG P3-REF"]],
        signals[signal_names["EEG P3-REF"]] - signals[signal_names["EEG O1-REF"]],
        signals[signal_names["EEG FP2-REF"]] - signals[signal_names["EEG F4-REF"]],
        signals[signal_names["EEG F4-REF"]] - signals[signal_names["EEG C4-REF"]],
        signals[signal_names["EEG C4-REF"]] - signals[signal_names["EEG P4-REF"]],
        signals[signal_names["EEG P4-REF"]] - signals[signal_names["EEG O2-REF"]],
    ))

    return new_signals


def readEDF(fileName):
    Rawdata = mne.io.read_raw_edf(fileName, preload=True)
    Rawdata.resample(200)
    Rawdata.filter(l_freq=0.3, h_freq=75)
    Rawdata.notch_filter((60))

    _, times = Rawdata[:]
    signals = Rawdata.get_data(units='uV')

    RecFile = fileName[0:-3] + "rec"
    eventData = np.genfromtxt(RecFile, delimiter=",")

    Rawdata.close()
    return [signals, times, eventData, Rawdata]


def save_pickle(obj, filename):
    with open(filename, "wb") as f:
        pickle.dump(obj, f)


def load_up_objects(BaseDir, OutDir):
    for dirName, subdirList, fileList in tqdm(os.walk(BaseDir)):
        print("Found directory:", dirName)

        for fname in fileList:
            if fname.endswith(".edf"):
                print("\t", fname)
                try:
                    signals, times, event, Rawdata = readEDF(
                        os.path.join(dirName, fname)
                    )
                    signals = convert_signals(signals, Rawdata)
                except (ValueError, KeyError):
                    print("Error in:", os.path.join(dirName, fname))
                    continue

                signals, offending_channels, labels = BuildEvents(signals, times, event)

                for idx, (signal, offending_channel, label) in enumerate(
                        zip(signals, offending_channels, labels)
                ):
                    sample = {
                        "signal": signal,
                        "offending_channel": offending_channel,
                        "label": label,
                    }

                    out_name = fname.split(".")[0] + "-" + str(idx) + ".pkl"
                    save_pickle(sample, os.path.join(OutDir, out_name))


root = "/data/zcb/data/TUEV/edf"
target = "/data/datasets/BigDownstream/TUEV_refine"

train_out_dir = os.path.join(target, "processed_train")
eval_out_dir = os.path.join(target, "processed_eval")

os.makedirs(train_out_dir, exist_ok=True)
os.makedirs(eval_out_dir, exist_ok=True)

print("processing TRAIN...")
load_up_objects(os.path.join(root, "train"), train_out_dir)

print("processing EVAL (TEST)...")
load_up_objects(os.path.join(root, "eval"), eval_out_dir)

root = target

train_files = os.listdir(os.path.join(root, "processed_train"))
test_files = os.listdir(os.path.join(root, "processed_eval"))

final_train_dir = os.path.join(root, "processed", "processed_train")
final_test_dir = os.path.join(root, "processed", "processed_test")

os.makedirs(final_train_dir, exist_ok=True)
os.makedirs(final_test_dir, exist_ok=True)

print("copy TRAIN...")
for file in tqdm(train_files):
    shutil.copy(
        os.path.join(root, "processed_train", file),
        os.path.join(final_train_dir, file)
    )

print("copy TEST...")
for file in tqdm(test_files):
    shutil.copy(
        os.path.join(root, "processed_eval", file),
        os.path.join(final_test_dir, file)
    )

print("done!")