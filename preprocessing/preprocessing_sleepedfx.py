from pathlib import Path
import torch

from braindecode.datasets import SleepPhysionet
from braindecode.preprocessing import preprocess, Preprocessor
from braindecode.preprocessing.windowers import create_windows_from_events
from sklearn.preprocessing import scale as standard_scale

n_jobs = 4

# sampling & windowing
target_sfreq = 200          # <- resample to 200 Hz
window_size_s = 30
window_size_samples = window_size_s * target_sfreq  # 30s * 200 Hz = 6000

# filtering
high_cut_hz = 30.0          # low-pass only (None, 30)
factor_v_to_uv = 1e6        # V -> µV

# label mapping (merge N3/N4 per AASM)
mapping = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4,
}

# output root 
dataset_root = Path("/data/downstream/sleep_edf_stelar")
(dataset_root).mkdir(parents=True, exist_ok=True)
for lab in range(5):
    (dataset_root / str(lab)).mkdir(parents=True, exist_ok=True)

# subjects 0..82 with missing: [39, 68, 69, 78, 79]
all_subjects = [s for s in range(0, 83) if s not in {39, 68, 69, 78, 79}]

preprocessors_record = [
    Preprocessor(lambda data: data * factor_v_to_uv),         # V -> µV
    Preprocessor('filter', l_freq=None, h_freq=high_cut_hz, n_jobs=n_jobs),
    Preprocessor('resample', sfreq=target_sfreq, n_jobs=n_jobs),
]

# channel-wise z-score on windows
preprocessors_window = [
    Preprocessor(standard_scale, channel_wise=True)
]


for sub in all_subjects:
    # load subject (both recordings for the subject)
    dataset = SleepPhysionet(subject_ids=[sub], crop_wake_mins=30)  # crop long wake
    preprocess(dataset, preprocessors_record)
    
    print(dataset.description)

    # create non-overlapping 30s windows aligned to events
    windows_dataset = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=window_size_samples,
        window_stride_samples=window_size_samples,
        preload=True,
        mapping=mapping,
    )

    # normalize each window channel-wise
    preprocess(windows_dataset, preprocessors_window)

    # save windows (label folders only)
    for i, (X, y, meta) in enumerate(windows_dataset):
        lbl = int(y)
        cls_dir = dataset_root / str(lbl)
        cls_dir.mkdir(parents=True, exist_ok=True)

        # rec_id = meta.get('recording', 'rec')
        # start  = meta.get('i_window_in_trial', i)
        save_path = cls_dir / f"s{sub}_{meta[1]}_{meta[2]}.pt"

        torch.save(torch.tensor(X, dtype=torch.float32), save_path)

print("done")