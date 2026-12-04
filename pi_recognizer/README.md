# Touchless Music Controller: gesture recognition (Raspberry Pi side)

The top-level `README.md` explains the whole system, every file and how to run it. This file
keeps the recognizer-specific notes.

Camera frame -> **MediaPipe Hand Landmarker** (pretrained, frozen) -> 21 hand keypoints
-> normalized 63-d feature -> **our own MLP classifier** (trained on HaGRID).

Classes: `one`, `two`, `three`, `four`, `five`, `none` (fist / relaxed hand, never triggers).
HaGRID mapping (see `gesture_lib.py`): one<-one, two<-peace+two_up, three<-three+three2,
four<-four, five<-palm, none<-fist+no_gesture.

Baseline for comparison: a finger-counting rule (no training).

## Files

| File | Runs on | What it does |
|---|---|---|
| `gesture_lib.py` | both | MediaPipe wrapper, feature normalization, rule baseline, numpy MLP, camera |
| `setup_models.sh` | both | downloads `models/hand_landmarker.task` |
| `download_data.sh` | Mac | downloads the HaGRID 30k / 384p sample (~1 GB) |
| `extract_landmarks.py` | Mac | HaGRID hand boxes -> keypoints CSV |
| `train.py` | Mac | trains the MLP, exports `models/gesture_mlp.npz`, HaGRID confusion matrices |
| `capture_test.py` | Pi | takes our own test photos with the Arducam |
| `eval_testset.py` | Pi (or Mac) | accuracy + confusion matrix on our photos, per-distance accuracy, latency |
| `live_demo.py` | Pi (or Mac) | live recognition from the camera, or `--image` for one photo |
| `make_gallery.py` | Pi (or Mac) | one photo per gesture with skeleton + prediction -> `results/gallery_1m.png` (for the slides) |

## 1. Train on the Mac (about 30-60 min, mostly download + keypoint extraction)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt
bash setup_models.sh
bash download_data.sh
python extract_landmarks.py --root data/raw --out data/hagrid_features.csv
python train.py --features data/hagrid_features.csv
```

Check `results/metrics.json`, `results/cm_hagrid_mlp.png`, `results/cm_hagrid_rule.png`.
Quick sanity check with the Mac webcam: `python live_demo.py --backend opencv`.

## 2. Copy to the Pi

Clone this repository on the Pi; it has the code and our trained `models/gesture_mlp.npz`
(no training data). Then download the MediaPipe model with `bash setup_models.sh`:

```bash
git clone <repo URL> && cd <repo>/pi_recognizer && bash setup_models.sh
```

## 3. On the Pi (64-bit Raspberry Pi OS)

MediaPipe 1.x crashes on the Pi 4 ("Illegal instruction"), so we use mediapipe 0.10.18 in a
Python 3.12 venv made with uv; the camera is read through the system Python (`cam_stream.py`).

```bash
sudo apt install -y python3-picamera2
curl -LsSf https://astral.sh/uv/install.sh | sh
cd <repo>/pi_recognizer
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-pi-lock.txt
source .venv/bin/activate

# one photo -> prediction
python live_demo.py --image some_hand.jpg
# live stream, prints gestures + FPS + latency
python live_demo.py

# our test set: ~20 photos per class at each distance
for g in one two three four five none; do
  python capture_test.py --label $g --tag 1m --n 20
done
python eval_testset.py --root data/arducam_test --vis   # --vis: annotated photos in results/vis/
python make_gallery.py --tag 1m                           # results/gallery_1m.png for the slides
```

`eval_testset.py` writes `results/cm_arducam_mlp.png`, `results/cm_arducam_rule.png`
and `results/arducam_metrics.json` (detection rate, accuracy, accuracy per distance tag,
median MediaPipe and MLP time per frame on the Pi).


## Sending gestures to the MacBook (final)

`python live_demo.py --mac <MAC_IP>` sends each confirmed gesture to `gesture_server` in
`../mac_controller/`. The protocol and the gesture-to-action mapping are in the top-level
README and in `mac_link.py`.
