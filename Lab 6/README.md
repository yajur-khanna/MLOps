# Lab 6: quantization and pruning for an on-device activity recognizer

Based on the course's [Quantization and Pruning lab](https://github.com/raminmohammadi/MLOps/blob/main/Labs/Model_Development/Quantization_and_Pruning/Quantization_and_Pruning.ipynb). The original shrinks an MNIST digit classifier with post-training quantization, quantization-aware training and pruning.

This version uses **its own example and its own data**: a model that would really run on a phone. It recognizes what a person is doing (walking, walking upstairs, walking downstairs, sitting, standing or lying down) from **2.56 seconds of the phone's accelerometer and gyroscope**. Running the model on the phone keeps the sensor data on the phone and works offline, but it needs a model that is small, accurate and fast.

The notebook, [`Quantization_and_Pruning_HAR.ipynb`](Quantization_and_Pruning_HAR.ipynb), is committed with the outputs of its last run. The original lab is kept unchanged in [`reference/`](reference/).

## The data

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), UCI Machine Learning Repository, licensed CC BY 4.0. Thirty volunteers aged 19 to 48 wore a smartphone on the waist. The signals are cut into windows of 128 readings (2.56 s at 50 Hz) that overlap by 50%. Each window has 9 channels: body acceleration, gyroscope and total acceleration, each on x, y and z.

Citation: Anguita, D., Ghio, A., Oneto, L., Parra, X. and Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN 2013.

The authors' own README adds that the data may not be used commercially. This lab is non-commercial.

The notebook downloads the 61 MB zip on its first run and stops if its SHA-256 is not `c00b8030…1031` (the full value is in the notebook). It extracts only the files it uses into `data/`, which is not committed.

The split:

| | People | Windows | Used for |
|---|---|---|---|
| Train | 17 | 5,870 | Training |
| Validation | 4 (people 1, 19, 26 and 30) | 1,482 | Early stopping, and choosing the model for the device |
| Test | 9 | 2,947 | Reporting only. Never used for any choice |

Validation holds out **whole people**. Neighboring windows overlap by half, so a random split would score the model on near-copies of its training windows.

## What is different from the original lab

| | Original lab | This lab |
|---|---|---|
| Data | MNIST digits | Phone sensor windows from 30 people doing 6 activities, checked against a SHA-256 |
| Model | A shallow 2-D CNN on 28×28 images (one convolution) | A 1-D CNN over 128 readings × 9 channels (two convolutions, 36,806 parameters) |
| Validation | A random 10% (`validation_split=0.1`), in the pruning step only | 4 whole people held out |
| Training | 1 epoch, no seed | Early stopping on the validation people, fixed seeds, deterministic ops |
| Post-training quantization | Dynamic range only | Dynamic range, float16, and **full integer (int8)** with a representative dataset. Full int8 is the format integer-only hardware needs: the Edge TPU, many NPUs, and microcontrollers without a floating-point unit |
| Quantization-aware training | Built from the *untrained* initial weights, then 1 epoch | Fine-tunes the trained baseline |
| Pruning schedule | `end_step` is computed for batch size 128, but `fit` runs at the default 32, so the target sparsity is reached a quarter of the way through | `end_step` comes from the batch size actually used. Every layer's sparsity is measured and checked |
| Combined techniques | Pruning, then quantization | Also pruning-preserving QAT (TF-MOT's collaborative optimization), and a sparsity sweep from 50% to 95% |
| Latency | Promised in the introduction, never measured | The median `invoke()` time on one thread, over 5 interleaved rounds |
| Results | The `ACCURACY` and `MODEL_SIZE` dictionaries are reset in each section | One table of every variant, with a McNemar test against the baseline |
| Interpreter | `tf.lite.Interpreter`, deprecated since TensorFlow 2.20 | LiteRT (`ai-edge-litert`) |
| Keras file | `.h5` | The native `.keras` format, saved from an uncompiled copy so that no optimizer state is included |
| Deployment | None | The model for the device is chosen on the validation people by a stated rule, and saved with the normalization it needs. A check shows that the two saved files alone reproduce its predictions from raw sensor readings |

## Files

| Path | What it is |
|---|---|
| `Quantization_and_Pruning_HAR.ipynb` | The notebook, with the outputs of its last run |
| `outputs/results.csv` | Every variant: size, gzipped size, accuracy, macro-F1, latency, and the McNemar test |
| `outputs/sparsity_sweep.csv` | Pruning plus full int8 at 50%, 70%, 80%, 90% and 95% sparsity |
| `outputs/size_vs_accuracy.png`, `outputs/sparsity_sweep.png`, `outputs/per_class_f1.png` | The charts |
| `outputs/har_edge_model.tflite`, `outputs/har_edge_model.json` | The model for the device, and its card. The card holds the channel order, the normalization, the int8 input scale and zero point, the class names, and the model's SHA-256 |
| `requirements.txt` | The exact versions the notebook was run with |
| `reference/` | The original lab |
| `data/`, `artifacts/` | Created by the notebook, not committed |

## Run it

From this folder, with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name lab6-tf --display-name "Python (Lab 6: TensorFlow)"

# run every cell and save the outputs into the notebook
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=lab6-tf Quantization_and_Pruning_HAR.ipynb
```

You can also open the notebook in Jupyter or VS Code and pick the **Python (Lab 6: TensorFlow)** kernel. After the first download, a full run took about 30 seconds on an Apple M5 laptop.

Notes on the setup:
- **Its own `.venv`.** TensorFlow fixes the versions of NumPy and other packages, so this lab does not share an environment with the other labs.
- **Keras 2.** TF-MOT works with Keras 2, but TensorFlow 2.16 and later ship Keras 3. The first cell sets `TF_USE_LEGACY_KERAS=1` before TensorFlow is imported, so TensorFlow uses `tf_keras`.
- **Expected log lines.** Two kinds of line from TensorFlow's C++ code still print, whatever the log settings, and neither is an error:
  - `fully_quantize: 0, ...`, once for each int8 conversion
  - `Created TensorFlow Lite XNNPACK delegate for CPU`, once

## Results

All numbers are from the committed run. Accuracy is on the 9 test people, whom the model never saw. "Smaller" compares gzipped sizes with the float TF Lite model. The gzipped size stands in for the download size, since app packages and model downloads are compressed.

| Variant | File | Gzipped | Smaller | Test accuracy | Change (points) | McNemar p |
|---|---|---|---|---|---|---|
| Baseline (Keras) | 170.4 KB | 135.6 KB | 1.0x | 92.53% | reference | |
| TF Lite float32 | 148.3 KB | 134.8 KB | 1.0x | 92.53% | 0.00 | 1.000 |
| PTQ dynamic range | 44.1 KB | 39.3 KB | 3.4x | 92.60% | +0.07 | 0.625 |
| PTQ float16 | 77.7 KB | 68.1 KB | 2.0x | 92.57% | +0.04 | 1.000 |
| PTQ full int8 | 45.4 KB | 38.8 KB | 3.5x | 92.40% | −0.13 | 0.523 |
| QAT full int8 | 44.3 KB | 35.2 KB | 3.8x | 91.92% | **−0.61** | **0.033** |
| Pruned 80% float32 | 148.3 KB | 41.5 KB | 3.2x | 92.53% | 0.00 | 1.000 |
| Pruned 80% + full int8 | 45.4 KB | 16.1 KB | 8.4x | 92.40% | −0.13 | 0.769 |
| Pruned 80% + PQAT full int8 | 44.3 KB | 15.1 KB | 8.9x | 92.74% | +0.21 | 0.621 |

![Gzipped size against test accuracy for every variant](outputs/size_vs_accuracy.png)

- **Full int8 quantization** made the model 3.5x smaller. Its accuracy changed by −0.13 points, which is within chance (p = 0.52).
- **Pruning pays off only when the file is compressed.** At 80% zeros, the file is still 148.3 KB, because a zero takes 4 bytes like any other weight. Gzipped, it is 41.5 KB.
- **Pruning plus int8 is the smallest.** It gives 16.1 KB (8.4x smaller). Pruning-preserving QAT gives 15.1 KB (8.9x), and all four layers stay at 80% zeros.
- **The only change beyond chance is QAT's drop**, −0.61 points (p = 0.033). Fine-tuning with fake quantization did not beat plain post-training int8 here, on either group of people.
- **Accuracy holds to 80% sparsity, then falls.** In the sweep, 50%, 70% and 80% sparsity stay within 1 point of the baseline. 90% loses 5 points (87.58%), and 95% falls to 64.10%.

![Accuracy and size against sparsity](outputs/sparsity_sweep.png)

- **Sitting is the hardest activity for every variant.** The baseline's F1 for sitting is 0.846, and it labels 76 of the 491 sitting windows as standing. Both are still postures, which a phone on the waist sees from almost the same angle. In the chart's two compressed models, no activity's F1 moves by more than 0.03.

![F1 per activity for three models](outputs/per_class_f1.png)

- **Latency** was measured on an Apple M5 laptop CPU, with LiteRT on one thread:
  - In the committed run, every variant takes 6.2 to 7.3 µs per window.
  - Dynamic range was the slowest in every run.
  - Int8 was never meaningfully faster than float.
  - Between runs, the same variant's time moved by up to about 1.3 µs.

  A model with one tiny layer takes 0.6 µs per call, so most of the time is the model's own work, not call overhead. Int8's speed-up belongs to hardware built for integer math (microcontrollers without a floating-point unit, NPUs, the Edge TPU), which this lab does not measure.

## Choosing the model for the device

The rule looks only at the 4 validation people. It picks **the smallest gzipped TF Lite variant whose validation accuracy is within 1 point of the baseline's**, and whose McNemar test on those people shows no real drop.

It chose **QAT full int8**:
- 35.2 KB gzipped
- validation change −0.40 points (p = 0.146)
- test accuracy 91.92%

On the validation people, the three pruned variants lost 2.7 to 3.4 points (p < 0.001), so the rule rejected them.

**The test people disagree.** On them, the pruned variants are as accurate as the baseline, and QAT full int8 is the one variant whose drop is beyond chance. The notebook breaks this down person by person. Two things make the validation verdict weak:

- **The baseline's validation score is a lucky maximum.** Early stopping kept the best of 19 epochs on these same 4 people. Across those epochs, their accuracy ranged from 94.74% to 97.84%, and every fine-tuned variant is compared with that peak.
- **Four people are few.**
  - Most of the validation loss of the two pruned int8 models comes from two people. Person 26 drops from 100% to 94–95%, and person 19 from 95% to 91%.
  - For the smallest of them, the error that grew most is sitting windows labeled as lying down (+35 windows).
  - On the test people, accuracy per person ranges from 63.3% (person 10) to 100% (person 24).
  - The variants trade errors between people. Pruning gains 7 to 9 points on person 10, and loses 2 to 4 points on persons 13, 18 and 20.

The lab keeps the rule's choice. Switching to a pruned model because it did well on the test people would be choosing on the test set, and the test score would stop being an honest estimate. The fix belongs in the protocol: choose with person-wise cross-validation over all 21 training people, so that no group of 4 decides alone.

### Using the saved model

The model is 45,360 bytes (36,080 gzipped). Its card has everything needed to prepare the input:

```python
import json
import numpy as np
from ai_edge_litert.interpreter import Interpreter

card = json.load(open("outputs/har_edge_model.json"))
interpreter = Interpreter(model_path="outputs/har_edge_model.tflite", num_threads=1)
interpreter.allocate_tensors()
mean = np.array(card["normalize"]["mean"], np.float32)
std = np.array(card["normalize"]["std"], np.float32)


def classify(raw_window):
    """raw_window: shape (128, 9), 2.56 s at 50 Hz, channels in card["channels"] order."""
    x = (np.asarray(raw_window, np.float32) - mean) / std
    x = np.clip(np.round(x / card["input_scale"] + card["input_zero_point"]), -128, 127).astype(np.int8)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x[np.newaxis])
    interpreter.invoke()
    return card["classes"][int(interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0].argmax())]
```

Run on the raw test windows, this snippet scores 91.92%, the same as the card.

## How it was tested

- **Checks inside the notebook.** Each one stops the run if it fails:
  - The download's SHA-256 matches.
  - No person is in more than one of train, validation and test.
  - The float TF Lite model gives the same prediction as Keras on at least 99.9% of the test windows. In this run it was 100%.
  - After pruning, every layer is at least 79% zeros (it measured 79.9% to 80%), and still is after pruning-preserving QAT.
  - The saved `.tflite` matches the SHA-256 in its card.
  - Using only the two saved files, all 2,947 raw test windows are classified exactly as in the notebook.
- **Repeat runs.** The notebook was run five times, plus one diagnostic re-run of its code. Every size and accuracy was identical each time. Only latency changes between runs.
- **Installing from scratch.** `pip install --dry-run --ignore-installed -r requirements.txt` resolves to the same versions as the environment that ran the notebook.
- **The README's code.** The snippet above was run on the test windows.
- **Not verified:**
  - Running on a phone or a microcontroller.
  - Running on Linux, Windows or Colab. Training on another platform may give slightly different numbers.

## Notes

- **The McNemar test is a guide, not an exact probability.** It treats windows as independent, and windows from the same person are not.
- **Latency is for comparison only.** It was measured on a laptop CPU, so it compares the variants with each other and does not predict the speed on a device.
