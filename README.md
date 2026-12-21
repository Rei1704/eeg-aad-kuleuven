# Auditory attention decoding on the KU Leuven EEG dataset

A small, reproducible study of EEG based auditory attention decoding (AAD): given
EEG from a listener who hears two competing talkers, decide which talker they attend.

It compares two decoders and, mainly, asks how much the reported accuracy depends on
how the data is split into training and test sets.

* **Linear backward model** (stimulus reconstruction): ridge regression from time
  lagged EEG (0 to 250 ms, 64 channels) to the speech envelope. The attended talker is
  the one whose envelope correlates best with the reconstruction.
* **Small CNN**: one convolution layer that classifies the attended ear (left or
  right) directly from 1 s of EEG, without using the audio.

## Data

KU Leuven Auditory Attention Detection dataset, version 2
([Zenodo 10.5281/zenodo.4004271](https://zenodo.org/records/4004271)), license
CC BY-NC-SA 4.0. 16 normal hearing subjects, 64 channel BioSemi EEG at 128 Hz, two
Dutch stories presented at once (one per ear), 20 trials and about 72 minutes per
subject. The data is not included here. Please cite Biesmans et al. (2016) and
Das et al. (2016) if you use it.

## Evaluation schemes

| Scheme | What is held out | What can still leak into training |
|---|---|---|
| Random windows | random windows from all trials | other windows of the same trial, same audio, same subject |
| Leave one trial out (linear) / held out trials (CNN) | whole trials | other trials with the same audio, same subject |
| Leave one story out | every trial that uses one story part (4 folds) | same subject |
| Leave one subject out | one whole subject | the same audio heard by other subjects |

The linear model is trained per subject (except leave one subject out). The CNN is
trained on windows pooled across subjects. The ridge penalty is always chosen by
nested cross validation inside the training data. The CNN uses fixed settings
(20 epochs, Adam, learning rate 1e-3) with no tuning on test data.

## Results

![accuracy vs decision window](results/accuracy_vs_window.png)

Mean accuracy over 16 subjects (SD across subjects). Full tables in
[results/summary_tables.md](results/summary_tables.md).

| | 1 s | 5 s | 30 s |
|---|---|---|---|
| Linear, random windows | 58.6% (2.4) | 67.1% (4.9) | 82.7% (8.2) |
| Linear, leave one trial out | 58.0% (2.6) | 66.5% (5.2) | 82.1% (8.1) |
| Linear, leave one story out | 56.9% (2.7) | 64.2% (5.3) | 79.1% (9.8) |
| Linear, leave one subject out | 55.8% (1.9) | 62.1% (3.7) | 75.4% (7.8) |
| CNN, random windows | 75.1% (10.3) | | |
| CNN, held out trials | 66.3% (15.8) | 70.3% (19.0) | 72.4% (19.9) |
| CNN, leave one subject out | 66.7% (10.4) | 70.3% (13.4) | 71.8% (15.5) |
| CNN, leave one story out | 51.2% (16.3) | 51.2% (21.9) | 51.6% (24.7) |

What I take from this:

1. **The linear model is stable across splits.** Accuracy falls only a few points
   from the leakiest split to leave one story out (82.7% to 79.1% at 30 s), and all
   16 subjects stay above chance (binomial test, p < 0.05) at every window length.
   It still drops further for new subjects (75.4%), as expected for a decoder that
   was never fitted to that person.
2. **The CNN looks best at short windows only under the leaky split.** At 1 s it
   reaches 75.1% with random windows, far above the linear model (58.6%). Holding
   out whole trials drops it to 66.3%.
3. **The CNN does not generalise to new stories.** When every trial with the test
   audio is held out, it falls to chance (about 51%) at every window length, even
   though it still reaches about 67% on new subjects who heard the same stories.
   My best guess is that it learned EEG patterns tied to specific parts of the
   stimuli rather than a general signature of attention. I have not tested this
   directly.
4. **Short windows are hard for the honest linear model.** Around 57% at 1 s and 64%
   at 5 s, which is the known speed versus accuracy problem for neuro steered
   hearing aids.

The pipeline is simplified (see below), so these numbers should not be read as a
replication of any specific paper.

A sanity check I also ran: choosing the ridge penalty with an inner leave one trial
out split (which shares audio with the validation trial) instead of an inner leave
one story out split made no meaningful difference (82.2% vs 82.1% at 30 s).
Both are in `results/linear_accuracy.csv`.

## Limitations

* Preprocessing approximates the authors' MATLAB script (`preprocess_data.m`):
  scipy gammatone filters with standard ERB bandwidth instead of AMToolbox, and
  Butterworth zero phase filters instead of their FIR filter. Filtering is applied
  to whole trials before cutting windows.
* One CNN architecture and one set of training settings. A larger network or other
  inputs could behave differently.
* The CNN predicts the attended ear, so it could also pick up eye movements toward
  the attended side (Rotaru et al. 2023). This dataset has no control for that. The
  chance level result under leave one story out suggests this was not a large
  effect for this model, but I did not test it.
* For leave one story out, every test trial of a subject in one fold has the same
  attended ear, so per subject CNN accuracy is very variable (large SD).
* No significance tests between schemes, only descriptive comparisons.

## How to run

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt

# download S1.mat ... S16.mat and stimuli.zip from Zenodo record 4004271 into data/kul
unzip data/kul/stimuli.zip -d data/stim

python scripts/01_preprocess.py --raw data/kul --stim data/stim/stimuli --out cache   # ~1 min
python scripts/02_run_linear.py --cache cache --out results                          # under 1 h on 4 CPU cores
python scripts/03_run_cnn.py --cache cache --out results                             # about 15 to 30 min on 4 CPU cores
python scripts/04_figures.py --results results
```

Tip: when two scripts run at once, set `OPENBLAS_NUM_THREADS=1` for the linear one,
otherwise the CPU threads fight and everything gets much slower.

`notebooks/walkthrough.ipynb` steps through one subject: the envelopes, the decoder
weights, and decisions at different window lengths.

## Layout

```
aad/data.py      loading, envelope extraction, filtering
aad/linear.py    lagged ridge decoder, nested penalty selection, window decisions
aad/cnn.py       small CNN, window cutting, training loop
scripts/         numbered pipeline scripts
results/         CSVs with per subject accuracy, tables and figure
notebooks/       walkthrough
```

## References

* Biesmans, Das, Francart, Bertrand (2016). Auditory inspired speech envelope extraction methods for improved EEG based auditory attention detection in a cocktail party scenario. IEEE TNSRE 25(5).
* Das, Biesmans, Bertrand, Francart (2016). The effect of head related filtering and ear specific decoding bias on auditory attention detection. J Neural Eng 13(5).
* O'Sullivan et al. (2015). Attentional selection in a cocktail party environment can be decoded from single trial EEG. Cerebral Cortex 25(7).
* Vandecappelle et al. (2021). EEG based detection of the locus of auditory attention with convolutional neural networks. eLife 10.
* Puffay et al. (2023). Relating EEG to continuous speech using deep neural networks: a review. J Neural Eng 20.
* Rotaru et al. (2024). What are we really decoding? Unveiling biases in EEG based decoding of the spatial focus of auditory attention. J Neural Eng.

Code: MIT license. Data: CC BY-NC-SA 4.0, from the original authors.
