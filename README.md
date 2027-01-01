# WhaleVoice

**Finds humpback and killer whale calls in underwater recordings and names the killer whale group. Tested only on
hydrophones that the model has never heard.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-training-ee4c2c) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005ced) ![License](https://img.shields.io/badge/license-MIT-green)

Four groups of killer whales share the coast between California and Alaska. They do not mix, they eat different prey,
and each has its own calls. Knowing which group is near matters: the southern residents are endangered, and ships can
slow down for them. Hydrophones listen day and night, people cannot.

**Contents:** [What it does](#what-it-does) · [Results](#results) ·
[Does it work somewhere else?](#does-it-work-somewhere-else) · [The recordings](#the-recordings) ·
[How it works](#how-it-works) · [Experiments](#experiments) · [Where it fails](#where-it-fails) ·
[The service](#the-service) · [Running it](#running-it) · [Reproducing the results](#reproducing-the-results) ·
[Project layout](#project-layout) · [Design decisions](#design-decisions) · [Limits](#limits) · [Licences](#licences)

## What it does

Give it a recording from a hydrophone, an underwater microphone. It returns, second by second, one of these answers:

- **no whale**, also when a ship, a sonar or a machine is loud,
- **humpback whale**,
- **killer whale**, with its group if the group is clear: southern resident, northern resident, transient (Bigg's) or
  offshore,
- **unsure**, if no answer is likely enough.

The project covers the whole way: choosing seven thousand short clips out of 1.5 TB of public recordings, comparing classic
models with neural networks, testing on places that were kept apart from the start, and a web service with a demo page
and monitoring.

## Results

Measured once, at the very end, on 1,918 clips from four places that no model was trained or chosen on.

| | EfficientNet-B0 | 95% interval | Guessing |
|---|---:|---:|---:|
| **Six classes, balanced accuracy** | **0.69** | 0.65 to 0.74 | 0.17 |
| Is there a whale at all? (area under the ROC curve) | 0.95 | 0.93 to 0.96 | 0.50 |
| No whale, humpback or killer whale | 0.86 | 0.80 to 0.91 | 0.33 |
| Which group, for killer whale clips | 0.67 | 0.62 to 0.73 | 0.25 |

Averages of three training runs; the first of them, with 0.70, is the model of the service. Balanced accuracy is the mean share of recognised clips per class, so that frequent classes
do not dominate. The intervals resample the 97 combinations of place and day, because clips of one day are not
independent.

![All models on the test hydrophones](reports/figures/models.png)

Three things stand out:

1. **Random splits flatter the model.** The same training reaches 0.76 when clips are divided at random and 0.56 when the
   hydrophones are new, see [the next section](#does-it-work-somewhere-else).
2. **Taking away the steady hum of each hydrophone helps most.** Without this step, the test score falls from 0.69 to
   0.54. Leaving out the pretrained weights or the noise mixing costs less.
3. **Finding whales is much easier than naming their group.** The service therefore may answer "killer whale, group unclear".

## Does it work somewhere else?

The quick way to test such a model is to cut recordings into clips and divide the clips at random. Neighbouring clips then end up in
training and test: the same pod, on the same day, behind the same ship, through the same microphone. To see what that hides, the same
5,306 development clips and the same training were judged in three ways. Each time, one half is predicted by a model
trained on the other half.

![Balanced accuracy for three ways of splitting](reports/figures/splits.png)

| The two halves share | EfficientNet-B0 | Support vector machine |
|---|---:|---:|
| days, recordings and hydrophones (random clips) | 0.76 | 0.49 |
| days and hydrophones (separate recordings) | 0.71 | 0.46 |
| **nothing (separate hydrophones)** | **0.56** | **0.33** |

The score is balanced accuracy, the mean of the six shares of recognised clips; guessing gives 0.17. **A quarter of the
apparent quality disappears at a new place.** The easier question, "is there a whale at all?", survives the move much better: the
area under the ROC curve only falls from 0.96 to 0.94.

The final score of 0.69 also comes from unheard hydrophones. It is higher than 0.56 because that model learned from ten
sites instead of five, and probably also because some places are easier than others.

## The recordings

[DCLDE 2027 killer whale data set](https://doi.org/10.1038/s41597-025-05281-5): recordings of nine organisations and projects
with more than 200,000 annotations, in a public bucket of NOAA. The recordings take more than 1.5 TB, so this project
reads only what it needs. WAV files are addressed by byte range, and the whole clip set is 567 MB on disk.

[`configs/clips.csv`](configs/clips.csv) lists the 7,224 clips of three seconds from 1,806 recordings between 2011 and 2023.

| Site | No whale | Humpback | Southern | Northern | Transient | Offshore | Days |
|---|---:|---:|---:|---:|---:|---:|---:|
| Barkley Canyon | 150 | 220 | – | – | – | – | 37 |
| Boundary Pass | 39 | – | 35 | – | 5 | – | 9 |
| Cape Elizabeth | 79 | 10 | 19 | – | 189 | – | 34 |
| North British Columbia | 299 | 220 | – | 449 | 220 | 419 | 89 |
| Orcasound | 170 | – | 146 | – | – | – | 13 |
| Quinault Canyon | 25 | – | – | – | 32 | 120 | 12 |
| Roberts Bank | 64 | 5 | 109 | – | 40 | – | 31 |
| Strait of Georgia | 150 | 110 | 110 | – | 108 | – | 15 |
| Swanson Channel | 139 | 110 | 109 | – | 21 | – | 11 |
| West Vancouver Island | 299 | 219 | 23 | 448 | 219 | 177 | 142 |
| **Carmanah Point** (test) | 268 | 73 | 219 | 171 | 82 | – | 10 |
| **Haro Strait** (test) | 196 | – | 220 | – | 5 | – | 35 |
| **Lime Kiln** (test) | 87 | 40 | 137 | – | – | – | 10 |
| **Southern Alaska** (test) | 56 | – | – | – | 220 | 144 | 42 |
| All clips | 2021 | 1007 | 1127 | 1068 | 1141 | 860 | |
| of these test | 607 | 113 | 576 | 171 | 307 | 144 | |

- **Four sites are only for the final test.** They were fixed before any model was trained. Together they hold all
  six classes.
- **Few clips per recording and day**, so that one chatty pod does not decide the result.
- **"No whale" is not silence.** Half of these clips are sounds that experts marked as ships, sonar or unknown machines; the
  rest lies at least five seconds away from every annotation.
- **Clips with two species or an uncertain annotation were left out.** Real recordings contain them.

![Three random clips of every class](reports/figures/examples.png)

## How it works

```mermaid
flowchart LR
    A[Recording<br/>any rate] --> B[16 kHz, mono<br/>high-pass 50 Hz]
    B --> C[Mel spectrogram<br/>96 bands]
    C --> D[Remove the steady<br/>background per band]
    D --> E[EfficientNet-B0<br/>3 s window, 1 s step]
    E --> F[Calibrated<br/>probabilities]
    F --> G{Clear enough?}
    G -->|yes| H[Group or species]
    G -->|group unclear| I[Killer whale]
    G -->|no| J[Unsure]
```

**Background removal.** Every hydrophone hums in its own way. A model can use the hum to guess the site, and the site to
guess the whale. Subtracting the median of each frequency band takes the hum away and leaves the calls.

**Noise mixing.** During training, the background of another site is added to the clip, so the hum that remains does
not predict the class.

**No best epoch.** All networks train for 15 epochs and the last one is used. Every choice was made on the ten
development sites.

## Experiments

All choices were made on the ten development sites: five sites predicted by a model trained on the other five, then
the other way round. Networks are averaged over three runs. The differences come from the same resampled encounters
(site and day), 393 in total.

| Model | Balanced accuracy | Whale or not (AUC) | Species | Killer whale group | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| **EfficientNet-B0** | **0.556** | **0.938** | **0.77** | **0.52** | |
| without noise mixing | 0.533 | 0.927 | 0.77 | 0.49 | −0.03 to −0.01 |
| without ImageNet weights | 0.519 | 0.914 | 0.74 | 0.49 | −0.06 to −0.01 |
| without background removal | 0.504 | 0.906 | 0.76 | 0.46 | −0.08 to −0.03 |
| Small CNN, 0.4 million parameters | 0.474 | 0.903 | 0.61 | 0.45 | −0.11 to −0.04 |
| AudioSet transformer + logistic regression | 0.473 | 0.897 | 0.71 | 0.45 | −0.12 to −0.06 |
| Logistic regression on MFCC statistics | 0.391 | 0.753 | 0.51 | 0.42 | −0.19 to −0.13 |
| Random forest on MFCC statistics | 0.341 | 0.756 | 0.51 | 0.34 | −0.24 to −0.19 |
| Support vector machine on MFCC statistics | 0.329 | 0.732 | 0.52 | 0.35 | −0.25 to −0.20 |

*Species* tells no whale, humpback and killer whale apart (guessing 0.33); *group* is measured on killer whale clips only (guessing
0.25).

- **Removing the background matters most.** Without it, the classic models lose another 0.07 to 0.10.
- **Weights learned from photos help with sound.** A spectrogram is not a photo, but edges and textures are useful in both.
- **A large model for everyday sounds gets far without any training of a network.** It is as good as the small CNN that
  was trained on whales, and clearly behind EfficientNet.

## Where it fails

![Confusion matrix on the test clips](reports/figures/confusion.png)

- **Groups are mixed up with each other more often than with silence.** 19% of the transient clips are called northern residents, 18% of
  the offshore clips southern residents.
- **False alarms are twice as frequent in unmarked sound.** Clips that experts marked as a ship, a sonar or a machine are called a whale
  in 12% of the cases, clips from stretches without any mark in 23%. Some of those may hold faint calls that nobody marked; this was
  not checked.
- **Some published marks are late.** At Carmanah Point, the marks of March 2022 lie 1.05 seconds after the calls; in June 2022 they fit.
  The demo page made this visible, and `whalevoice marks` now measures it for every site and month. In 72 test clips the call is
  therefore missing or cut off almost completely. The test set was not changed after the fact; without those clips the
  score would be 0.71 instead of 0.69. No other month shows such a clear shift.
- **The four places differ.**

| Test site | Clips | Days | Six classes | Whale or not (AUC) | Classes present |
|---|---:|---:|---:|---:|---:|
| Lime Kiln | 264 | 10 | 0.80 | 0.96 | 3 |
| Carmanah Point | 813 | 10 | 0.77 | 0.92 | 5 |
| Southern Alaska | 420 | 42 | 0.66 | 0.97 | 3 |
| Haro Strait | 421 | 35 | 0.58 | 0.96 | 3 |

Haro Strait has only five transient clips, and they count as much as the 220 southern resident clips, so its score is
uncertain. The scores of two places with different classes cannot be compared directly.

## The service

![The demo page with a recording, the answer per second and the calls marked by experts](docs/screenshot.jpg)

The page shows the spectrogram of a recording, the answer for every second and, for the six examples, the calls that experts
marked. All examples come from test sites, so the model has heard none of them. They were picked by their annotations, not by the
answers: the humpback example is not recognised and stays in.

```bash
curl -F file=@src/whalevoice/static/samples/northern_resident.flac http://127.0.0.1:8000/api/v1/classify
```

```json
{
  "seconds": 40.0,
  "segments": [
    {"start": 0.0, "end": 8.78, "label": "northern_resident", "name": "Killer whale, northern resident", "probability": 0.771},
    {"start": 8.78, "end": 9.76, "label": "killer_whale", "name": "Killer whale, group unclear", "probability": 0.783},
    {"start": 9.76, "end": 13.66, "label": "unsure", "name": "Unsure", "probability": 0.553}
  ]
}
```

The answer is shortened here. It also holds the six probabilities for every second.

**"Unsure" is an answer.** The network's probabilities were too confident, so they are softened with one number (temperature 1.7) that was
fitted on the development sites. An answer needs at least 70%. If no group reaches that but the killer whale groups do
together, the answer is "killer whale, group unclear". On the test clips:

| | |
|---|---:|
| Clips that get a definite answer | 68% |
| Right, if there is an answer | 89% |
| Killer whale clips for which a group is named | 33% |
| Right, if a group is named | 82% |
| Clips without a whale that are called a whale | 10% |
| Whale clips that get the answer "no whale" | 0.4% |

| Endpoint | |
|---|---|
| `POST /api/v1/classify` | WAV, FLAC, OGG or MP3, up to 50 MB and ten minutes. `?picture=true` adds the spectrogram |
| `GET /api/v1/model` | Classes, threshold and training sites, read from the model file |
| `GET /api/v1/health`, `GET /metrics` | For Docker and Prometheus |

**How a long recording is read.** A window of three seconds moves on by one second. Every second gets the average of the windows
around it, and neighbouring seconds with the same answer become one segment.

**Uploads are not trusted.** Size and length are limited, the file name is ignored, and anything that is not sound or
contains only silence is refused with a clear message.

**Speed.** The service runs on the processor with ONNX Runtime and a model file of 16 MB. One minute of sound takes
0.49 seconds with one thread, 0.31 with four and 0.28 with eight (Intel Core i5-13500H), so four are the default.

**Monitoring.** Nobody labels sound in production, so accuracy cannot be watched. The service reports the share of
"unsure" answers and the balance between low and high frequencies; a jump in either points to a broken hydrophone or a
place the model does not know. `docker compose --profile monitoring up` adds Prometheus with two alerts and a Grafana
dashboard.

## Running it

With Docker:

```bash
docker compose up --build        # http://127.0.0.1:8000
```

With [uv](https://docs.astral.sh/uv/), without installing PyTorch:

```bash
uv sync --no-default-groups
uv run --no-default-groups uvicorn --factory whalevoice.api:create_app
```

The trained model is part of the repository, so nothing has to be downloaded. Settings are environment variables:

| Variable | Default | |
|---|---|---|
| `WHALEVOICE_THREADS` | `4` | Processor threads for the model |
| `WHALEVOICE_MAX_UPLOAD_MB` | `50` | Largest file |
| `WHALEVOICE_MAX_SECONDS` | `600` | Longest recording |
| `WHALEVOICE_MODEL_PATH` | `models/classifier.onnx` | Another exported model |

## Reproducing the results

Needs a graphics card with 6 GB and about 4 GB of transfer.

```bash
uv sync
uv run whalevoice download   # the clips of the list
uv run whalevoice marks      # do the published marks lie on the sounds?
uv run whalevoice validate   # comparisons on the development sites
uv run whalevoice test       # once, at the very end
uv run whalevoice export     # calibrate, write and check models/classifier.onnx
uv run whalevoice figures
uv run pytest
```

## Project layout

```text
configs/clips.csv           the chosen clips: class, site, day, recording, start
models/classifier.onnx      the network of the service with its settings inside
reports/                    all measurements as JSON, and the figures
monitoring/                 Prometheus rules, Grafana dashboard
src/whalevoice/
  catalogue.py download.py  choose clips from the annotations, fetch only their bytes
  audio.py features.py      decoding, mel spectrogram, background removal
  marks.py                  do the published marks lie on the sounds?
  dataset.py split.py       clips in memory, test sites apart, three ways of splitting
  classic.py audioset.py    logistic regression, SVM, random forest; pretrained transformer
  network.py                small CNN and EfficientNet, noise mixing, training
  evaluate.py               scores by class, species and group, intervals over encounters
  experiments.py            all comparisons
  serving.py export.py      calibration, threshold, ONNX file, check of that file
  classifier.py api.py      recordings of any length, HTTP service
  monitoring.py static/     metrics, demo page, example recordings
  samples.py figures.py cli.py
tests/
```

## Design decisions

- **The test sites were fixed first.** They are listed in the code, and every experiment separates them before anything is
  trained.
- **Training and service share one feature file** that needs only NumPy and SciPy. The service cannot compute its input
  differently, and the image does without PyTorch. Tests compare the spectrogram with librosa.
- **The model file knows its settings.** Classes, temperature, threshold and background removal are stored inside the ONNX
  file, so code and model cannot drift apart.
- **Three answers instead of one score.** People on a ship need "killer whale, group unclear" more than a wrong name.
- **Intervals over encounters.** Clips of one day at one site show the same animals and the same weather. Treating
  them as independent would make every interval far too narrow.
- **EfficientNet instead of a large transformer.** Used as it is, the transformer that learned from two million YouTube clips scored lower
  (see [Experiments](#experiments)), and it is about twenty times larger. Training it on whales was not tried.

## Limits

- **One region.** All recordings come from the coast between Washington and Alaska. Other oceans, other whales and other
  killer whale groups are unknown to the model; it would still give one of its answers.
- **The share of whales is not natural.** 72% of the clips contain a whale, in the sea it is far less. The
  false alarm rate above matters more there than the accuracy.
- **The groups are not evenly spread.** All northern resident test clips come from one hydrophone in one month, all offshore test clips from
  Alaska. Their scores say less than their number of clips suggests.
- **Three seconds at a time.** The model does not use that whales call in series, or that a whole pod belongs to one
  group. Combining the answers of a recording would be the next step.
- **Annotations are not perfect**, see the late marks above, and nobody checked the false alarms by ear.
- **Not for decisions about ships or whales.** This is a study project without a test in operation.

## Licences

Code: [MIT](LICENSE). The [example recordings](src/whalevoice/static/samples/SOURCES.md) are adapted from the DCLDE 2027
data set and stay under CC BY-SA 4.0.

> K. J. Palmer, E. Cummings, M. G. Dowd et al. *A Public Dataset of Annotated Orcinus orca Acoustic Signals for Detection and
> Ecotype Classification.* Scientific Data, 2025.
