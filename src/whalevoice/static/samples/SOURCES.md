# Example recordings

These six files are **not** covered by the MIT licence of this repository. They are adapted from the DCLDE 2027 killer
whale data set and shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

> K. J. Palmer et al. *A Public Dataset of Annotated Orcinus orca Acoustic Signals for Detection and Ecotype
> Classification.* Scientific Data, 2025. <https://doi.org/10.1038/s41597-025-05281-5>

Changes: 40 seconds cut out, first channel only, converted to 16 kHz and 16 bits, sound below 50 Hz removed, scaled to
a common peak. `samples.json` holds the times of the calls marked by the experts who published the data. In
`northern_resident.flac` they were moved forward by 1.05 seconds, because the published marks of this hydrophone lie
after the calls in March 2022 (see `src/whalevoice/marks.py`).

| File | Content | Site | Day (UTC) | Recorded by | Source |
|---|---|---|---|---|---|
| `humpback.flac` | Humpback | carmanah point | 2022-06-29 | Fisheries and Oceans Canada (Whale Detection and Localization Program) | `dfo_wdlp/audio/carmanahpt/ST6249.220629235447.wav`, from second 25 |
| `southern_resident.flac` | Southern residents | haro strait | 2017-09-05 | Vancouver Fraser Port Authority and JASCO Applied Sciences | `vfpa/audio/vfpa-harostrait-nb/AMAR418.1.20170905T013001Z.wav`, from second 1615 |
| `northern_resident.flac` | Northern residents | carmanah point | 2022-03-12 | Fisheries and Oceans Canada (Whale Detection and Localization Program) | `dfo_wdlp/audio/carmanahpt/ST6249.220312151954.wav`, from second 90 |
| `transient.flac` | Transients | alaska | 2020-08-13 | University of Alaska Fairbanks and North Gulf Oceanic Society | `uaf/audio/kb/67424266.200813011511.wav`, from second 130 |
| `offshore.flac` | Offshores | alaska | 2023-04-28 | University of Alaska Fairbanks and North Gulf Oceanic Society | `uaf/audio/ms/6897.230428064011.wav`, from second 110 |
| `noise.flac` | No whale | lime kiln | 2019-07-05 | SMRU Consulting and the Whale Museum | `smru/audio/lime-kiln/LK_20190705_132600_000.wav`, from second 0 |

`whalevoice samples` creates the files again. The passages were picked by the annotations, before any model had heard them.

The data set calls its licence file `CC-BY-4.0.txt`, but the text inside is the ShareAlike version. The stricter one
is followed here.
