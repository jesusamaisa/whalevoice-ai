# WhaleVoice

**Finds humpback and killer whale calls in underwater recordings and names the killer whale group. Tested only on
hydrophones that the model has never heard.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-training-ee4c2c) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005ced) ![License](https://img.shields.io/badge/license-MIT-green)

Four groups of killer whales share the coast between California and Alaska. They do not mix, they eat different prey,
and each has its own calls. Knowing which group is near matters: the southern residents are endangered, and ships can
slow down for them. Hydrophones listen day and night, people cannot.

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

## Licences

Code: [MIT](LICENSE). The [example recordings](src/whalevoice/static/samples/SOURCES.md) are adapted from the DCLDE 2027
data set and stay under CC BY-SA 4.0.

> K. J. Palmer, E. Cummings, M. G. Dowd et al. *A Public Dataset of Annotated Orcinus orca Acoustic Signals for Detection and
> Ecotype Classification.* Scientific Data, 2025.
