# CNN Training Experiments on CIFAR-10

A hyperparameter study on convolutional networks for CIFAR-10, covering network depth, dropout rate and learning rate, with every configuration repeated three times.

Individual work, 2025.

## What was varied

Three factors, each swept independently and each run three times so that the difference between configurations can be separated from run to run variance. Repeating runs is the part people skip, and it is the reason a single seed can make a worse configuration look better.

| Factor | Values tested | Runs each |
|---|---|---|
| Convolutional blocks (depth) | 3, 4, 5 | 3 |
| Dropout rate | 0.5, 0.7 | 3 |
| Learning rate | 0.0005, 0.001, 0.05 | 3 |

Accuracy and loss curves for every run are in [`experiments/`](experiments/), organised by factor and iteration. A final 80 epoch run is in [`experiments/final/`](experiments/final/).

## Reading the curves

The three learning rates are chosen to bracket the useful range rather than to sample it evenly. 0.05 is deliberately too large, and the loss curve shows what that looks like: the objective fails to settle. 0.0005 converges smoothly but slowly. 0.001 sits between them. Training and validation curves are plotted together throughout, so the gap between them, which is what actually indicates overfitting, is visible directly rather than inferred from a single test number.

The dropout comparison at 0.5 against 0.7 exists to test the same thing from the other side. Higher dropout should narrow the train and validation gap at some cost to training accuracy, and the curves show whether it did.

Data augmentation via `ImageDataGenerator` is applied in the final stage to expand the effective training set through image transformations.

## Repository layout

```
notebooks/
  cifar10_cnn_training.ipynb   Model definition, training loop, evaluation, augmentation
experiments/
  blocks/           iteration{1,2,3}blocks{3,4,5}   depth sweep
  dropout/          0.5_{1,2,3}, 0.7_{1,2,3}        dropout sweep
  learning-rate/    iteration{1,2,3}lr{0.0005,0.001,0.05}
  final/            80 epoch accuracy and loss curves
```

The trained weights file is not committed, at 60 MB. Re-running the final cells regenerates it.

## Running it

```bash
pip install -r requirements.txt
jupyter lab notebooks/cifar10_cnn_training.ipynb
```

CIFAR-10 downloads automatically through Keras on first run. A GPU is strongly recommended, the 80 epoch run is slow on CPU.

## Stack

Python, TensorFlow, Keras, NumPy, Matplotlib.

## Attribution

The training notebook is adapted from teaching material: Copyright (c) 2022 Angelo Cangelosi, MIT License, with code and examples adapted from Gulli and Pal (2017), *Deep Learning with Keras*, Packt Publishing, with support from Wenjie Huang. The original copyright notice is preserved in the notebook.

The base architecture and training loop are therefore not mine. What is mine is the experimental design layered on top: the choice of factors, the sweep ranges, the decision to repeat each configuration three times, and the resulting runs in `experiments/`.
