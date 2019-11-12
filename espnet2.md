# ESPNet2 development plan

## Why?

- There are too many ugly codes disregarding readability, extensibility, mentenacability, testability and etc.
- We need more flexible Mini-Batch-Iterator and DNN-Trainer for future development.
- We also need to separate the main recipes from the dependencies on Kaldi-binary and Chainer for userbility.

## Main changings

- I created [espnet2/] and [egs2/]. "2" represents our decision for this direction.

