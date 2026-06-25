# Neural Network Model Protection with Piracy Identification and Tampering Localization Capability

This repository contains cleaned research code for the paper **Neural Network Model Protection with Piracy Identification and Tampering Localization Capability**, published at **ACM MM '22**.

- Paper: [Neural Network Model Protection with Piracy Identification and Tampering Localization Capability](https://doi.org/10.1145/3503161.3548247)
- DOI: [10.1145/3503161.3548247](https://doi.org/10.1145/3503161.3548247)
- Venue: Proceedings of the 30th ACM International Conference on Multimedia, MM '22
- Pages: 2881-2889
- Authors: Cheng Xiong, Guorui Feng, Xinran Li, Xinpeng Zhang, and Chuan Qin

The project implements a neural network model hashing method for model protection. The hash sequence is designed for two protection tasks: identifying pirated neural network models and localizing model tampering.

This repository provides the released implementation package for academic use. Large datasets, trained hash models, tampered/test models, generated outputs, and experiment result files are intentionally not included.

## Features

- Train model hash generators for neural network model protection.
- Identify pirated or fine-tuned models by comparing model hash distances.
- Test unrelated/different models for non-piracy separation.
- Evaluate robustness under fine-tuning, pruning, and parameter tampering.
- Localize tampered model parts with part-level hash generation.
- Includes lightweight baseline/test-model source code for VGG, ResNet, and MobileNet variants.
- Keeps the main experimental code path and excludes local development artifacts and generated files.

## Repository Layout

```text
.
|-- train_1.py                    # Train the main hash generation model
|-- test_similar.py               # Pirated/similar model identification tests
|-- test_different.py             # Different/non-pirated model tests
|-- vicious_tamper.py             # Malicious tampering and localization tests
|-- test_distribution.py          # Hash distribution visualization
|-- test_PSNR.py                  # Tampering quality/PSNR-related tests
|-- model.py                      # Target model definitions and training utilities
|-- model_1.py                    # Model hash network definitions
|-- trainset.py                   # Dataset helpers
|-- utils.py                      # Hashing, metrics, pruning, and I/O helpers
|-- tampering_test_model/         # Source for auxiliary target-model experiments
|-- data/                         # Placeholder for datasets
|-- models/                       # Placeholder for trained hash models
|-- temp/                         # Placeholder for temporary files
`-- test_result/                  # Placeholder for experiment results
```

## Code Map

According to the original project notes:

- `train_1.py` trains the hash generation model.
- `test_similar.py` tests pirated/similar models.
- `test_different.py` tests non-pirated/different models.
- `model_1.py` defines the hash-model structure; the `out_features` value controls the hash sequence length.

Based on the source-code structure, this release follows the same core path:

| File | Role |
| --- | --- |
| `train_1.py` | Main training entry for the dual-branch model hash generator. The active block trains `model_1.PartModel`; additional hash-length and single-branch variants are present in the file but gated by `exit()`/commented sections. |
| `model_1.py` | Core hash-network definitions. `PartModel` is the main dual-branch hash model; `PartModel30`, `PartModel40`, and `PartModel60` change the hash length through the final dense layer; `PartModelSingle1` and `PartModelSingle2` are single-branch ablation variants; `PartModel2`, `PartModel3`, and `EDModel` support part-level tampering/localization experiments. |
| `model.py` | Target-model library and training utilities for VGG, ResNet, ShuffleNet, MobileNet, and related variants used to generate or load model samples. |
| `test_similar.py` | Evaluates hash distances between original and pirated/similar models, including fine-tuned and pruned variants. |
| `test_different.py` | Evaluates hash distances for unrelated/non-pirated models. |
| `vicious_tamper.py` | Builds part-level hashes, applies parameter tampering, and checks tampering localization. |
| `test_distribution.py` | Visualizes parameter/hash distribution before and after pruning-style transformations. |
| `test_PSNR.py` | Computes PSNR-style comparisons between model parameters and hash/tamper outputs. |
| `utils.py`, `trainset.py` | Shared helper functions for writing results, processing model parameters, loading data, and calculating metrics. |

Auxiliary local-development files from the original working directory, including `model_2.py`, `train_2.py`, `dynamic_conv.py`, `test_adliation.py`, `test_tamper_model_performance.py`, `main.py`, and `test_project/`, are not included in this release. The released files focus on the primary training, evaluation, and tampering-localization workflow documented above.

## Installation

Python 3.8 is recommended. The code uses PyTorch and supports CUDA acceleration when a compatible GPU environment is available.

```bash
conda create -n partmodelhash python=3.8
conda activate partmodelhash
pip install -r requirements.txt
```

If your CUDA version requires a specific PyTorch build, install PyTorch and torchvision from the official PyTorch selector first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Required External Assets

The experiment code expects local datasets and pretrained/test models that are too large for GitHub. Place them under the following directories or pass custom paths through script arguments where available.

| Path | Expected content |
| --- | --- |
| `data/` | Datasets such as CIFAR-10, CIFAR-100, FashionMNIST, and MNIST |
| `models/` | Trained model hash generators such as `hash_model_*.pkl` |
| `test_result/` | CSV/XLSX/figure outputs produced by evaluation scripts |
| `temp/` | Temporary experiment files |
| `tampering_test_model/*/trained_models/` | Auxiliary VGG/ResNet/MobileNet checkpoints |
| `tampering_test_model/*/outputs/` | Auxiliary model training logs and figures |

Some scripts contain experiment-specific default paths such as `F:/MyProject/...`, `F:/ModelDataset/...`, or `I:/model_hash_3/...`. Update these paths for your local setup, or provide available command-line arguments such as `--save_path`, `--train_path_o`, and `--train_path_f`.

## Usage

Train the main model hash generator:

```bash
python train_1.py --save_path ./models/ --train_path_o <original_model_dir>/ --train_path_f <fine_tuned_model_dir>/
```

Run piracy/similarity testing after placing a trained hash model in `models/` and updating the hard-coded hash-model path in the script:

```bash
python test_similar.py
```

Run tests for unrelated models:

```bash
python test_different.py
```

Run malicious tampering and localization experiments:

```bash
python vicious_tamper.py
```

The scripts contain experiment-specific constants, including GPU ids, dataset groups, model counts, hash lengths, and output paths. Review the top-level variables and path constants in each script before running. Several scripts accept path arguments, while some model paths should be adjusted directly in the corresponding script.

## Environment Notes

- Core code uses PyTorch and torchvision.
- Some scripts select `cuda:0` or `cuda:1` directly. Adjust the device setting according to the local hardware configuration.
- `test_similar.py` imports a TensorFlow/Keras compatibility symbol, and the VGG auxiliary code uses legacy Keras APIs. TensorFlow/Keras is mainly required for those auxiliary VGG-related workflows.
- The included `requirements.txt` is a reconstructed dependency list based on source imports and is intended as a starting point for environment setup. Depending on the CUDA/PyTorch stack and the selected experiment, additional version adjustments may be required.

## Citation

If you use this code in academic work, please cite:

```bibtex
@inproceedings{10.1145/3503161.3548247,
  author = {Xiong, Cheng and Feng, Guorui and Li, Xinran and Zhang, Xinpeng and Qin, Chuan},
  title = {Neural Network Model Protection with Piracy Identification and Tampering Localization Capability},
  year = {2022},
  isbn = {9781450392037},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3503161.3548247},
  doi = {10.1145/3503161.3548247},
  booktitle = {Proceedings of the 30th ACM International Conference on Multimedia},
  pages = {2881-2889},
  numpages = {9},
  keywords = {model hashing, neural networks, piracy identification, tampering localization},
  location = {Lisboa, Portugal},
  series = {MM '22}
}
```

## License

No project-level license file is currently included. Third-party auxiliary model folders may contain their own license files.
