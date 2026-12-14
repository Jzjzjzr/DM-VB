# DM-VB

Code for **Mixture-of-Experts Diffusion Models for Adaptive Massive MIMO Channel Estimation via Variational Bayesian Inference**.

Zhuorui Jiang, Jun Fang, Boyu Ning, Hongbin Li, and Ying-Chang Liang. 

[[IEEE](https://ieeexplore.ieee.org/document/11770252/)]

DM-VB combines a library of pretrained diffusion experts with variational Bayesian inference to jointly estimate the MIMO channel and the expert responsibilities. Each expert learns a particular propagation environment, allowing inference to adapt to different channel distributions, including environments with imbalanced training data.

The main script is [`vb_estimation.py`](vb_estimation.py). This release includes pretrained models for the **CDL-A-scarce** and **CDL-D-scarce** settings, together with 100 test channels for each of CDL-A and CDL-D. Training and validation datasets must be generated separately.

## Installation

The development environment uses **Python 3.12.12**, **PyTorch 2.9.0+cu130**, and **torchvision 0.24.0+cu130** on Windows. An NVIDIA GPU is recommended for both the training and the inference.

After cloning or downloading this repository, run the following commands from the repository root.

```bash
conda create -n dm-vb python=3.12 -y
conda activate dm-vb
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

For a different CUDA version or a CPU-only installation, select the corresponding PyTorch build using the [official installation instructions](https://pytorch.org/get-started/previous-versions/#v290). The version pins in `requirements.txt` also accept the matching CUDA builds.

## Pretrained models and test data

The supplied expert libraries correspond to the two imbalanced training settings in Fig. 5(a) and Fig. 5(d) of our paper. The suffixes `1K` and `10K` indicate the number of training channels for each expert.

| Setting | Expert library in the order of the columns of `rho` | Training samples per expert |
| --- | --- | --- |
| CDL-A scarce | `CDL_A_1K`, `CDL_B_10K`, `CDL_C_10K`, `CDL_D_10K` | 1,000 / 10,000 / 10,000 / 10,000 |
| CDL-D scarce | `CDL_A_10K`, `CDL_B_10K`, `CDL_C_10K`, `CDL_D_1K` | 10,000 / 10,000 / 10,000 / 1,000 |

Each expert directory under [`results/`](results/) contains its architecture and diffusion configuration, together with a pretrained checkpoint.

```text
results/<expert_name>/
    sim_params.json
    train_models/
        model-<checkpoint>.pt
```

The inference script reconstructs each model from `sim_params.json`. Keep one checkpoint in each `train_models/` directory because the loader selects the last `.pt` file in directory listing order.

The directories `results/CDL_ABCD_A1K/` and `results/CDL_ABCD_D1K/` additionally contain pooled-data diffusion models for the corresponding imbalanced settings, each trained on 31,000 samples in total.

The [CDL-A](sample_data/CDL-A_Nt64_Nr16_ULA0.50_seed999_test.mat) and [CDL-D](sample_data/CDL-D_Nt64_Nr16_ULA0.50_seed999_test.mat) test files are included under `sample_data/`.

```text
sample_data/CDL-A_Nt64_Nr16_ULA0.50_seed999_test.mat
sample_data/CDL-D_Nt64_Nr16_ULA0.50_seed999_test.mat
```

Each MAT file contains a complex array named `h_test` with shape `[100, 1024]`. Each row represents a spatial-domain channel with 16 receive antennas and 64 transmit antennas, flattened in MATLAB column-major order. The channels have unit average entry power.

## Run

### CDL-A-scarce setting (Fig. 5(a))

```bash
python vb_estimation.py
```

This uses the CDL-A-scarce expert library and the supplied CDL-A test set. You can also specify both inputs explicitly.

```bash
python vb_estimation.py --expert_library CDL_A_1K CDL_B_10K CDL_C_10K CDL_D_10K --test_path ./sample_data/CDL-A_Nt64_Nr16_ULA0.50_seed999_test.mat
```

### CDL-D-scarce setting (Fig. 5(d))

Switch both the expert library and the test file to evaluate the CDL-D setting.

```bash
python vb_estimation.py --expert_library CDL_A_10K CDL_B_10K CDL_C_10K CDL_D_1K --test_path ./sample_data/CDL-D_Nt64_Nr16_ULA0.50_seed999_test.mat
```

### Command-line options

Use `--device cuda:0` to select a GPU, or `--device cpu` for CPU execution. Use `--expert_root` when the expert directories are stored outside `./results`.

```bash
python vb_estimation.py --help
```

| Argument | Default | Description |
| --- | --- | --- |
| `--device`, `-d` | `cuda` when available, otherwise `cpu` | Inference device |
| `--batch_size`, `-b` | `100` | Number of test channels processed together |
| `--expert_library` | `CDL_A_1K CDL_B_10K CDL_C_10K CDL_D_10K` | Expert directory names under `--expert_root` |
| `--expert_root` | `./results` | Parent directory of the expert library |
| `--test_path` | Supplied CDL-A test MAT file | Test-channel file containing `h_test` |

At each SNR, the script prints the normalized mean squared error (NMSE) in dB and the average responsibility (`rho`) of each expert. A higher responsibility means the estimator assigned more weight to that expert. To save the console output, redirect it to a file.

```bash
python vb_estimation.py --device cuda:0 > cdl_a_results.txt
```

### Experiment settings

The demo uses 64 transmit antennas, 16 receive antennas, and 32 unit-power QPSK pilots (pilot density 0.5). It evaluates 100 channels at each of nine SNRs from **−10 to 30 dB** in 5 dB steps, matching the SNR range in Fig. 5.

Each expert uses 100 diffusion steps. The VB loop runs for 2 to 15 iterations and stops when the mean absolute change in expert responsibilities falls below `1e-2`.

Following the **DM T100-Enhanced** strategy in [*Generative Diffusion Models for High Dimensional Channel Estimation*](https://arxiv.org/pdf/2408.10501#page=8), we refine the channel estimate through multiple guided updates at each timestep in the final stage of reverse diffusion. To ensure a fair comparison, we used the same enhanced sampling strategy to obtain the results reported for both Standard DM and DM-VB in our paper.

Keep the default batch size of 100 when comparing runs. The estimator updates a shared Dirichlet distribution within each batch, so changing the batch size may affect the estimates. NumPy uses seed 777 for pilots and observation noise. PyTorch sampling is unseeded by default, so results can vary across runs.

## Tune inference hyperparameters

**The demo defaults are general-purpose starting points and may be suboptimal for your setup.** You can adjust the gradient scale `s` and the data consistency weight `lambda_data` directly in [`vb_estimation.py`](vb_estimation.py).

For best performance, [generate an independent validation set](#generate-data-and-train-experts) that reflects your channel profiles, SNRs, and pilot density. Tune the hyperparameters on that set before evaluating on the supplied test data.

### Likelihood gradient scale (`s`)

In `main()`, `s` controls how strongly the received pilots guide each posterior sampling step. The demo uses `s = 1.5` at −10 dB and `s = 4.0` at all other SNRs from −5 to 30 dB.

To follow the grid search in Section V-B of our paper, sweep `s` from 1.0 to 10.0 in steps of 0.5. Select the value that minimizes validation NMSE at the SNRs of interest.

### Prior and data consistency weights

Equation (35) gives the diffusion prior and data consistency terms equal coefficients (1:1). In practice, their numerical scales can differ. Tuning their relative weights in `VB_Estimator.update_z()` can improve expert selection accuracy. Increasing `lambda_data` favors experts whose channel estimates better predict the received pilots.

## Generate data and train experts

### Channel generation

The repository includes only the two test sets. To [tune inference hyperparameters](#tune-inference-hyperparameters), generate an independent validation set. To train experts from scratch, generate both training and validation sets.

The CDL data-generation workflow is based on the MATLAB code in [utcsilab/score-based-channels](https://github.com/utcsilab/score-based-channels), accompanying *MIMO Channel Estimation Using Score-Based Generative Models*. Start with its [`matlab/generate_data.m`](https://github.com/utcsilab/score-based-channels/blob/main/matlab/generate_data.m) and supporting functions. MATLAB with 5G Toolbox is required for the `nrCDLChannel` generator.

Use the channel-generation settings in Table I of our paper.

| Parameter | Value |
| --- | --- |
| Delay profiles | CDL-A, CDL-B, CDL-C, CDL-D |
| Transmit / receive antennas | 64 / 16 |
| Array geometry / spacing | ULA / half wavelength |
| Carrier frequency | 40 GHz |
| Sampling rate | 15.36 MHz |
| Delay spread | 30 ns |
| Maximum Doppler shift | 5 Hz |

Generate 10,000 training channels and 100 independent validation channels for each profile. Draw a 1,000-channel training subset for the data-scarce profile. Select the first subcarrier response and normalize the complex channels to unit average entry power.

### MAT-file format

The upstream generator exports `output_h`, whereas this repository reads flattened arrays named `h_train`, `h_val`, and `h_test`. Convert the generated channels to the format below and save using MATLAB `-v7`, which is supported by `scipy.io.loadmat`.

The following MATLAB example converts an `output_h` array of shape `[N, selected_sc, Nr, Nt]` into a training file.

```matlab
% Select the first subcarrier and restore [N, Nr, Nt].
H = reshape(output_h(:, 1, :, :), size(output_h, 1), 16, 64);
H = H ./ sqrt(mean(abs(H(:)).^2));
h_train = reshape(H, size(H, 1), []);
save('channels_train.mat', 'h_train', '-v7');
```

Export validation channels as `h_val` and test channels as `h_test`, with the same ordering. The expected array shapes are `[N_train, 1024]`, `[N_val, 1024]`, and `[N_test, 1024]`, respectively. The provided test files already follow this format.

### Expert training

1. Generate the training and validation MAT files for the desired profile.
2. Set `path_train`, `path_val`, `num_train_samples`, `num_val_samples`, and the dataset label `ch_type` in [`diff_cnn.py`](diff_cnn.py). The sample counts are recorded as metadata. The script loads every row, so select the actual training subset before saving `h_train`.
3. Train the expert from the repository root.

   ```bash
   python diff_cnn.py --device cuda:0
   ```

4. Use the timestamped directory name under `results/` as an entry in `--expert_library`, or copy its `sim_params.json` and `train_models/` into a new named expert directory.

The script trains a noise-predicting CNN diffusion model and selects the checkpoint with the lowest validation loss. Training uses a batch size of 128, Adam with a learning rate of `1e-4`, and a maximum of 400 epochs with early stopping. Compatible channel shapes and diffusion schedules are required across experts in the same library.

## Acknowledgments

- The `DMCE` implementation and supporting utilities are adapted from [benediktfesl/Diffusion_channel_est](https://github.com/benediktfesl/Diffusion_channel_est), accompanying **Diffusion-Based Generative Prior for Low-Complexity MIMO Channel Estimation** by Benedikt Fesl, Michael Baur, Florian Strasser, Michael Joham, and Wolfgang Utschick, *IEEE Wireless Communications Letters*, 2024. [Paper](https://arxiv.org/abs/2403.03545).
- CDL channel generation follows [utcsilab/score-based-channels](https://github.com/utcsilab/score-based-channels), accompanying **MIMO Channel Estimation Using Score-Based Generative Models** by Marius Arvinte and Jonathan I. Tamir, *IEEE Transactions on Wireless Communications*, 2023. [Paper](https://doi.org/10.1109/TWC.2022.3220784).

We thank the authors for making their implementations publicly available. Please also acknowledge these upstream works when using the corresponding components.

## Citation

If you find this code useful in your research, please cite our paper.

```bibtex
@ARTICLE{11770252,
  author={Zhuorui Jiang and Jun Fang and Boyu Ning and Hongbin Li and Ying-Chang Liang},
  journal={IEEE Journal of Selected Topics in Signal Processing}, 
  title={Mixture-of-Experts Diffusion Models for Adaptive Massive {MIMO} Channel Estimation Via Variational Bayesian Inference}, 
  year={2026},
  pages={1--17},
  doi={10.1109/JSTSP.2026.3749773}}
```
