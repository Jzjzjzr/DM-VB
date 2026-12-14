import torch
import numpy as np
import os
import argparse
from scipy.special import digamma
import scipy.io as sio

from torch.utils.data import TensorDataset, DataLoader

import DMCE
from DMCE import utils
from DMCE.utils import cmplx2real, real2cmplx

# torch.manual_seed(321)


class VB_Estimator():
    """Estimate MIMO channels with a variational mixture of diffusion priors."""

    def __init__(self, ch_models, y, P, s, snr_linear, alpha_0=1.0):
        """
        Initialize the variational Bayesian estimator.

        Parameters
        ----------
        ch_models : list
            Pretrained noise-prediction diffusion models with compatible channel
            shapes and diffusion schedules.
        y : Tensor [batch_size, Nr, Np] (Complex)
            Received pilot observations.
        P : Tensor [Nt, Np] (Complex)
            Pilot matrix shared by all samples in the batch.
        s : float
            Likelihood-gradient scale, held fixed during channel sampling.
        snr_linear : float
            Signal-to-noise ratio in linear units.
        alpha_0 : float
            Symmetric Dirichlet prior concentration for the model mixture.
        """
        self.ch_models = ch_models
        self.y = y
        self.P = P
        self.s = s  
        self.snr_linear = snr_linear
        self.K = len(ch_models)
        self.device = y.device
        self.batch_size = y.shape[0]

        # Per-sample model responsibilities: [batch_size, K], initially uniform.
        self.rho = torch.ones(self.batch_size, self.K, device=self.device) / self.K

        # The Dirichlet parameters [K] describe mixture proportions shared by the batch.
        self.alpha_0 = torch.full((self.K,), alpha_0, device=self.device)
        self.alpha = self.alpha_0.clone()

        # Initialize channels as Gaussian noise in [batch_size, 2, Nr, Nt] format.
        self.H_hat = torch.randn_like(self.ch_models[0].generate_new_samples(n_samples=self.batch_size))
        self.H_prev = self.H_hat.clone()

        # Per-model prior-score scales are calibrated in the first update_z call.
        self.weight_norm = None

    @torch.no_grad()
    def likelihood_elbo_approx(self, model_idx, t_step=20):
        """
        Compute an ELBO-inspired prior score for the current channel estimates.

        The score is a heuristic unweighted sum of negative denoising MSEs over
        selected timesteps, with one score returned per channel sample.
        """
        ch_model = self.ch_models[model_idx]
        mse_per = torch.zeros(self.batch_size, device=self.device)

        # Probe timesteps 1, 1 + t_step, ... below T, using fresh noise at each probe.
        time_steps = range(1, ch_model.num_timesteps, t_step)
        for t in time_steps:
            batched_t = torch.full((self.batch_size,), t, device=self.device)

            # Add noise using the model's forward diffusion process.
            noise = torch.randn_like(self.H_hat)
            x_t = ch_model.forward_sample(self.H_hat, batched_t, noise)

            # Predict the added noise and average its squared error within each sample.
            pred_noise = ch_model.model(x_t, batched_t)
            mse_loss = torch.mean((pred_noise - noise) ** 2, dim=list(range(1, pred_noise.ndim)))
            mse_per += mse_loss

        # Negation makes smaller denoising errors correspond to larger prior scores.
        return -mse_per

    @torch.no_grad()
    def compute_y_residual(self, H_est):
        """
        Compute the noise-scaled residual between observed and predicted pilots.
        Model: Y = H * P + N

        Parameters
        ----------
        H_est : Tensor [batch_size, 2, Nr, Nt] (Real)
            Channel estimates with separate real and imaginary channels.

        Returns
        -------
        residual : Tensor [batch_size]
            Squared observation error scaled by the complex noise variance and
            the number of real-valued observation components.
        """
        n_t = H_est.shape[3]
        # Match the data-generation variance for each real or imaginary noise component.
        # The total complex noise variance is E[|n|^2] = 2 * noise_var.
        noise_var = n_t / (2.0 * self.snr_linear)

        # Reconstruct complex channels H: [batch_size, Nr, Nt].
        H_cmplx = torch.complex(H_est[:, 0, :, :], H_est[:, 1, :, :])

        # Predict the received pilots using Y_hat = H @ P.
        # H: [b, Nr, Nt], P: [Nt, Np] -> Y_hat: [b, Nr, Np]
        Y_hat = H_cmplx @ self.P

        # Compute squared complex residual magnitudes for each pilot observation.
        diff_sq = torch.abs(self.y - Y_hat) ** 2  # [b, Nr, Np] (Real)

        # Sum over receive antennas and pilots, preserving the sample dimension.
        sse = torch.sum(diff_sq, dim=(1, 2))  # [batch]

        # Each complex observation contributes two real-valued components.
        M = self.y.shape[1] * self.y.shape[2] * 2

        # Normalize the noise-scaled squared error per real-valued component.
        residual = sse / (2.0 * noise_var) / M

        return residual

    @torch.no_grad()
    def compute_model_data_consistency(self, model_idx):
        """
        Score a model's predicted clean channels against the received pilots.

        Larger scores correspond to smaller normalized observation residuals.
        The fixed probe timestep below is used independently of t_step.
        """
        ch_model = self.ch_models[model_idx]
        batch_size = self.batch_size
        # Each diffusion model must support this timestep (num_timesteps > 50).
        t_probe = 50
        batched_t = torch.full((batch_size,), t_probe, device=self.device).long()

        noise = torch.randn_like(self.H_hat)
        x_t = ch_model.forward_sample(self.H_hat, batched_t, noise)

        pred_noise = ch_model.model(x_t, batched_t)
        # Recover a clean-channel prediction from a single noise-prediction pass.
        x_0_hat = ch_model.predict_x_0_from_noise(x_t, batched_t, pred_noise)

        data_consistency_score = - self.compute_y_residual(x_0_hat)

        return data_consistency_score

    def update_h(self):
        """
        Resample channels using the current model responsibilities and fixed s.
        """
        self.H_prev = self.H_hat.clone()
        # The first model supplies the sampler; all models contribute noise
        # predictions weighted by each sample's current responsibilities.
        self.H_hat = self.ch_models[0].posterior_sampling_estimation(
            y=self.y,
            P=self.P,
            snr=self.snr_linear,
            s=self.s,
            ch_models=self.ch_models,
            model_weights=self.rho
        )

    def update_z(self, current_iter=0):
        """
        Update per-sample model responsibilities from prior and observation scores.
        """
        # Keep separate prior and data scores for every sample-model pair.
        log_p_hk_prior = torch.zeros((self.batch_size, self.K,), device=self.device)
        log_p_hk_data = torch.zeros((self.batch_size, self.K,), device=self.device)

        for k in range(self.K):
            raw_prior_score = self.likelihood_elbo_approx(model_idx=k, t_step=20)
            if current_iter == 0 or self.weight_norm is None:
                log_p_hk_prior[:, k] = raw_prior_score
            else:
                # Reuse the initial per-model scale to normalize later prior scores.
                log_p_hk_prior[:, k] = raw_prior_score / self.weight_norm[k]

            log_p_hk_data[:, k] = self.compute_model_data_consistency(model_idx=k)

        # Empirical weights balance the prior and data consistency terms.
        lambda_prior = 1.0 if current_iter == 0 else 10.0
        lambda_data = 130.0

        if current_iter == 0:
            # Calibrate each model's scale from its initial batch-mean prior score.
            mean_log_p_hk = lambda_prior * torch.mean(log_p_hk_prior, dim=0)
            self.weight_norm = torch.abs(mean_log_p_hk.clone().detach())
            # Avoid division by zero when normalizing subsequent prior scores.
            self.weight_norm[self.weight_norm == 0] = 1e-8

        log_p_hk_total = lambda_prior * log_p_hk_prior + lambda_data * log_p_hk_data

        # E[log pi_k] = digamma(alpha_k) - digamma(sum_j alpha_j).
        # SciPy evaluates this Dirichlet expectation on the CPU.
        alpha_temp = self.alpha.cpu().numpy()
        sum_alpha_temp = torch.sum(self.alpha).cpu().numpy()
        digamma_term = digamma(alpha_temp) - digamma(sum_alpha_temp)
        prior_term = torch.from_numpy(digamma_term).to(self.device)

        log_rho = log_p_hk_total + prior_term
        # Normalize over models so each sample's responsibilities sum to one.
        self.rho = torch.nn.functional.softmax(log_rho, dim=1)

    def update_pi(self):
        """Update the shared Dirichlet parameters with soft model-assignment counts."""
        self.alpha = self.alpha_0 + torch.sum(self.rho, dim=0)

    def estimate(self, iter_max=15, delta_min=1e-2, iter_min=2):
        """
        Alternate channel sampling, model assignment, and mixture-prior updates.

        Return real-valued channel estimates [batch_size, 2, Nr, Nt] and model
        responsibilities [batch_size, K]. Convergence is measured by the mean
        absolute change in responsibilities after at least iter_min updates.
        """
        rho_old = self.rho.clone()
        for i in range(iter_max):
            # 1. Sample channels using the current model weights and fixed s.
            self.update_h()

            # 2. Update per-sample model responsibilities rho.
            self.update_z(current_iter=i)

            # 3. Update the Dirichlet posterior parameters for mixture proportions pi.
            self.update_pi()

            # print(f"Iteration {i + 1}/{iter_max}")

            if i >= iter_min - 1:
                delta_rho = torch.mean(torch.abs(self.rho - rho_old))
                if delta_rho < delta_min:
                    print(f"\nConvergence reached at iteration {i + 1}. "
                          f"Change in rho ({delta_rho:.2e}) is below the tolerance ({delta_min:.2e}).")
                    break
            rho_old = self.rho.clone()

        return self.H_hat, self.rho


def parse_args(argv=None):
    """Parse the expert library and test-channel inputs for VB estimation."""
    parser = argparse.ArgumentParser(
        description='Estimate MIMO channels with a library of pretrained diffusion experts.'
    )
    parser.add_argument('--device', '-d', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--batch_size', '-b', default=100, type=int)
    parser.add_argument(
        '--expert_library', nargs='+',
        default=['CDL_A_1K', 'CDL_B_10K', 'CDL_C_10K', 'CDL_D_10K'],
        help='Expert directory names under --expert_root, in the order used for rho columns.'
    )
    parser.add_argument(
        '--expert_root', default='./results', type=str,
        help='Directory containing each expert\'s sim_params.json and train_models directory.'
    )
    parser.add_argument(
        '--test_path',
        default='./sample_data/CDL-A_Nt64_Nr16_ULA0.50_seed999_test.mat', type=str,
        help='Path to the test-channel MAT file containing h_test.'
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    device = args.device
    batch_size = args.batch_size
    expert_library = args.expert_library

    # --- 1. System parameters ---
    n_dim = 16  # Nr: receive antennas
    n_dim2 = 64  # Nt: transmit antennas
    n_pilots = 32  # Np: pilot symbols
    num_test_samples = 1_00

    np.random.seed(777)
    expert_models = []

    print("--- Loading Expert Library ---")
    # Preserve library order so model predictions and reported rho labels stay aligned.
    for expert_name in expert_library:
        model_dir = os.path.join(args.expert_root, expert_name)
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"Expert directory '{model_dir}' does not exist.")

        sim_params = DMCE.utils.load_params(os.path.join(model_dir, 'sim_params.json'))
        # Rebuild each network and diffusion process from its saved training configuration.
        cnn_dict = sim_params['unet_dict']
        diffusion_model_dict = sim_params['diff_model_dict']
        cnn_dict['device'] = device
        cnn = DMCE.CNN(**cnn_dict)
        diffusion_model = DMCE.DiffusionModel(cnn, **diffusion_model_dict)

        model_path = os.path.join(model_dir, 'train_models')
        model_list = [f for f in os.listdir(model_path) if f.endswith('.pt')]
        # Checkpoint selection follows directory listing order.
        model_path = os.path.join(model_path, model_list[-1])
        model_params = torch.load(model_path, map_location=device)
        diffusion_model.load_state_dict(model_params['model'])
        diffusion_model.eval()
        expert_models.append(diffusion_model)
    print('All experts successfully loaded.')

    # --- 2. Load Test Channels and Build Pilots ---
    path_test = args.test_path
    print(f"Test channel data: {path_test}")
    data_test_mat = sio.loadmat(path_test)
    data_test = data_test_mat['h_test'][0:num_test_samples]


    # Restore spatial channels [N, Nr, Nt] using MATLAB's column-major layout.
    h_true_spatial = np.reshape(data_test, (-1, n_dim, n_dim2), 'F')

    # Build a unit-modulus QPSK pilot matrix P: [Nt, Np].
    P_real = np.random.choice([1, -1], size=(n_dim2, n_pilots))
    P_imag = np.random.choice([1, -1], size=(n_dim2, n_pilots))
    P = (P_real + 1j * P_imag) / np.sqrt(2)
    P_tensor = torch.from_numpy(P).cfloat().to(device)

    # --- 3. Run Estimation ---
    snr_db_range = np.arange(-10, 35, 5)
    results_nmse = {}
    results_rho = {}

    for snr_db in snr_db_range:
        print(f"--- Running Estimation for SNR = {snr_db} dB ---")

        snr_linear = 10 ** (snr_db / 10)
        # For unit-power channel entries, each received pilot has expected signal power Nt.
        # Split the total complex noise variance equally between real and imaginary parts.
        noise_var = n_dim2 / (2 * snr_linear)

        # Generate independent complex Gaussian noise: [N, Nr, Np].
        noise = (np.random.randn(num_test_samples, n_dim, n_pilots)
                 + 1j * np.random.randn(num_test_samples, n_dim, n_pilots)) * np.sqrt(noise_var)

        # Generate received pilot observations using Y = H @ P + noise.
        # (N, Nr, Nt) @ (Nt, Np) -> (N, Nr, Np)
        Y_spatial = h_true_spatial @ P + noise

        # Move complex pilot observations to the selected device.
        Y_tensor = torch.from_numpy(Y_spatial).cfloat().to(device)

        # Pair observations with reference channels in the model's real/imaginary format.
        h_true_spatial_real = cmplx2real(h_true_spatial)  # [N, 2, Nr, Nt]
        h_true_tensor = torch.from_numpy(h_true_spatial_real).float().to(device)

        test_dataset = TensorDataset(Y_tensor, h_true_tensor)
        test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

        batch_nmse_list = []
        batch_rho_list = []

        # Choose an empirical gradient scale and keep it fixed during each VB run.
        s = 1.5 if snr_db == -10 else 4.0

        for i, (y_batch, h_true_batch) in enumerate(test_loader):
            # Initialize an independent estimator and mixture prior for this batch.
            vb_estimator = VB_Estimator(expert_models, y_batch, P_tensor, s, snr_linear)

            # Alternate channel sampling and mixture-weight updates until convergence.
            h_hat_batch, rho_batch = vb_estimator.estimate(iter_max=15, delta_min=1 * 1e-2, iter_min=2)

            # Convert estimated and reference channels to complex arrays for NMSE evaluation.
            h_hat_cmplx = real2cmplx(h_hat_batch.cpu(), dim=1).numpy()  # [bs, Nr, Nt]
            h_true_cmplx = real2cmplx(h_true_batch.cpu(), dim=1).numpy()  # [bs, Nr, Nt]

            # Reshape to vectors per sample
            h_hat_vec = h_hat_cmplx.reshape(h_hat_cmplx.shape[0], -1)
            h_true_vec = h_true_cmplx.reshape(h_true_cmplx.shape[0], -1)

            # Normalize each sample's squared error by its channel energy, then average.
            numerator = np.sum(np.abs(h_hat_vec - h_true_vec) ** 2, axis=1)
            denominator = np.sum(np.abs(h_true_vec) ** 2, axis=1)
            nmse = np.mean(numerator / denominator)

            batch_nmse_list.append(nmse.item())
            batch_rho_list.append(torch.mean(rho_batch, dim=0))

        # Give each batch mean equal weight; convert the final linear NMSE to dB.
        avg_nmse = 10 * np.log10(np.mean(batch_nmse_list))
        avg_rho_tensor = torch.stack(batch_rho_list).mean(dim=0)

        results_nmse[snr_db] = avg_nmse
        results_rho[snr_db] = {
            expert_name: rho_val.item()
            for expert_name, rho_val in zip(expert_library, avg_rho_tensor)
        }

        print(f"--- Results for SNR = {snr_db} dB ---")
        print(f"  NMSE: {avg_nmse:.4f} dB")
        print("  Final estimated expert probabilities (rho):")
        for expert_name, rho_val in results_rho[snr_db].items():
            print(f"    {expert_name}: {rho_val:.4f}")


if __name__ == '__main__':
    main()
