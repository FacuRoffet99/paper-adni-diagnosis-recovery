import torch
import torch.nn as nn
import torch.nn.functional as F


class Correlation(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps  # To prevent division by zero for constant inputs

    def forward(self, x):
        """
        Computes the Pearson Correlation Coefficient.
        Args:
            x: Tuple (a, b), each of shape (N, M) or (M,)
        Returns:
            Correlation coefficient(s) between -1 and 1.
        """
        # Unpack inputs
        a, b = x

        # Standardize input dimensions
        if a.ndim == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("Inputs must be 1D or 2D tensors.") 
        if a.shape[0] != b.shape[0]:
            raise ValueError("The number of samples (rows) must be the same.")

        # 1. Center the data (Subtract the mean of each row)
        a_centered = a - a.mean(dim=-1, keepdim=True)
        b_centered = b - b.mean(dim=-1, keepdim=True)

        # 2. Compute the numerator: Covariance (dot product of centered vectors)
        numerator = (a_centered * b_centered).sum(dim=-1)

        # 3. Compute the denominator: Product of standard deviations
        a_norm = torch.linalg.norm(a_centered, dim=-1)
        b_norm = torch.linalg.norm(b_centered, dim=-1)
        denominator = a_norm * b_norm

        # 4. Correlation = numerator / (a_norm * b_norm)
        corr = numerator / (denominator + self.eps)

        return corr.squeeze() if corr.numel() > 1 else corr

class KSDistance(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Computes the KS distance between two tensors.
        Args:
            x: Tuple (a, b), each of shape (N, M) or (M,)
        """
        # Unpack inputs
        a, b = x

        # Standardize input dimensions
        if a.ndim == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("Inputs must be 1D or 2D tensors.") 
        if a.shape[0] != b.shape[0]:
            raise ValueError("The number of samples (rows) must be the same.")

        # 1. Sort the input distributions
        a_sorted, _ = torch.sort(a, dim=-1)
        b_sorted, _ = torch.sort(b, dim=-1)

        # 2. Combine and sort to get the evaluation points
        combined = torch.cat((a, b), dim=-1)
        combined_sorted, _ = torch.sort(combined, dim=-1)

        # 3. Calculate ECDFs (equivalent to finding the count of elements <= evaluation point)
        cdf1 = torch.searchsorted(a_sorted, combined_sorted, side='right').float() / a.shape[-1]
        cdf2 = torch.searchsorted(b_sorted, combined_sorted, side='right').float() / b.shape[-1]

        # 4. Compute the maximum absolute difference
        ks_stat = torch.max(torch.abs(cdf1 - cdf2), dim=-1)[0]

        # If original input was 1D, return a scalar, else return (N,)
        return ks_stat.squeeze() if ks_stat.numel() > 1 else ks_stat
    
class WassersteinDistance(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Computes the Wasserstein distance (Earth Mover's Distance) between two distributions.
        Args:
            a, b: Tensors of shape (N, M) or (M,). 
                 If (N, M), calculates the distance for each row N.
        """
        # Unpack inputs
        a, b = x

        # Standardize input dimensions
        if a.ndim == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("Inputs must be 1D or 2D tensors.") 

        # 1. Sort the input distributions
        a_sorted, _ = torch.sort(a, dim=-1)
        b_sorted, _ = torch.sort(b, dim=-1)

        # 2. Handle mismatched sizes via linear interpolation (quantile matching)
        M_a = a_sorted.shape[-1]
        M_b = b_sorted.shape[-1]
        if M_a != M_b:
            if M_a < M_b:
                a_sorted = F.interpolate(a_sorted.unsqueeze(1), size=M_b, mode='linear', align_corners=True).squeeze(1)
            else:
                b_sorted = F.interpolate(b_sorted.unsqueeze(1), size=M_a, mode='linear', align_corners=True).squeeze(1)

        # 3. Compute the Wasserstein distance as the mean absolute difference between sorted values
        wasserstein_distance = torch.mean(torch.abs(a_sorted - b_sorted), dim=-1)

        # If original input was 1D, return a scalar, else return (N,)
        return wasserstein_distance.squeeze() if wasserstein_distance.numel() > 1 else wasserstein_distance
    
class DiagonalDistance(nn.Module):
    def __init__(self, n_timesteps, k_max=None):
        """
        Args:
            n_timesteps: number of timepoints.
            k_max: Maximum lag to consider. Defaults to n_timesteps-1.
        """
        super().__init__()
        self.n_timesteps = n_timesteps
        self.k_max = k_max if k_max is not None else self.n_timesteps - 1

        # Precompute flat upper-triangle indices for each diagonal k
        # flat index of (i, j), j > i: i*n_timesteps - i*(i+1)//2 + (j - i - 1)
        diag_indices = []
        for k in range(1, self.k_max + 1):
            i = torch.arange(self.n_timesteps - k)
            j = i + k
            flat = i * self.n_timesteps - i * (i + 1) // 2 + (j - i - 1)
            diag_indices.append(flat)

        # Pad to equal length so we can stack into a single (k_max, n_timesteps-1) tensor
        # Shorter diagonals (large k) are padded with -1 as sentinel
        max_len = self.n_timesteps - 1
        padded = torch.full((self.k_max, max_len), -1, dtype=torch.long)
        self.diag_lengths = []
        for k, idx in enumerate(diag_indices):
            padded[k, :len(idx)] = idx
            self.diag_lengths.append(len(idx))

        self.register_buffer('diag_idx', padded)                              # (k_max, n_timesteps-1)
        self.register_buffer('diag_len', torch.tensor(self.diag_lengths))     # (k_max,)

    def _autocorr_profile(self, x):
        """
        Args:
            x: (N, M) upper-triangle FCD values
        Returns:
            (N, k_max) autocorrelation profile
        """
        N = x.shape[0]
        profile = torch.zeros(N, self.k_max, dtype=x.dtype, device=x.device)
        for k in range(self.k_max):
            idx = self.diag_idx[k]                  # (n_timesteps-1,) with possible -1 padding
            length = self.diag_len[k]
            valid_idx = idx[:length]                 # strip padding
            profile[:, k] = x[:, valid_idx].mean(dim=-1)
        return profile

    def forward(self, x):
        """
        Computes the L2 distance between autocorrelation profiles.

        Args:
            x: Tuple (a, b), each of shape (N, M) or (M,)
        Returns:
            Scalar or (N,) L2 distance between autocorrelation profiles
        """
   
        a, b = x

        if a.ndim == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)

        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("Inputs must be 1D or 2D tensors.")

        if a.shape[0] != b.shape[0]:
            raise ValueError("The number of samples (rows) must be the same.")

        autocorr_a = self._autocorr_profile(a)   # (N, k_max)
        autocorr_b = self._autocorr_profile(b)   # (N, k_max)

        distances = torch.sqrt(((autocorr_a - autocorr_b) ** 2).sum(dim=-1))

        return distances.squeeze() if distances.numel() > 1 else distances