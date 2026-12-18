import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableFC(torch.nn.Module):
	def __init__(self, n_nodes):
		super().__init__()
		self.n_nodes = n_nodes
		device = 'cuda' if torch.cuda.is_available() else 'cpu'
		# Pre-calculate Indices for final FC (upper triangular)
		self.register_buffer('triu_indices', torch.triu_indices(n_nodes, n_nodes, offset=1, device=device))

	def forward(self, x):
		# 1. Center
		mean = x.mean(dim=2, keepdim=True)
		x_centered = x - mean
		
		# 2. Compute covariance
		cov = torch.bmm(x_centered, x_centered.transpose(1, 2))
		
		# 3. Compute stds
		variances = torch.diagonal(cov, dim1=1, dim2=2)
		std = torch.sqrt(variances).unsqueeze(2)
		std_matrix = torch.bmm(std, std.transpose(1, 2))
		
		# 4. Pearson correlation
		fc = cov / (std_matrix + 1e-6)
		
	   	# 5. Extract upper triangular values
		row_idx, col_idx = self.triu_indices
		fc_values = fc[:, row_idx, col_idx]
		
		return fc_values

	
class DifferentiablePhFCD(nn.Module):
	def __init__(self, n_nodes, n_timesteps, discard_offset=10):
		super().__init__()
		self.n_nodes = n_nodes
		self.discard_offset = discard_offset
		device = 'cuda' if torch.cuda.is_available() else 'cpu'
		
		# 1. Pre-calculate Indices for PIM (upper triangular)
		self.register_buffer('triu_indices_pim', torch.triu_indices(n_nodes, n_nodes, offset=1, device=device))
		
		# 2. Pre-calculate Hilbert filter
		h = torch.zeros(n_timesteps, dtype=torch.float32, device=device)
		if n_timesteps % 2 == 0:
			h[0] = h[n_timesteps // 2] = 1.0
			h[1:n_timesteps // 2] = 2.0
		else:
			h[0] = 1.0
			h[1:(n_timesteps + 1) // 2] = 2.0
		self.register_buffer('h', h)
		
		# 3. Pre-calculate Indices for final phFCD (upper triangular)
		t_max = n_timesteps - 2 * discard_offset
		n_windows = t_max - 2
		self.register_buffer('triu_indices_phfcd', torch.triu_indices(n_windows, n_windows, offset=1, device=device))

	def differentiable_hilbert(self, x):
		"""
		Computes analytic signal using FFT method.
		x: (Batch, Nodes, Time)
		"""        
		# Center
		x_centered = x - x.mean(dim=-1, keepdim=True)
		# FFT
		Xf = torch.fft.fft(x_centered)
		# Apply step function in frequency domain
		H = self.h.view(1, 1, -1)
		Xf_analytic = Xf * H
		# Inverse FFT
		analytic_signal = torch.fft.ifft(Xf_analytic)
		# Extract phase
		return analytic_signal.angle()

	def _compute_pim(self, bold_signal):
		# 1. Hilbert transform 
		phases = self.differentiable_hilbert(bold_signal)
		
		# 2. Discard edges
		phases = phases[:, :, self.discard_offset : -self.discard_offset]
		
		# 3. Compute PIM: cosine of the absolute phase difference between all undirected pairs of nodes
		idx_i, idx_j = self.triu_indices_pim
		phi_i = phases[:, idx_i, :]
		phi_j = phases[:, idx_j, :]
		pim = torch.cos(torch.abs(phi_i - phi_j))

		return pim

	def _pim_to_fcd(self, pim):
		# 4. Light temporal smoothing over 3 timesteps (just for stability)
		w_sums = pim[:, :, :-2] + pim[:, :, 1:-1] + pim[:, :, 2:]

		# 5. Cosine similarity
		w_vecs = w_sums.transpose(1, 2)
		w_vecs = F.normalize(w_vecs, p=2, dim=2)
		fcd_matrix = torch.bmm(w_vecs, w_vecs.transpose(1, 2))

		# 6. Extract upper triangular values
		row_idx, col_idx = self.triu_indices_phfcd
		fcd_values = fcd_matrix[:, row_idx, col_idx]

		return fcd_values

	def forward(self, x, input_is_bold=True, return_pim=False):
		"""
		x: (Batch, Nodes, Time) if input_is_bold=True, or (Batch, n_pairs, T_trim) if input_is_bold=False  (i.e. already a PIM)
		"""
		if not input_is_bold:
			assert not return_pim, "x is already a PIM; return_pim has no effect."
			return self._pim_to_fcd(x)

		pim = self._compute_pim(x)
		return pim if return_pim else self._pim_to_fcd(pim)