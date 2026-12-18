import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage, signal


@torch.jit.script
def lfilter_tdf2_jit(b: torch.Tensor, a: torch.Tensor, x: torch.Tensor, zi: torch.Tensor) -> torch.Tensor:
	"""
	Applies IIR filter using Transposed Direct Form II.
	
	Args:
		b: Feedforward coefficients (Order + 1)
		a: Feedback coefficients (Order + 1)
		x: Input signal (Batch, Nodes, Time)
		zi: Initial state (Batch, Nodes, Order)
	
	Returns:
		y: Filtered signal
	"""
	B_batch, N_nodes, T = x.shape
	order = len(b) - 1
	
	# Initialize output
	y = torch.zeros_like(x)
	# Initialize state vector 'w'
	w = zi.clone()
	# Coefficients for the loop
	b0 = b[0]
	
	for t in range(T):
		xt = x[:, :, t]
		# Output equation
		yt = b0 * xt + w[:, :, 0]
		y[:, :, t] = yt
		# Compute common terms
		for i in range(order - 1):
			w[:, :, i] = b[i+1] * xt - a[i+1] * yt + w[:, :, i+1]
		# Last state element
		w[:, :, order-1] = b[order] * xt - a[order] * yt
		
	return y

class DifferentiableBoldFilter(nn.Module):
	def __init__(self, f_range, tr, k, n_transient, filter_bandpass: bool = True, apply_zscore: bool = True):
		super().__init__()
		self.tr = tr
		self.k = k
		self.f_range = f_range
		self.n_transient = n_transient
		self.filter_bandpass = filter_bandpass
		self.apply_zscore = apply_zscore

		# Design filter coefficients
		fnq = 1.0 / (2.0 * tr)
		wn = [f_range[0] / fnq, f_range[1] / fnq]
		b_np, a_np = signal.butter(k, wn, btype='band', analog=False)
		
		# Compute initial condition scaling factors (zi_coeffs)
		zi_np = signal.lfilter_zi(b_np, a_np)
		
		# Register buffers
		device = 'cuda' if torch.cuda.is_available() else 'cpu'
		self.register_buffer('b', torch.tensor(b_np, dtype=torch.float32, device=device))
		self.register_buffer('a', torch.tensor(a_np, dtype=torch.float32, device=device))
		self.register_buffer('zi_coeffs', torch.tensor(zi_np, dtype=torch.float32, device=device))
		
		# Calculate padding length (Scipy default)
		self.padlen = 3 * (max(len(b_np), len(a_np)) - 1)

		# Cache container for detrending matrix
		self.X_pinv = None 		

	def odd_pad(self, x):
		"""
		Implements odd extension padding (Gustafsson's method).
		x: (Batch, Nodes, Time)
		"""
		# Left pad: 2*x[0] - x[padlen...1] (reversed)
		left_slope = x[:, :, 1:self.padlen+1].flip(dims=[2])
		pad_left = 2 * x[:, :, 0].unsqueeze(2) - left_slope
		
		# Right pad: 2*x[-1] - x[-2...-padlen-1] (reversed)
		right_slope = x[:, :, -self.padlen-1:-1].flip(dims=[2])
		pad_right = 2 * x[:, :, -1].unsqueeze(2) - right_slope
		
		return torch.cat([pad_left, x, pad_right], dim=2)

	def apply_filtfilt(self, x):
		"""
		Replicates scipy.signal.filtfilt logic:
		1. Odd pad
		2. Forward filter (with zi initialization)
		3. Backward filter (with zi initialization)
		"""
		# Odd padding
		x_padded = self.odd_pad(x)
		
		# Forward pass
		x0 = x_padded[:, :, 0]
		zi_fwd = self.zi_coeffs.view(1, 1, -1) * x0.unsqueeze(2)
		x_fwd = lfilter_tdf2_jit(self.b, self.a, x_padded, zi_fwd)
		
		# Backward pass
		# Flip signal
		x_rev = torch.flip(x_fwd, dims=[2])
		# Calculate initial state for backward pass
		x0_rev = x_rev[:, :, 0]
		zi_rev = self.zi_coeffs.view(1, 1, -1) * x0_rev.unsqueeze(2)
		# Apply backward filter
		x_back = lfilter_tdf2_jit(self.b, self.a, x_rev, zi_rev)
		# Flip back
		x_final_padded = torch.flip(x_back, dims=[2])
		
		# Remove padding
		x_final = x_final_padded[:, :, self.padlen:-self.padlen]
		
		return x_final

	def detrend(self, x):
		"""Linear detrending."""
		B, N, T = x.shape
		device = x.device
		t_range = torch.arange(T, device=device, dtype=torch.float32)
		if self.X_pinv is None or self.X_pinv.shape[1] != T:
			X = torch.stack([torch.ones_like(t_range), t_range], dim=1) 
			self.X_pinv = torch.linalg.pinv(X).T
		y_flat = x.view(-1, T) 
		betas = torch.matmul(y_flat, self.X_pinv) 
		trend = torch.matmul(betas, X.T)
		trend = trend.view(B, N, T)
		return x - trend

	def forward(self, bold_signal):
		# 1. Transient removal
		x = bold_signal[:, :, self.n_transient:]
		
		if self.filter_bandpass:
			# 2a. Detrend
			x = self.detrend(x)
			
			# 2b. Remove strong artifacts (clipping)
			stds = torch.std(x, dim=2, keepdim=True, unbiased=False)
			limit = 3.0 * stds
			x = torch.clamp(x, min=-limit, max=limit)
				
			# 2c. Bandpass (FiltFilt with odd padding & zi)
			x = self.apply_filtfilt(x)
		
		# 3. Z-score scaling
		if self.apply_zscore:
			mean = x.mean(dim=2, keepdim=True)
			x_centered = x - mean
			std = torch.std(x_centered, dim=2, keepdim=True, unbiased=True)
			epsilon = torch.tensor(1e-8, device=x.device)
			std = torch.where(std < epsilon, torch.ones_like(std), std)
			x = x_centered / std
		
		return x




def get_peak_frequencies(
	time_series: np.ndarray, 
	tr: float, 
	average: bool = True,
	smoothing_hz: float = 0.005,
	return_angular: bool = True
) -> np.ndarray:
	"""
	Calculates the peak frequency for each node from time series data.

	This function computes the power spectral density (PSD) for a batch of time
	series data, optionally averages the PSDs, smooths them, and then finds the
	frequency with the maximum power for each node.

	Args:
		time_series (np.ndarray): Input data in shape (subjects, nodes, time).
		tr (float): Repetition time of the signal in seconds.
		average (bool, optional): If True, average PSDs across subjects before
			finding the peak. Defaults to True.
		smoothing_hz (float, optional): Std dev (in Hz) of the Gaussian kernel
			for smoothing the spectrum. Defaults to 0.005.
		return_angular (bool, optional): If True, returns the peak frequency in
			angular units (rad/s). If False, returns Hz. Defaults to True.

	Returns:
		np.ndarray: A (n_nodes,) or (n_subjects, n_nodes) array containing the
					peak frequency for each node in the specified units.
	"""
	# Ensure the input array has 3 dimensions (subjects, nodes, time)
	if time_series.ndim != 3:
		raise ValueError(f"Expected a 3D array of shape (subjects, nodes, time), "
						 f"but got shape {time_series.shape}")
	# Sampling frequency
	fs = 1 / tr
	# Compute PSD using Welch's method (averages the FFT over overlapping segments of the signal to reduce noise)
	# psd has shape (n_subjects, n_nodes, n_frequency_bins)
	freqs, psd = signal.welch(
		time_series,
		fs=fs,
		nperseg=time_series.shape[-1],
		# nfft=1024,
		axis=-1 
	)
	# Optionally average PSDs across all subjects
	if average:
		psd = np.mean(psd, axis=0)
	# Convert smoothing width from Hz into units of frequency bins
	smoothing_bins = smoothing_hz / (freqs[1] - freqs[0])
	# Apply 1D Gaussian filter to smooth each node's spectrum
	smoothed_psd = ndimage.gaussian_filter1d(psd, sigma=smoothing_bins, axis=-1)
	# Find peaks
	peak_indices = np.argmax(smoothed_psd, axis=-1)
	# Convert peaks to Hz
	peak_freqs = freqs[peak_indices]
	# Optionally convert frequencies and peaks to rad/s
	if return_angular:
		freqs = 2 * np.pi * freqs
		peak_freqs = 2 * np.pi * peak_freqs
	return freqs, smoothed_psd, peak_freqs