import os
import random
import stat
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from .filters import DifferentiableBoldFilter
from .metrics import Correlation, KSDistance, WassersteinDistance
from .models import DifferentiableHopfSimulator
from .observables import DifferentiableFC, DifferentiablePhFCD


def batch_processing(
		data: np.ndarray | torch.Tensor | tuple, 
		fn: Callable, 
		bs: int = 200, 
		use_tqdm=True, 
		flatten_leading: int = 1,
		**kwargs: Any) -> np.ndarray | torch.Tensor:
	"""
	Processes a large dataset in smaller, manageable batches on the GPU.
	This function serves as a generic wrapper to apply a processing function
	to a large NumPy array or PyTorch Tensor (or tuple of either) chunk by chunk.
	It's designed to prevent memory errors that can occur when trying to process
	an entire dataset at once.

	Processing is always performed on the GPU. The return type matches the input
	type: NumPy arrays are returned as NumPy arrays, and PyTorch Tensors are
	returned as CPU Tensors.

	Args:
		data (np.ndarray | torch.Tensor | tuple): The large dataset to process.
			Can be a single array/tensor or a tuple of arrays/tensors of the same type.
		fn (Callable): The function to apply to each batch. Must accept a GPU
			torch.Tensor (or tuple of them) as its first argument, and can accept
			other keyword arguments.
		bs (int, optional): The number of samples in each batch. Defaults to 200.
		use_tqdm (bool, optional): Whether to display a progress bar. Defaults to True.
		flatten_leading (int): Number of leading dimensions to iterate over
			as a flat index, without materializing a reshape. Defaults to 1.
		**kwargs (Any): Arbitrary keyword arguments passed directly to `fn` on each call.

	Returns:
		np.ndarray | torch.Tensor: The concatenated results from all processed batches,
			on the CPU. Returns a NumPy array if the input was NumPy, or a CPU
			PyTorch Tensor if the input was a PyTorch Tensor.
	"""
	# Determine input type from the first element of a tuple, or data itself
	sample = data[0] if isinstance(data, tuple) else data
	input_is_numpy = isinstance(sample, np.ndarray)

	def to_gpu(x):
		"""
		Moves a NumPy array or PyTorch Tensor to the GPU. 
		"""
		if isinstance(x, np.ndarray):
			return torch.as_tensor(x, dtype=torch.float32, device='cuda').contiguous()
		elif isinstance(x, torch.Tensor):
			return x.contiguous().cuda()
		return x

	def lazy_slice(d, flat_start, flat_end):
		"""
		Extracts rows [flat_start, flat_end) from the flattened leading dims
		of d without calling reshape() on the full tensor.
		"""
		leading = d.shape[:flatten_leading]
		if isinstance(d, np.ndarray):
			indices = np.arange(flat_start, flat_end, dtype=np.int64)
			coords = np.unravel_index(indices, leading)
			return d[coords]
		else:
			indices = torch.arange(flat_start, flat_end, device=d.device, dtype=torch.long)
			coords = torch.unravel_index(indices, leading)
			return d[coords]

	def leading_size(d):
		"""
		Calculates the total number of samples in the leading dimensions that are being iterated over as a flat index.
		"""
		return d.shape[:flatten_leading].numel() if isinstance(d, torch.Tensor) else \
			   int(np.prod(d.shape[:flatten_leading]))

	# Calculate total number of samples S
	S = leading_size(data[0] if isinstance(data, tuple) else data)
	leading_shape = (data[0] if isinstance(data, tuple) else data).shape[:flatten_leading]

	# Set up progress bar description based on the function name, handling both regular functions and PyTorch modules
	desc = f'Applying {fn.__name__ if hasattr(fn, "__name__") else (fn._get_name() if hasattr(fn, "_get_name") else "function")}'
	loop = tqdm(range(0, S, bs), desc=desc) if use_tqdm else range(0, S, bs)

	output = None
	for i in loop:
		end = min(i + bs, S)
		# Extract the current batch for each input and move to GPU
		if isinstance(data, tuple):
			batch = tuple(to_gpu(lazy_slice(d, i, end)) for d in data)
		else:
			batch = to_gpu(lazy_slice(data, i, end))
		# Apply the function to the batch and move the result back to CPU
		processed_batch = fn(batch, **kwargs).detach().cpu()
		# Initialize output
		if output is None:
			output = torch.empty(S, *processed_batch.shape[1:], dtype=processed_batch.dtype)
		# Store output
		output[i:end] = processed_batch

	# Reshape output to have the original leading dimensions
	output = output.reshape(*leading_shape, *output.shape[1:])

	# Return as NumPy if input was NumPy, otherwise return as CPU Tensor
	if input_is_numpy:
		return output.numpy()
	
	return output

def remove_readonly(func, path, _):
	""" Clear the readonly bit of a file/folder, used to remove files/folders with shutil. """
	os.chmod(path, stat.S_IWRITE)
	func(path)

def upper_to_matrix(vector, diag_val=1.0):
	"""
	Converts a vector (or batch of vectors) representing the upper triangle 
	of a matrix into a full, symmetric matrix.

	Args:
		vector (np.ndarray): A 1D array of shape (L,) or a 2D array of 
							 shape (S, L), where L is the number of upper 
							 triangular elements.
		diag_val (float, optional): The value to place on the diagonal. 
									Defaults to 1.0.

	Returns:
		np.ndarray: The reconstructed symmetric matrix. Shape (N, N) if input 
					was 1D, or (S, N, N) if input was 2D.
	"""
	# 1. Handle input shape and calculate matrix dimension N
	if vector.ndim == 1:
		vector = vector[np.newaxis, :]
	
	S, L = vector.shape
	# Formula for N: L = N * (N - 1) / 2  =>  N^2 - N - 2L = 0
	N = (1 + np.sqrt(1 + 8 * L)) / 2
	if N != int(N):
		raise ValueError("Input vector length L is not compatible with a square matrix.")
	N = int(N)

	# 2. Create output matrix and get indices for the upper triangle
	matrix = np.zeros((S, N, N), dtype=vector.dtype)
	i_upper = np.triu_indices(N, k=1)

	# 3. Vectorized assignment to the upper and lower triangles
	matrix[:, i_upper[0], i_upper[1]] = vector
	matrix += matrix.transpose((0, 2, 1)) # Symmetrize by transposing the last two axes

	# 4. Vectorized assignment to the diagonal
	matrix[:, np.arange(N), np.arange(N)] = diag_val
	
	# 5. Return with original dimension
	return matrix.squeeze(0) if S == 1 else matrix

def set_all_seeds(seed):
	random.seed(seed)
	os.environ['PYTHONHASHSEED'] = str(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False

def p_to_stars(p):
	if p < 0.0001:
		return '****'
	elif p < 0.001:
		return '***'
	elif p < 0.01:
		return '**'
	elif p < 0.05:
		return '*'
	else:
		return 'ns'

def simulate(simulation_a, simulation_g, simulation_omega, simulation_sc, 
 		   	data_config,  n_simulations, n_timesteps,
			use_tqdm=True):
	
	filter = DifferentiableBoldFilter(
		n_transient=data_config.N_TRANSIENT,
		filter_bandpass=True,
		apply_zscore=True,
		f_range=data_config.F_RANGE, tr=data_config.TR, k=data_config.K
	)
	fc_calculator = DifferentiableFC(n_nodes=data_config.N_NODES)
	simulator = DifferentiableHopfSimulator(
		n_timesteps=data_config.N_TRANSIENT + n_timesteps,
		tr=data_config.TR, 
		dt=data_config.DT,
		sigmas=np.array(data_config.SIGMAS)
	)
	phfcd_calculator = DifferentiablePhFCD(n_nodes=data_config.N_NODES, n_timesteps=n_timesteps)

	n_flatten = len(simulation_a.shape)
	accum_dim = n_flatten - 1
	batch_shape = simulation_a.shape[:-1]
	sim_prefix = (*batch_shape, n_simulations)

	params = (
		torch.as_tensor(simulation_a).unsqueeze(-2).expand(*sim_prefix, -1),
		simulation_omega.expand(*sim_prefix, *simulation_omega.shape),
		simulation_sc.expand(*sim_prefix, *simulation_sc.shape),
		torch.as_tensor(simulation_g)[:, None, None].expand(*sim_prefix, 1),
	)

	with torch.no_grad():
		simulated_bold = batch_processing(
			params,
			simulator,
			flatten_leading=n_flatten,
			bs=1024,
			use_tqdm=use_tqdm
		)
		simulated_bold = batch_processing(
			simulated_bold,
			filter,
			flatten_leading=n_flatten,
			bs=1024,
			use_tqdm=use_tqdm
		)
		simulated_fc = batch_processing(
			simulated_bold,
			fc_calculator,
			flatten_leading=n_flatten,
			bs=1024,
			use_tqdm=use_tqdm
		)
		torch.cuda.empty_cache()
		simulated_fc = torch.tanh(torch.mean(torch.atanh(torch.clamp(simulated_fc, min=-0.9999, max=0.9999)), dim=accum_dim))

		simulated_phfcd = batch_processing(
			simulated_bold,
			phfcd_calculator,
			flatten_leading=n_flatten,
			bs=128,
			use_tqdm=use_tqdm
		)
		torch.cuda.empty_cache()
		simulated_phfcd = simulated_phfcd.flatten(start_dim=accum_dim)

	return simulated_fc, simulated_phfcd

def score(simulated_fc, simulated_phfcd, 
		  target_fc, target_phfcd, 
		  calculate_ks=False,
		  use_tqdm=True):

	n_flatten = len(simulated_fc.shape)

	with torch.no_grad():
		fc_correlation = batch_processing(
			(simulated_fc, 
			target_fc),
			Correlation(), 
			flatten_leading=n_flatten-1,
			bs=1024, 
			use_tqdm=use_tqdm
		)
		torch.cuda.empty_cache()

		phfcd_ks = batch_processing(
			(simulated_phfcd, 
			target_phfcd),
			KSDistance(), 
			flatten_leading=n_flatten-1,
			bs=2, 
			use_tqdm=use_tqdm
		) if calculate_ks else None
		torch.cuda.empty_cache()	

		phfcd_wasserstein = batch_processing(
			(simulated_phfcd, 
			target_phfcd),
			WassersteinDistance(), 
			flatten_leading=n_flatten-1,
			bs=4, 
			use_tqdm=use_tqdm
		)
		torch.cuda.empty_cache()

		loss = (1-fc_correlation) + phfcd_wasserstein

	return fc_correlation.squeeze(), phfcd_ks.squeeze() if calculate_ks else None, phfcd_wasserstein.squeeze(), loss.squeeze()