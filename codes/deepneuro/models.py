import torch
import torch.nn as nn


@torch.jit.script
def hopf_step_chunk(x, y, a, w, sc, g, 
					dt, sqrt_dt, sum_sc,
					noise_x_chunk, noise_y_chunk,
					n_steps_in_chunk: int):
	"""
	Runs the integration for a small chunk of time (1 TR).
	This function is JIT compiled for speed.
	"""
	for i in range(n_steps_in_chunk):
		# Coupling
		gx_dot = torch.bmm(sc, x.unsqueeze(2)).squeeze(2)
		gy_dot = torch.bmm(sc, y.unsqueeze(2)).squeeze(2)
		coupling_x = g * (gx_dot - sum_sc * x)
		coupling_y = g * (gy_dot - sum_sc * y)
		
		# Hopf equations
		r2 = x**2 + y**2
		dxdt = (a * x) - (w * y) - (x * r2) + coupling_x
		dydt = (a * y) + (w * x) - (y * r2) + coupling_y
		
		# Access pre-generated noise
		nx = noise_x_chunk[:, :, i]
		ny = noise_y_chunk[:, :, i]
		
		# Update variables
		x = x + (dxdt * dt) + (nx * sqrt_dt)
		y = y + (dydt * dt) + (ny * sqrt_dt)
		
		# Clamp for stability
		x = torch.clamp(x, -10.0, 10.0)
		y = torch.clamp(y, -10.0, 10.0)

	# Return the state at the end of this chunk
	return x, y

def hopf_chunk_wrapper(x, y, a, w, sc, g, 
					   dt, sqrt_dt, sum_sc,
					   noise_x_chunk, noise_y_chunk,
					   sampling_step):
	return hopf_step_chunk(x, y, a, w, sc, g, 
						  dt, sqrt_dt, sum_sc,
						  noise_x_chunk, noise_y_chunk,
						  sampling_step.item())

class DifferentiableHopfSimulator(nn.Module):
	def __init__(self, dt, tr, n_timesteps, sigmas):
		"""
		PyTorch implementation of the Hopf model (Stuart-Landau).
		
		Args:
			dt: Integration step (seconds)
			tr: Repetition time / Sampling period (seconds)
			n_timesteps: Number of time points to output
			sigmas: Noise standard deviations (sigma_x, sigma_y)
		"""
		super().__init__()
		self.dt = dt
		self.tr = tr
		self.n_timesteps = n_timesteps
		self.sigmas = sigmas
		
		# Calculate sampling logic
		self.sampling_step = int(tr / dt)
		self.total_steps = (n_timesteps - 1) * self.sampling_step + 1

	def forward(self, params):
		
		# Unpacking
		a, w, sc, g = params

		# Setup
		batch_size, n_nodes = a.shape
		device, dtype = a.device, a.dtype
		if g.dim() == 1:
			g = g.view(batch_size, 1) 
		dt_tensor = torch.tensor(self.dt, device=device, dtype=dtype)

		use_checkpointing = self.training and torch.is_grad_enabled()

		# Initialize state variables
		x = torch.full((batch_size, n_nodes), 0.1, device=device, dtype=dtype)
		y = torch.full((batch_size, n_nodes), 0.1, device=device, dtype=dtype)
		if use_checkpointing:
			x.requires_grad_(True)
			y.requires_grad_(True)

		# Generate noise
		noise_x = torch.randn(batch_size, n_nodes, self.total_steps, device=device, dtype=dtype) * self.sigmas[0]
		noise_y = torch.randn(batch_size, n_nodes, self.total_steps, device=device, dtype=dtype) * self.sigmas[1]

		# Init simulation 
		simulations = [x] 
		curr_step = 0
		sqrt_dt = torch.sqrt(dt_tensor)
		sum_sc = torch.sum(sc, dim=2)
		sampling_step_tensor = torch.tensor(self.sampling_step, device=device)

		# Simulate
		for i in range(self.n_timesteps - 1):
			
			chunk_noise_x = noise_x[:, :, curr_step : curr_step + self.sampling_step]
			chunk_noise_y = noise_y[:, :, curr_step : curr_step + self.sampling_step]
			
			if use_checkpointing:
				# Checkpointing for training (saves memory, allows backprop)
				x, y = torch.utils.checkpoint.checkpoint(
					hopf_chunk_wrapper,
					x, y, a, w, sc, g,
					dt_tensor, sqrt_dt, sum_sc,
					chunk_noise_x, chunk_noise_y,
					sampling_step_tensor,
					use_reentrant=True 
				)
			else:
				# Direct validation (faster)
				x, y = hopf_chunk_wrapper(
					x, y, a, w, sc, g,
					dt_tensor, sqrt_dt, sum_sc,
					chunk_noise_x, chunk_noise_y,
					sampling_step_tensor
				)
			
			simulations.append(x)
			curr_step += self.sampling_step

		return torch.stack(simulations, dim=2)