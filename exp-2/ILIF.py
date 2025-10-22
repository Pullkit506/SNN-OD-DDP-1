import torch
import torch.nn as nn
from typing import Optional, Callable

# You'll need to import these from spikingjelly
# from spikingjelly.clock_driven import base, surrogate

class ILIFNode(nn.Module):
    """
    Integer Leaky Integrate-and-Fire (I-LIF) Neuron
    
    During training: outputs integer spikes ∈ [0, D]
    During inference: outputs binary spikes (0 or 1)
    
    Equations:
    - Membrane update: U[t] = H[t-1] + X[t]
    - Spike generation: S[t] = Clip(round(U[t]), 0, D)
    - Reset: H[t] = ε(U[t] - S[t])
    - Inference conversion: sum over D virtual timesteps
    """
    
    def __init__(
        self,
        tau: float = 2.0,
        decay: float = 0.25,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.,
        d_max: int = 2,
        train_mode: bool = True,
        surrogate_function: Optional[Callable] = None,
        detach_reset: bool = False,
        step_mode: str = 's',
        backend: str = 'torch',
        store_v_seq: bool = False
    ):
        """
        :param tau: membrane time constant (τ)
        :param decay: leak constant (ε) - applied after reset
        :param v_threshold: firing threshold
        :param v_reset: reset voltage (if None, uses soft reset)
        :param d_max: maximum integer spike value (D)
        :param train_mode: if True, output integer spikes; if False, binary spikes
        :param surrogate_function: surrogate gradient function for backprop
        :param detach_reset: whether to detach reset computation graph
        :param step_mode: 's' (single-step) or 'm' (multi-step)
        :param backend: 'torch' or 'cupy'
        :param store_v_seq: whether to store voltage sequence in multi-step mode
        """
        super().__init__()
        
        assert isinstance(tau, float) and tau > 1.
        assert isinstance(decay, float) and 0. < decay <= 1.
        assert isinstance(d_max, int) and d_max >= 1
        
        self.tau = tau
        self.decay = decay  # ε in the equations
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.d_max = d_max
        self.train_mode = train_mode
        self.detach_reset = detach_reset
        self.step_mode = step_mode
        self.backend = backend
        self.store_v_seq = store_v_seq
        
        # Surrogate function for gradient
        if surrogate_function is None:
            # Default surrogate
            from spikingjelly.clock_driven import surrogate
            self.surrogate_function = surrogate.Sigmoid()
        else:
            self.surrogate_function = surrogate_function
        
        # State variables
        self.register_buffer('v', torch.tensor(0. if v_reset is None else v_reset))
        if store_v_seq:
            self.v_seq = None
    
    def extra_repr(self):
        return (f'tau={self.tau}, decay={self.decay}, v_threshold={self.v_threshold}, '
                f'v_reset={self.v_reset}, d_max={self.d_max}, train_mode={self.train_mode}, '
                f'step_mode={self.step_mode}, backend={self.backend}')
    
    def v_float_to_tensor(self, x: torch.Tensor):
        """Convert scalar v to tensor matching input shape"""
        if isinstance(self.v, float):
            v_init = self.v
            self.v = torch.full_like(x.data, v_init)
    
    def neuronal_charge(self, x: torch.Tensor):
        """
        Membrane update: U[t] = H[t-1] + X[t]
        Note: In the equations, H[t-1] already has decay applied from previous reset
        """
        self.v = self.v + x
    
    def neuronal_fire(self):
        """
        Spike generation:
        - Training: S[t] = Clip(round(U[t]), 0, D)
        - Inference: S[t] = (U[t] >= threshold)
        """
        if self.train_mode:
            # Integer-valued spike during training
            spike_int = torch.clamp(torch.round(self.v), 0, self.d_max)
            
            # Multi-threshold surrogate for integer spikes
            # For D=2: use thresholds at 0.5, 1.5 (between integer values)
            # Sum sigmoids to get gradient for each integer level
            spike_soft = torch.zeros_like(self.v)
            for i in range(1, self.d_max + 1):
                threshold_i = i - 0.5  # Threshold between integer levels
                spike_soft = spike_soft + self.surrogate_function(self.v - threshold_i)
            
            # Clamp to [0, d_max]
            spike_soft = torch.clamp(spike_soft, 0, self.d_max)
            
            # Straight-through estimator
            # Forward: spike_int (0, 1, or 2)
            # Backward: gradient from spike_soft
            spike = spike_int + (spike_soft - spike_int).detach()
            
            # print("Before STE (integer): ", spike_int.item())
            # print("After STE (with gradient): ", spike.item())
            # print("Soft spike (for gradient): ", spike_soft.item())
            
        else:
            # Binary spikes at inference
            spike = (self.v >= self.v_threshold).float()
        
        return spike
    
    def neuronal_reset(self, spike: torch.Tensor):
        """
        Reset: H[t] = ε(U[t] - S[t])
        Apply leak decay to the remaining membrane potential after spike
        """
        if self.detach_reset:
            spike_d = spike.detach()
        else:
            spike_d = spike
        
        # Subtract spike value from membrane potential
        self.v = self.v - spike_d
        
        # Apply leak decay (ε) to the remaining potential
        # H[t] = ε * (U[t] - S[t])
        self.v = self.v * self.decay
    
    @staticmethod
    @torch.jit.script
    def jit_single_step_forward_train(
        x: torch.Tensor, v: torch.Tensor, v_threshold: float,
        d_max: int, decay: float
    ):
        """JIT compiled forward for training mode"""
        # Charge
        v = v + x
        # Fire (integer spike)
        spike = torch.clamp(torch.round(v), 0, d_max)
        # Reset with decay
        v = (v - spike) * decay
        return spike, v
    
    @staticmethod
    @torch.jit.script
    def jit_single_step_forward_infer(
        x: torch.Tensor, v: torch.Tensor, v_threshold: float, decay: float
    ):
        """JIT compiled forward for inference mode"""
        # Charge
        v = v + x
        # Fire (binary spike)
        spike = (v >= v_threshold).float()
        # Reset with decay
        v = (v - spike) * decay
        return spike, v
    
    def single_step_forward(self, x: torch.Tensor):
        """
        Single time-step forward
        
        :param x: input voltage increment, shape [N, *]
        :return: output spike, shape [N, *]
        """
        self.v_float_to_tensor(x)
        
        if self.training and self.backend == 'torch':
            # Use standard forward with gradients
            self.neuronal_charge(x)
            spike = self.neuronal_fire()
            self.neuronal_reset(spike)
            return spike
        else:
            # Use JIT compiled version for inference
            if self.train_mode:
                spike, self.v = self.jit_single_step_forward_train(
                    x, self.v, self.v_threshold, self.d_max, self.decay
                )
            else:
                spike, self.v = self.jit_single_step_forward_infer(
                    x, self.v, self.v_threshold, self.decay
                )
            return spike
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_train(
        x_seq: torch.Tensor, v: torch.Tensor, v_threshold: float,
        d_max: int, decay: float
    ):
        """JIT compiled multi-step forward for training"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t]
            spike = torch.clamp(torch.round(v), 0, d_max)
            v = (v - spike) * decay
            spike_seq[t] = spike
        
        return spike_seq, v
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_train_with_v_seq(
        x_seq: torch.Tensor, v: torch.Tensor, v_threshold: float,
        d_max: int, decay: float
    ):
        """JIT compiled multi-step forward with voltage sequence"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        v_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t]
            spike = torch.clamp(torch.round(v), 0, d_max)
            v = (v - spike) * decay
            spike_seq[t] = spike
            v_seq[t] = v
        
        return spike_seq, v, v_seq
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_infer(
        x_seq: torch.Tensor, v: torch.Tensor, v_threshold: float, decay: float
    ):
        """JIT compiled multi-step forward for inference"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t]
            spike = (v >= v_threshold).float()
            v = (v - spike) * decay
            spike_seq[t] = spike
        
        return spike_seq, v
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_infer_with_v_seq(
        x_seq: torch.Tensor, v: torch.Tensor, v_threshold: float, decay: float
    ):
        """JIT compiled multi-step forward for inference with voltage sequence"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        v_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t]
            spike = (v >= v_threshold).float()
            v = (v - spike) * decay
            spike_seq[t] = spike
            v_seq[t] = v
        
        return spike_seq, v, v_seq
    
    def multi_step_forward(self, x_seq: torch.Tensor):
        """
        Multi time-step forward
        
        :param x_seq: input sequence, shape [T, N, *]
        :return: output spike sequence, shape [T, N, *]
        """
        self.v_float_to_tensor(x_seq[0])
        
        if self.training and self.backend == 'torch':
            # Use standard forward with gradients
            T = x_seq.shape[0]
            spike_seq = []
            if self.store_v_seq:
                v_seq = []
            
            for t in range(T):
                spike = self.single_step_forward(x_seq[t])
                spike_seq.append(spike)
                if self.store_v_seq:
                    v_seq.append(self.v)
            
            if self.store_v_seq:
                self.v_seq = torch.stack(v_seq)
            
            return torch.stack(spike_seq)
        else:
            # Use JIT compiled version
            if self.train_mode:
                if self.store_v_seq:
                    spike_seq, self.v, self.v_seq = self.jit_multi_step_forward_train_with_v_seq(
                        x_seq, self.v, self.v_threshold, self.d_max, self.decay
                    )
                else:
                    spike_seq, self.v = self.jit_multi_step_forward_train(
                        x_seq, self.v, self.v_threshold, self.d_max, self.decay
                    )
            else:
                if self.store_v_seq:
                    spike_seq, self.v, self.v_seq = self.jit_multi_step_forward_infer_with_v_seq(
                        x_seq, self.v, self.v_threshold, self.decay
                    )
                else:
                    spike_seq, self.v = self.jit_multi_step_forward_infer(
                        x_seq, self.v, self.v_threshold, self.decay
                    )
            
            return spike_seq
    
    def forward(self, x: torch.Tensor):
        """
        Forward propagation
        
        :param x: input tensor
        :return: output spike tensor
        """
        if self.step_mode == 's':
            return self.single_step_forward(x)
        elif self.step_mode == 'm':
            return self.multi_step_forward(x)
        else:
            raise ValueError(f"Unsupported step_mode: {self.step_mode}")
    
    def reset(self):
        """Reset neuron state"""
        if self.v_reset is None:
            self.v = torch.zeros_like(self.v) if isinstance(self.v, torch.Tensor) else torch.tensor(0.)
        else:
            self.v = torch.full_like(self.v, self.v_reset) if isinstance(self.v, torch.Tensor) else torch.tensor(self.v_reset)
        
        if self.store_v_seq:
            self.v_seq = None


# Example usage and visualization
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("="*70)
    print("I-LIF Neuron Module Test")
    print("="*70)
    
    # Create I-LIF neuron
    num_timesteps = 15
    neuron_train = ILIFNode(
        tau=2.0,
        decay=0.85,  # Very low decay to accumulate charge
        d_max=7,
        train_mode=True,
        step_mode='s'
    )
    
    neuron_infer = ILIFNode(
        tau=2.0,
        decay=0.85,
        d_max=7,
        train_mode=False,
        step_mode='s'
    )
    
    # Create input sequence designed to produce spike=2
    inputs = torch.zeros(num_timesteps, 1)
    inputs[0] = 0.3
    inputs[1] = 6.2
    inputs[2] = 0.8
    inputs[3] = 1.2
    inputs[4] = 1.5
    inputs[5] = 2.1
    inputs[6] = 2.4
    inputs[7] = 3.2
    inputs[8] = 2.3
    inputs[9] = 1.4
    inputs[10] = 0.2
    inputs[11] = 2.5
    
    # Collect training spikes
    train_spikes = []
    train_membrane = []
    
    print("\nTraining Mode:")
    print(f"{'Step':<6} {'Input':<10} {'V_before':<12} {'V_after':<12} {'Spike':<6}")
    print("-"*70)
    
    for t in range(num_timesteps):
        v_before = neuron_train.v.item()
        spike = neuron_train(inputs[t:t+1])
        v_after = neuron_train.v.item()
        
        train_spikes.append(spike.item())
        train_membrane.append(v_after)
        
        print(f"{t:<6} {inputs[t].item():<10.2f} {v_before:<12.4f} {v_after:<12.4f} {int(spike.item()):<6}")
    
    neuron_train.reset()
    
    # Collect inference spikes
    infer_spikes = []
    for t in range(num_timesteps):
        spike = neuron_infer(inputs[t:t+1])
        infer_spikes.append(spike.item())
    
    neuron_infer.reset()
    
    # Convert to binary
    binary_from_train = []
    for spike_val in train_spikes:
        spike_val = int(spike_val)
        if spike_val == 0:
            binary_from_train.extend([0])
        elif spike_val == 1:
            binary_from_train.extend([1])
        elif spike_val == 2:
            binary_from_train.extend([1, 1])
    
    # Print results
    print("\n" + "="*70)
    print("Results:")
    print("="*70)
    train_str = '[' + ', '.join([str(int(s)) for s in train_spikes]) + ']'
    binary_str = '[' + ', '.join([str(int(s)) for s in binary_from_train]) + ']'
    print(f"Training (Integer): {train_str}")
    print(f"Inference (Binary):  {binary_str}")
    print(f"\nSpike Statistics:")
    print(f"  - Spike=0: {train_spikes.count(0)} times")
    print(f"  - Spike=1: {sum(1 for s in train_spikes if 0 < s < 2)} times")
    print(f"  - Spike=2: {sum(1 for s in train_spikes if s >= 2)} times")
    print("="*70)