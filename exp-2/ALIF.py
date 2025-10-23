import torch
import torch.nn as nn
from typing import Optional, Callable

class AILIFNode(nn.Module):
    """
    Adaptive Integer Leaky Integrate-and-Fire (AI-LIF) Neuron
    
    During training: outputs integer spikes ∈ [0, D]
    During inference: outputs binary spikes (0 or 1)
    
    Equations:
    - Membrane update: U[t] = H[t-1] + X[t] - a[t-1]
    - Spike generation: S[t] = Clip(round(U[t]), 0, D)
    - Reset: H[t] = ε(U[t] - S[t])
    - Adaptation update: a[t] = ρ·a[t-1] + η·S[t]
    """
    
    def __init__(
        self,
        tau: float = 2.0,
        decay: float = 0.25,
        rho: float = 0.9,
        eta: float = 0.5,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.,
        d_max: int = 2,
        train_mode: bool = True,
        surrogate_function: Optional[Callable] = None,
        detach_reset: bool = False,
        step_mode: str = 's',
        backend: str = 'torch',
        store_v_seq: bool = False,
        expand_temporal: bool = True  # NEW: Enable temporal expansion in inference
    ):
        """
        :param tau: membrane time constant (τ)
        :param decay: leak constant (ε) - applied after reset
        :param rho: adaptation decay (ρ) - typically 0.9-0.999
        :param eta: adaptation strength (η) - spike fatigue increment (0.1-1.0)
        :param v_threshold: firing threshold
        :param v_reset: reset voltage (if None, uses soft reset)
        :param d_max: maximum integer spike value (D)
        :param train_mode: if True, output integer spikes; if False, binary spikes
        :param surrogate_function: surrogate gradient function for backprop
        :param detach_reset: whether to detach reset computation graph
        :param step_mode: 's' (single-step) or 'm' (multi-step)
        :param backend: 'torch' or 'cupy'
        :param store_v_seq: whether to store voltage sequence in multi-step mode
        :param expand_temporal: if True, expand integer spikes to binary during inference
        """
        super().__init__()
        
        assert isinstance(tau, float) and tau > 1.
        assert isinstance(decay, float) and 0. < decay <= 1.
        assert isinstance(rho, float) and 0. < rho < 1.
        assert isinstance(eta, float) and eta >= 0.
        assert isinstance(d_max, int) and d_max >= 1
        
        self.tau = tau
        self.decay = decay  # ε in the equations
        self.rho = rho  # ρ - adaptation decay
        self.eta = eta  # η - adaptation strength
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.d_max = d_max
        self.train_mode = train_mode
        self.detach_reset = detach_reset
        self.step_mode = step_mode
        self.backend = backend
        self.store_v_seq = store_v_seq
        self.expand_temporal = expand_temporal  # NEW
        
        # Surrogate function for gradient
        if surrogate_function is None:
            # Default surrogate
            from spikingjelly.clock_driven import surrogate
            self.surrogate_function = surrogate.Sigmoid()
        else:
            self.surrogate_function = surrogate_function
        
        # State variables
        self.register_buffer('v', torch.tensor(0. if v_reset is None else v_reset))
        self.register_buffer('a', torch.tensor(0.))  # adaptation current
        
        if store_v_seq:
            self.v_seq = None
            self.a_seq = None
    
    def extra_repr(self):
        return (f'tau={self.tau}, decay={self.decay}, rho={self.rho}, eta={self.eta}, '
                f'v_threshold={self.v_threshold}, v_reset={self.v_reset}, d_max={self.d_max}, '
                f'train_mode={self.train_mode}, step_mode={self.step_mode}, backend={self.backend}, '
                f'expand_temporal={self.expand_temporal}')
    
    def v_float_to_tensor(self, x: torch.Tensor):
        """Convert scalar v and a to tensors matching input shape"""
        if isinstance(self.v, float):
            v_init = self.v
            self.v = torch.full_like(x.data, v_init)
        if isinstance(self.a, float):
            a_init = self.a
            self.a = torch.full_like(x.data, a_init)
    
    def neuronal_charge(self, x: torch.Tensor):
        """
        Membrane update with adaptation: U[t] = H[t-1] + X[t] - a[t-1]
        The adaptation current a[t-1] subtracts from the membrane potential
        """
        self.v = self.v + x - self.a
    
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
            spike_soft = torch.zeros_like(self.v)
            for i in range(1, self.d_max + 1):
                threshold_i = i - 0.5  # Threshold between integer levels
                spike_soft = spike_soft + self.surrogate_function(self.v - threshold_i)
            
            # Clamp to [0, d_max]
            spike_soft = torch.clamp(spike_soft, 0, self.d_max)
            
            # Straight-through estimator
            spike = spike_int + (spike_soft - spike_int).detach()
            
        else:
             # Inference mode
            if not self.expand_temporal:
                # Simple binary spike (old behavior)
                spike = (self.v >= self.v_threshold).float()
            else:
                # Return integer spike for temporal expansion
                spike = torch.clamp(torch.round(self.v), 0, self.d_max)
        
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
        self.v = self.v * self.decay
    
    def adaptation_update(self, spike: torch.Tensor):
        """
        Adaptation update: a[t] = ρ·a[t-1] + η·S[t]
        Adaptation current decays by ρ and increases by η when neuron spikes
        """
        if self.detach_reset:
            spike_d = spike.detach()
        else:
            spike_d = spike
        
        # Update adaptation current
        self.a = self.rho * self.a + self.eta * spike_d
    
    @staticmethod
    @torch.jit.script
    def jit_single_step_forward_train(
        x: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, d_max: int, decay: float, rho: float, eta: float
    ):
        """JIT compiled forward for training mode"""
        # Charge with adaptation
        v = v + x - a
        # Fire (integer spike)
        spike = torch.clamp(torch.round(v), 0, d_max)
        # Reset with decay
        v = (v - spike) * decay
        # Adaptation update
        a = rho * a + eta * spike
        return spike, v, a
    
    @staticmethod
    @torch.jit.script
    def jit_single_step_forward_infer(
        x: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, decay: float, rho: float, eta: float
    ):
        """JIT compiled forward for inference mode"""
        # Charge with adaptation
        v = v + x - a
        # Fire (binary spike)
        spike = (v >= v_threshold).float()
        # Reset with decay
        v = (v - spike) * decay
        # Adaptation update
        a = rho * a + eta * spike
        return spike, v, a
    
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
            self.adaptation_update(spike)
            return spike
        else:
            # Use JIT compiled version for inference
            if self.train_mode:
                spike, self.v, self.a = self.jit_single_step_forward_train(
                    x, self.v, self.a, self.v_threshold, self.d_max, 
                    self.decay, self.rho, self.eta
                )
            else:
                spike, self.v, self.a = self.jit_single_step_forward_infer(
                    x, self.v, self.a, self.v_threshold, 
                    self.decay, self.rho, self.eta
                )
            return spike


    def multi_step_forward_expanded(self, x_seq: torch.Tensor):
        """
        Multi-step forward with temporal expansion during inference.
        
        During inference with expand_temporal=True:
        - Each integer spike value k produces k consecutive binary spikes
        - Adaptation is properly maintained across expanded timesteps
        
        Example:
            Input:  T=5 with spikes [0, 1, 0, 2, 0]
            Output: T=6 with spikes [0, 1, 0, 1, 1, 0]
                    (spike=2 becomes [1, 1])
        
        :param x_seq: input sequence, shape [T, N, *]
        :return: expanded binary spike sequence
        """
        if self.train_mode or not self.expand_temporal:
            # Use standard multi-step forward
            return self.multi_step_forward(x_seq)
        
        self.v_float_to_tensor(x_seq[0])
        
        T = x_seq.shape[0]
        binary_spike_list = []
        
        if self.store_v_seq:
            v_seq_list = []
            a_seq_list = []
        
        for t in range(T):
            # Charge with adaptation
            self.v = self.v + x_seq[t] - self.a
            
            # Fire (get integer spike value)
            spike_int = torch.clamp(torch.round(self.v), 0, self.d_max)
            
            # Reset with decay
            self.v = (self.v - spike_int) * self.decay
            
            # Adaptation update (using integer spike value)
            self.a = self.rho * self.a + self.eta * spike_int
            
            # Expand integer spike to binary spikes
            max_spike = int(spike_int.max().item())
            
            if max_spike == 0:
                # No spikes - add single zero frame
                binary_spike_list.append(torch.zeros_like(spike_int))
                if self.store_v_seq:
                    v_seq_list.append(self.v.clone())
                    a_seq_list.append(self.a.clone())
            else:
                # Generate multiple binary spikes for integer values
                # spike=2 → [1, 1], spike=1 → [1]
                for level in range(1, max_spike + 1):
                    binary_frame = (spike_int >= level).float()
                    binary_spike_list.append(binary_frame)
                    
                    if self.store_v_seq:
                        # Store state for each expanded frame
                        v_seq_list.append(self.v.clone())
                        a_seq_list.append(self.a.clone())
        
        # Stack all binary spike frames
        if len(binary_spike_list) == 0:
            result = torch.zeros(1, *x_seq.shape[1:], device=x_seq.device)
        else:
            result = torch.stack(binary_spike_list, dim=0)
        
        if self.store_v_seq:
            self.v_seq = torch.stack(v_seq_list, dim=0) if v_seq_list else None
            self.a_seq = torch.stack(a_seq_list, dim=0) if a_seq_list else None
        
        return result
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_train(
        x_seq: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, d_max: int, decay: float, rho: float, eta: float
    ):
        """JIT compiled multi-step forward for training"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t] - a
            spike = torch.clamp(torch.round(v), 0, d_max)
            v = (v - spike) * decay
            a = rho * a + eta * spike
            spike_seq[t] = spike
        
        return spike_seq, v, a
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_train_with_v_seq(
        x_seq: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, d_max: int, decay: float, rho: float, eta: float
    ):
        """JIT compiled multi-step forward with voltage sequence"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        v_seq = torch.zeros_like(x_seq)
        a_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t] - a
            spike = torch.clamp(torch.round(v), 0, d_max)
            v = (v - spike) * decay
            a = rho * a + eta * spike
            spike_seq[t] = spike
            v_seq[t] = v
            a_seq[t] = a
        
        return spike_seq, v, a, v_seq, a_seq
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_infer(
        x_seq: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, decay: float, rho: float, eta: float
    ):
        """JIT compiled multi-step forward for inference"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t] - a
            spike = (v >= v_threshold).float()
            v = (v - spike) * decay
            a = rho * a + eta * spike
            spike_seq[t] = spike
        
        return spike_seq, v, a
    
    @staticmethod
    @torch.jit.script
    def jit_multi_step_forward_infer_with_v_seq(
        x_seq: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
        v_threshold: float, decay: float, rho: float, eta: float
    ):
        """JIT compiled multi-step forward for inference with voltage sequence"""
        T = x_seq.shape[0]
        spike_seq = torch.zeros_like(x_seq)
        v_seq = torch.zeros_like(x_seq)
        a_seq = torch.zeros_like(x_seq)
        
        for t in range(T):
            v = v + x_seq[t] - a
            spike = (v >= v_threshold).float()
            v = (v - spike) * decay
            a = rho * a + eta * spike
            spike_seq[t] = spike
            v_seq[t] = v
            a_seq[t] = a
        
        return spike_seq, v, a, v_seq, a_seq
    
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
                a_seq = []
            
            for t in range(T):
                spike = self.single_step_forward(x_seq[t])
                spike_seq.append(spike)
                if self.store_v_seq:
                    v_seq.append(self.v)
                    a_seq.append(self.a)
            
            if self.store_v_seq:
                self.v_seq = torch.stack(v_seq)
                self.a_seq = torch.stack(a_seq)
            
            return torch.stack(spike_seq)
        else:
            # Use JIT compiled version
            if self.train_mode:
                if self.store_v_seq:
                    spike_seq, self.v, self.a, self.v_seq, self.a_seq = \
                        self.jit_multi_step_forward_train_with_v_seq(
                            x_seq, self.v, self.a, self.v_threshold, self.d_max, 
                            self.decay, self.rho, self.eta
                        )
                else:
                    spike_seq, self.v, self.a = self.jit_multi_step_forward_train(
                        x_seq, self.v, self.a, self.v_threshold, self.d_max, 
                        self.decay, self.rho, self.eta
                    )
            else:
                if self.store_v_seq:
                    spike_seq, self.v, self.a, self.v_seq, self.a_seq = \
                        self.jit_multi_step_forward_infer_with_v_seq(
                            x_seq, self.v, self.a, self.v_threshold, 
                            self.decay, self.rho, self.eta
                        )
                else:
                    spike_seq, self.v, self.a = self.jit_multi_step_forward_infer(
                        x_seq, self.v, self.a, self.v_threshold, 
                        self.decay, self.rho, self.eta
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
            # Use expanded version during inference if enabled
            if not self.train_mode and self.expand_temporal:
                return self.multi_step_forward_expanded(x)
            else:
                return self.multi_step_forward(x)
        else:
            raise ValueError(f"Unsupported step_mode: {self.step_mode}")
    
    def reset(self):
        """Reset neuron state"""
        if self.v_reset is None:
            self.v = torch.zeros_like(self.v) if isinstance(self.v, torch.Tensor) else torch.tensor(0.)
        else:
            self.v = torch.full_like(self.v, self.v_reset) if isinstance(self.v, torch.Tensor) else torch.tensor(self.v_reset)
        
        # Reset adaptation current
        self.a = torch.zeros_like(self.a) if isinstance(self.a, torch.Tensor) else torch.tensor(0.)
        
        if self.store_v_seq:
            self.v_seq = None
            self.a_seq = None


# Example usage and visualization
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("="*70)
    print("AI-LIF Neuron Module Test")
    print("="*70)
    
    # Create AI-LIF neuron with strong adaptation
    num_timesteps = 10
     # Training mode neuron
    neuron_train = AILIFNode(
        tau=2.0,
        decay=0.25,
        rho=0.8,
        eta=0.6,
        d_max=7,
        train_mode=True,
        step_mode='m',
        expand_temporal=False
    )
    
    # Inference mode neuron with temporal expansion
    neuron_infer = AILIFNode(
        tau=2.0,
        decay=0.25,
        rho=0.8,
        eta=0.6,
        d_max=7,
        train_mode=False,
        step_mode='m',
        expand_temporal=True
    )
    
    # Create constant strong input to see adaptation effect
    inputs = torch.ones(num_timesteps, 1)
    inputs[0] = 3.2
    inputs[1] = 2.2
    inputs[2] = 6.2
    inputs[3] = 6.2
    inputs[4] = 1.2
    inputs[5] = 1.2
    inputs[6] = 0.5
    inputs[7] = 0.5
    inputs[8] = 0.5
    inputs[9] = 2.5

    
    print(f"\nInput sequence: {[f'{x:.1f}' for x in inputs.squeeze().tolist()]}")
    
    # Training mode (integer spikes)
    train_spikes = neuron_train(inputs)
    neuron_train.reset()
    
    # Inference mode (expanded binary spikes)
    infer_spikes_expanded = neuron_infer(inputs)
    neuron_infer.reset()
    
    # Print results
    print("\n" + "="*70)
    print("Results:")
    print("="*70)
    
    train_spike_values = train_spikes.squeeze().tolist()
    train_str = '[' + ', '.join([str(int(s)) for s in train_spike_values]) + ']'
    print(f"Training (Integer with Adaptation, T={len(train_spike_values)}): {train_str}")
    
    infer_spike_values = infer_spikes_expanded.squeeze().tolist()
    infer_str = '[' + ', '.join([str(int(s)) for s in infer_spike_values]) + ']'
    print(f"Inference (Binary Expanded, T={len(infer_spike_values)}): {infer_str}")
    
    print(f"\nTemporal dimension change: T={len(train_spike_values)} → T={len(infer_spike_values)}")
    
    # Compute operation counts
    train_mac = sum(s * 4 for s in train_spike_values)  # Multiply-Accumulate operations
    infer_ac = sum(infer_spike_values) * 4  # Accumulate-only operations
    
    print(f"\nOperation count comparison:")
    print(f"  Training (MAC ops): {int(train_mac)}")
    print(f"  Inference (AC ops): {int(infer_ac)}")
    print(f"  Efficiency: {(1 - infer_ac/max(train_mac, 1)) * 100:.1f}% reduction")
    
    print("\n" + "="*70)
    print("Adaptation Effect:")
    print("  Note: Even with constant input, spikes decrease due to adaptation")
    print("  Integer spike value 2 → expands to two consecutive binary spikes [1, 1]")
    print("="*70)
    
    # Visualization
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 9))
    
    # Input sequence
    ax1.stem(range(len(inputs)), inputs.squeeze().numpy(), basefmt=' ')
    ax1.set_title('Input Sequence', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Timestep')
    ax1.set_ylabel('Input Value')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 2.5)
    
    # Training spikes (integer with adaptation)
    ax2.stem(range(len(train_spike_values)), train_spike_values, basefmt=' ', 
             linefmt='C1-', markerfmt='C1o')
    ax2.set_title('Training: Integer Spikes (with Adaptation)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Timestep')
    ax2.set_ylabel('Spike Value')
    ax2.set_ylim(-0.5, 2.5)
    ax2.grid(True, alpha=0.3)
    
    # Inference spikes (expanded binary)
    ax3.stem(range(len(infer_spike_values)), infer_spike_values, basefmt=' ',
             linefmt='C2-', markerfmt='C2o')
    ax3.set_title('Inference: Binary Spikes (Temporally Expanded)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Timestep')
    ax3.set_ylabel('Spike Value')
    ax3.set_ylim(-0.5, 1.5)
    ax3.grid(True, alpha=0.3)
    
    # Add annotations
    ax2.text(0.98, 0.95, f'Total: {sum(train_spike_values):.0f}\nMAC ops: {int(train_mac)}',
             transform=ax2.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax3.text(0.98, 0.95, f'Total: {sum(infer_spike_values):.0f}\nAC ops: {int(infer_ac)}',
             transform=ax3.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('ailif_temporal_expansion.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved to 'ailif_temporal_expansion.png'")
    
    