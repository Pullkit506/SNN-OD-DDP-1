import torch
import matplotlib.pyplot as plt

# ---------- PARAMETERS ----------
v_threshold = 1.0
d_max = 3
decay = 0.8
v_reset = 0.0
detach_reset = False

# ---------- Surrogate function ----------
def surrogate_fn(x, alpha=5.0):
    return torch.sigmoid(alpha * x)

# ---------- 1. NORMAL LIF ----------
def lif_fire(v):
    spike = surrogate_fn(v - v_threshold)
    return spike

def lif_reset(v, spike):
    # emulate soft reset: v = v - spike * v_threshold
    return v - spike * v_threshold

# ---------- 2. AI-LIF ----------
def ailif_fire(v):
    v_norm = v / v_threshold
    spike_int = torch.clamp(torch.round(v_norm), 0, d_max)

    spike_soft = torch.zeros_like(v)
    for i in range(1, d_max + 1):
        thresh = (i - 0.5) * v_threshold
        spike_soft += surrogate_fn(v - thresh)
    spike_soft = torch.clamp(spike_soft, 0, float(d_max))

    # ✅ Correct STE (gradient flows through soft)
    spike = spike_soft + (spike_int - spike_soft).detach()
    return spike

def ailif_reset(v, spike):
    if detach_reset:
        spike_d = spike.detach()
    else:
        spike_d = spike

    v = v - spike_d * v_threshold
    v = v * decay
    # if v_reset is not None:
    #     v = v + (v_reset * (spike_d > 0).float())
    return v

# ---------- SIMULATION ----------
v_values = torch.linspace(0, 3.0, 200, requires_grad=True)

# Forward + gradient for LIF
spike_lif = lif_fire(v_values)
loss = spike_lif.sum()
loss.backward()
grad_lif = v_values.grad.detach()

# Forward + gradient for AI-LIF
v_values2 = v_values.clone().detach().requires_grad_(True)
spike_ailif = ailif_fire(v_values2)
loss2 = spike_ailif.sum()
loss2.backward()
grad_ailif = v_values2.grad.detach()

# ---------- Reset visualization ----------
v_pre = torch.linspace(0, 3.0, 10)
spike_lif_pre = lif_fire(v_pre)
spike_ailif_pre = ailif_fire(v_pre)

v_post_lif = lif_reset(v_pre, spike_lif_pre)
v_post_ailif = ailif_reset(v_pre, spike_ailif_pre)

# ---------- PLOTS ----------
# ---------- PLOTS ----------
plt.figure(figsize=(12,5))

# ---- Forward Output ----
plt.subplot(1,3,1)
plt.title("Forward Output")
plt.plot(v_values.detach().numpy(), spike_lif.detach().numpy(), label="LIF (soft spike)")
plt.plot(v_values2.detach().numpy(), spike_ailif.detach().numpy(), '--', label="AI-LIF (integer STE)")
plt.xlabel("Membrane voltage (V)")
plt.ylabel("Spike output")
plt.legend()

# ---- Backward Gradient ----
plt.subplot(1,3,2)
plt.title("Backward Gradient dSpike/dV")
plt.plot(v_values.detach().numpy(), grad_lif.detach().numpy(), label="LIF gradient")
plt.plot(v_values2.detach().numpy(), grad_ailif.detach().numpy(), '--', label="AI-LIF gradient")
plt.xlabel("Membrane voltage (V)")
plt.ylabel("Gradient")
plt.legend()

# ---- Reset Dynamics ----
plt.subplot(1,3,3)
plt.title("Membrane Reset")
plt.plot(v_pre.detach().numpy(), v_post_lif.detach().numpy(), 'o-', label="LIF reset")
plt.plot(v_pre.detach().numpy(), v_post_ailif.detach().numpy(), 's--', label="AI-LIF reset")
plt.xlabel("Pre-spike V")
plt.ylabel("Post-reset V")
plt.legend()

plt.tight_layout()
plt.savefig("lif_vs_ailif_fire_reset.png", dpi=300, bbox_inches='tight')
plt.show()

