import matplotlib.pyplot as plt
import numpy as np

# Epochs
epochs = np.arange(20)

# ------------------------
# AI-LIF data
# ------------------------
ailif_val = [7.110, 0.340, 0.299, 0.268, 0.253, 0.234, 0.225, 0.220, 0.213, 0.209,
             0.208, 0.206, 0.202, 0.202, 0.196, 0.196, 0.195, 0.195, 0.194, 0.192]

ailif_train = [11.50, 0.592, 0.322, 0.282, 0.258, 0.242, 0.226, 0.215, 0.206, 0.200,
               0.193, 0.186, 0.182, 0.176, 0.172, 0.167, 0.165, 0.162, 0.161, 0.160]

# ------------------------
# LIF data
# ------------------------
lif_val = [15, 0.380, 0.318, 0.286, 0.256, 0.238, 0.227, 0.220, 0.215, 0.214,
           0.207, 0.203, 0.203, 0.198, 0.199, 0.196, 0.194, 0.194, 0.194, 0.194]

lif_train = [15.5, 1.010, 0.360, 0.311, 0.272, 0.247, 0.229, 0.216, 0.207, 0.198,
             0.190, 0.185, 0.179, 0.174, 0.171, 0.166, 0.163, 0.160, 0.161, 0.159]

# ------------------------
# Plot
# ------------------------
plt.figure(figsize=(10, 6))
plt.plot(epochs, ailif_train, 'r-', label='AI-LIF Train Loss', linewidth=2)
plt.plot(epochs, ailif_val, 'r--', label='AI-LIF Val Loss', linewidth=2)
plt.plot(epochs, lif_train, 'b-', label='LIF Train Loss', linewidth=2)
plt.plot(epochs, lif_val, 'b--', label='LIF Val Loss', linewidth=2)

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training and Validation Loss Comparison: AI-LIF vs LIF', fontsize=14, weight='bold')
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Save the plot as a high-resolution PNG
plt.savefig("lif_vs_ailif_loss.png", dpi=300)
plt.show()

print("✅ Plot saved as 'lif_vs_ailif_loss.png'")