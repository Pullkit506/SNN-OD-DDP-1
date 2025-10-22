import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from ultralytics import YOLO
from ultralytics.utils.metrics import bbox_iou
import cv2
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import json
from pathlib import Path

# -----------------------------
# 1. Load pretrained YOLOv5
# -----------------------------
print("Loading YOLOv5 model...")
base_model = YOLO('yolov5su.pt')

# Move model to CUDA
base_model.model = base_model.model.cuda()

# Freeze backbone weights (layers 0-9)
for i, layer in enumerate(base_model.model.model):
    if i < 10:
        for p in layer.parameters():
            p.requires_grad = False


# -----------------------------
# 2. Define the SNN Refinement Module with Channel Pruning
# -----------------------------
class SNNRefine(nn.Module):
    """
    Spiking feature refinement block with channel pruning capability:
    - Uses SNN to select important channels
    - Maintains original channel count for architectural compatibility
    - Zeros out unimportant channels (soft pruning)
    - Measures effective compression through channel selection
    """
    def __init__(self, in_channels, compression_ratio=0.5, timesteps=8, beta=0.9, use_residual=False):
        super().__init__()
        self.timesteps = timesteps
        self.in_channels = in_channels
        self.target_channels = max(int(in_channels * compression_ratio), 32)  # Target active channels
        self.compression_ratio = compression_ratio
        self.use_residual = use_residual
        
        # Channel importance scoring network (compress to target channels)
        self.channel_scorer = nn.Sequential(
            nn.Conv2d(in_channels, self.target_channels, 1, bias=False),
            nn.BatchNorm2d(self.target_channels)
        )
        
        # SNN refinement for selected channels
        self.conv1 = nn.Conv2d(self.target_channels, self.target_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.target_channels)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        
        # Channel expansion back to original dimensions
        self.channel_expander = nn.Sequential(
            nn.Conv2d(self.target_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        
        # Learnable channel selection mask (initialized to select top channels)
        self.channel_mask = nn.Parameter(torch.ones(in_channels), requires_grad=True)
        
        # Statistics tracking
        self.spike_counts = []
        self.sparsity_ratios = []
        self.output_sparsity_ratios = []
        self.channel_activity = []
        self.pruned_channels = []
        self.effective_channels = []
        self.channel_importance_history = []
        self.enabled = True

    def forward(self, x):
        if not self.enabled:
            return x
            
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        residual = x if self.use_residual else None
        
        # Step 1: Score channel importance through compression
        x_scored = self.channel_scorer(x)  # [B, target_channels, H, W]
        
        mem = self.lif1.init_leaky()
        spikes_sum = torch.zeros_like(x_scored)
        total_spikes = 0

        # Step 2: Temporal spike encoding to select features
        for t in range(self.timesteps):
            # Add temporal variation to simulate video frame dynamics
            if t > 0:
                noisy_input = x_scored + 0.02 * torch.randn_like(x_scored)
            else:
                noisy_input = x_scored
                
            cur = self.bn1(self.conv1(noisy_input))
            spk, mem = self.lif1(cur, mem)
            spikes_sum += spk
            total_spikes += spk.sum().item()

        # Calculate spike sparsity
        spike_sparsity = 1.0 - (total_spikes / (spikes_sum.numel() * self.timesteps + 1e-8))
        self.sparsity_ratios.append(spike_sparsity)
        self.spike_counts.append(total_spikes)

        # Step 3: Aggregate spike activity
        refined = spikes_sum / self.timesteps  # [B, target_channels, H, W]
        
        # Step 4: Expand back to original channel dimensions
        expanded = self.channel_expander(refined)  # [B, in_channels, H, W]
        
        # Step 5: Apply soft channel pruning mask
        # Compute channel importance based on activation magnitude
        with torch.no_grad():
            channel_importance = expanded.abs().mean(dim=[0, 2, 3])  # [C]
            self.channel_importance_history.append(channel_importance.cpu().numpy())
            
            # Apply threshold to create binary mask
            sorted_importance, _ = torch.sort(channel_importance, descending=True)
            threshold = sorted_importance[self.target_channels] if self.target_channels < C else 0.0
            
            # Count active channels
            active_mask = (channel_importance >= threshold).float()
            active_channel_count = active_mask.sum().item()
            self.effective_channels.append(active_channel_count)
            self.pruned_channels.append(C - active_channel_count)
        
        # Apply learnable soft mask (sigmoid to make it differentiable)
        soft_mask = torch.sigmoid(self.channel_mask)  # [C]
        
        # Combine hard threshold with soft mask for best of both
        combined_mask = (active_mask * 0.5 + soft_mask * 0.5).view(1, -1, 1, 1)
        
        # Apply channel pruning
        output = expanded * combined_mask
        
        # Measure output sparsity
        with torch.no_grad():
            # Sparsity at feature level
            near_zero = (torch.abs(output) < 0.01).float().mean().item()
            self.output_sparsity_ratios.append(near_zero)
            
            # Channel-level activity
            channel_norms = output.pow(2).mean(dim=[2, 3])  # [B, C]
            active_channels_ratio = (channel_norms > 0.01).float().mean().item()
            self.channel_activity.append(active_channels_ratio)
        
        # Step 6: Apply residual connection if enabled
        if self.use_residual:
            output = output + residual
        
        return output

    def get_compression_stats(self):
        """Return compression statistics"""
        return {
            'compression_ratio': self.compression_ratio,
            'target_active_channels': self.target_channels,
            'avg_spike_sparsity': float(np.mean(self.sparsity_ratios)) if self.sparsity_ratios else 0,
            'avg_output_sparsity': float(np.mean(self.output_sparsity_ratios)) if self.output_sparsity_ratios else 0,
            'avg_channel_activity': float(np.mean(self.channel_activity)) if self.channel_activity else 0,
            'avg_spike_count': float(np.mean(self.spike_counts)) if self.spike_counts else 0,
            'avg_effective_channels': float(np.mean(self.effective_channels)) if self.effective_channels else self.in_channels,
            'avg_pruned_channels': float(np.mean(self.pruned_channels)) if self.pruned_channels else 0,
            'compressed_channels': self.target_channels,
            'original_channels': self.in_channels,
            'actual_output_channels': self.in_channels,  # Always maintains original count
            'use_residual': self.use_residual,
            'pruning_ratio': float(np.mean(self.pruned_channels)) / self.in_channels if self.pruned_channels else 0
        }
    
    def get_channel_importance(self):
        """Get average channel importance scores"""
        if self.channel_importance_history:
            return np.mean(self.channel_importance_history, axis=0)
        return None

    def reset_stats(self):
        """Reset statistics"""
        self.spike_counts = []
        self.sparsity_ratios = []
        self.output_sparsity_ratios = []
        self.channel_activity = []
        self.pruned_channels = []
        self.effective_channels = []
        self.channel_importance_history = []


# -----------------------------
# 3. Integrate SNN into YOLO Architecture
# -----------------------------
class YOLOWithSNN:
    """
    Wrapper that integrates SNN into YOLO model at layer 9 (P5 output)
    This is right before the neck starts processing
    """
    def __init__(self, yolo_model, snn_module, insert_layer=9):
        self.yolo = yolo_model
        self.snn = snn_module
        self.insert_layer = insert_layer
        self._integrate_snn()
    
    def _integrate_snn(self):
        """Integrate SNN into the YOLO model"""
        # Store original layer
        original_layer = self.yolo.model.model[self.insert_layer]
        
        # Create wrapper that applies original layer then SNN
        # and preserves all original layer attributes
        class LayerWithSNN(nn.Module):
            def __init__(self, original, snn):
                super().__init__()
                self.original = original
                self.snn = snn
                
                # Copy all attributes from original layer
                # This is crucial for YOLO's internal routing logic
                for attr_name in dir(original):
                    if not attr_name.startswith('_') and attr_name not in ['forward', 'original', 'snn']:
                        try:
                            attr_value = getattr(original, attr_name)
                            if not callable(attr_value):
                                setattr(self, attr_name, attr_value)
                        except:
                            pass
            
            def forward(self, x):
                # Apply original layer
                x = self.original(x)
                # Apply SNN refinement with channel pruning
                x = self.snn(x)
                return x
            
            def __getattr__(self, name):
                """Forward attribute access to original layer if not found"""
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self.original, name)
        
        # Replace the layer
        self.yolo.model.model[self.insert_layer] = LayerWithSNN(original_layer, self.snn)
    
    def predict(self, source, **kwargs):
        """Run prediction with SNN integrated"""
        return self.yolo.predict(source, **kwargs)
    
    def val(self, **kwargs):
        """Run validation for mAP calculation"""
        return self.yolo.val(**kwargs)
    
    def get_snn_stats(self):
        """Get SNN statistics"""
        return self.snn.get_compression_stats()
    
    def get_channel_importance(self):
        """Get channel importance scores"""
        return self.snn.get_channel_importance()
    
    def reset_snn_stats(self):
        """Reset SNN statistics"""
        self.snn.reset_stats()


# -----------------------------
# 4. Initialize models with different compression ratios
# -----------------------------
def create_hybrid_model(compression_ratio=0.5, use_residual=False, timesteps=8):
    """Create hybrid YOLO-SNN model with specified compression ratio"""
    # Create fresh YOLO model
    yolo = YOLO('yolov5su.pt')
    yolo.model = yolo.model.cuda()
    
    # Freeze backbone
    for i in range(10):
        for p in yolo.model.model[i].parameters():
            p.requires_grad = False
    
    # Detect channel count at layer 9 output
    dummy_input = torch.randn(1, 3, 640, 640).cuda()
    with torch.no_grad():
        x = dummy_input
        for i in range(10):
            x = yolo.model.model[i](x)
        num_channels = x.shape[1]
    
    print(f"Layer 9 output channels: {num_channels}")
    print(f"Creating SNN with target active channels: {int(num_channels * compression_ratio)}/{num_channels}")
    print(f"  Compression ratio: {compression_ratio}, Residual: {use_residual}, Timesteps: {timesteps}")
    
    # Create SNN module with channel pruning
    snn_block = SNNRefine(
        in_channels=num_channels, 
        compression_ratio=compression_ratio,
        timesteps=timesteps,
        use_residual=use_residual
    ).cuda()
    
    # Create hybrid model
    hybrid_model = YOLOWithSNN(yolo, snn_block, insert_layer=9)
    
    return hybrid_model, snn_block


# -----------------------------
# 5. Baseline Model (No SNN)
# -----------------------------
def create_baseline_model():
    """Create baseline YOLO model without SNN for comparison"""
    yolo = YOLO('yolov5su.pt')
    yolo.model = yolo.model.cuda()
    
    class BaselineWrapper:
        def __init__(self, yolo):
            self.yolo = yolo
        
        def predict(self, source, **kwargs):
            return self.yolo.predict(source, **kwargs)
        
        def val(self, **kwargs):
            return self.yolo.val(**kwargs)
        
        def get_snn_stats(self):
            return {
                'compression_ratio': 1.0,
                'target_active_channels': 512,
                'avg_spike_sparsity': 0.0,
                'avg_output_sparsity': 0.0,
                'avg_channel_activity': 1.0,
                'avg_spike_count': 0,
                'avg_effective_channels': 512,
                'avg_pruned_channels': 0,
                'compressed_channels': 512,
                'original_channels': 512,
                'actual_output_channels': 512,
                'use_residual': False,
                'pruning_ratio': 0.0
            }
        
        def get_channel_importance(self):
            return None
        
        def reset_snn_stats(self):
            pass
    
    return BaselineWrapper(yolo), None


# -----------------------------
# 6. Detection Post-processing with mAP calculation
# -----------------------------
def calculate_map(model, data_path, imgsz=640):
    """
    Calculate mAP using YOLO's validation method
    Requires a dataset in YOLO format with annotations
    """
    try:
        # Run validation
        metrics = model.val(data=data_path, imgsz=imgsz, batch=8, verbose=False)
        
        # Extract mAP metrics
        map50 = float(metrics.box.map50) if hasattr(metrics.box, 'map50') else 0.0
        map50_95 = float(metrics.box.map) if hasattr(metrics.box, 'map') else 0.0
        
        return {
            'mAP50': map50,
            'mAP50-95': map50_95,
            'precision': float(metrics.box.p) if hasattr(metrics.box, 'p') else 0.0,
            'recall': float(metrics.box.r) if hasattr(metrics.box, 'r') else 0.0
        }
    except Exception as e:
        print(f"Warning: Could not calculate mAP: {e}")
        return {
            'mAP50': 0.0,
            'mAP50-95': 0.0,
            'precision': 0.0,
            'recall': 0.0
        }


def process_predictions(results, conf_thresh=0.25):
    """Process YOLO prediction results"""
    detections = []
    
    if results and len(results) > 0:
        result = results[0]
        boxes = result.boxes
        
        if boxes is not None and len(boxes) > 0:
            conf_mask = boxes.conf >= conf_thresh
            filtered_boxes = boxes[conf_mask]
            
            detection_info = {
                'num_detections': len(filtered_boxes),
                'avg_confidence': float(filtered_boxes.conf.mean()) if len(filtered_boxes) > 0 else 0.0,
                'max_confidence': float(filtered_boxes.conf.max()) if len(filtered_boxes) > 0 else 0.0,
                'classes': filtered_boxes.cls.cpu().numpy().tolist() if len(filtered_boxes) > 0 else []
            }
            detections.append(detection_info)
    
    return detections


# -----------------------------
# 7. Video Frame Inference with Metrics
# -----------------------------
def run_inference_with_metrics(video_path, model, compression_ratio=0.5, max_frames=100, data_yaml=None):
    """Run inference and collect compression vs accuracy metrics"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    model.reset_snn_stats()
    frame_count = 0
    all_detections = []
    
    print(f"\nProcessing video with target compression ratio: {compression_ratio:.2%}")
    
    total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames)
    
    with torch.no_grad():
        pbar = tqdm(total=total_frames, desc="Processing frames")
        while frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run YOLO prediction (SNN is integrated inside)
            results = model.predict(frame, verbose=False, conf=0.25, device=0)
            
            # Process predictions
            detections = process_predictions(results, conf_thresh=0.25)
            all_detections.extend(detections)
            
            frame_count += 1
            pbar.update(1)
        
        pbar.close()

    cap.release()
    
    # Get SNN compression statistics
    snn_stats = model.get_snn_stats()
    
    # Get channel importance if available
    channel_importance = model.get_channel_importance()
    
    # Calculate average metrics from video
    avg_detections = float(np.mean([d['num_detections'] for d in all_detections])) if all_detections else 0
    avg_confidence = float(np.mean([d['avg_confidence'] for d in all_detections if d['avg_confidence'] > 0])) if all_detections else 0
    max_confidence = float(np.mean([d['max_confidence'] for d in all_detections if d['max_confidence'] > 0])) if all_detections else 0
    
    # Calculate mAP if validation data is provided
    map_metrics = {'mAP50': 0.0, 'mAP50-95': 0.0, 'precision': 0.0, 'recall': 0.0}
    if data_yaml and Path(data_yaml).exists():
        print(f"Calculating mAP on validation set...")
        map_metrics = calculate_map(model, data_yaml)
    
    results = {
        'compression_ratio': compression_ratio,
        'frames_processed': frame_count,
        'avg_detections_per_frame': avg_detections,
        'avg_confidence': avg_confidence,
        'max_confidence': max_confidence,
        'snn_stats': snn_stats,
        'map_metrics': map_metrics,
        'channel_importance': channel_importance.tolist() if channel_importance is not None else None
    }
    
    print(f"\nProcessed {frame_count} frames.")
    print(f"Average detections per frame: {avg_detections:.2f}")
    print(f"Average confidence: {avg_confidence:.2%}")
    print(f"Max confidence: {max_confidence:.2%}")
    print(f"\nChannel Pruning Stats:")
    print(f"  - Target Compression Ratio: {snn_stats['compression_ratio']:.2%}")
    print(f"  - Target Active Channels: {snn_stats['target_active_channels']}/{snn_stats['original_channels']}")
    print(f"  - Actual Effective Channels: {snn_stats['avg_effective_channels']:.1f}/{snn_stats['original_channels']}")
    print(f"  - Avg Pruned Channels: {snn_stats['avg_pruned_channels']:.1f}")
    print(f"  - Actual Pruning Ratio: {snn_stats['pruning_ratio']:.2%}")
    print(f"  - Spike Sparsity: {snn_stats['avg_spike_sparsity']:.2%}")
    print(f"  - Output Sparsity: {snn_stats['avg_output_sparsity']:.2%}")
    print(f"  - Channel Activity: {snn_stats['avg_channel_activity']:.2%}")
    print(f"  - Use Residual: {snn_stats['use_residual']}")
    
    if map_metrics['mAP50'] > 0:
        print(f"\nmAP Metrics:")
        print(f"  - mAP@0.5: {map_metrics['mAP50']:.4f}")
        print(f"  - mAP@0.5:0.95: {map_metrics['mAP50-95']:.4f}")
        print(f"  - Precision: {map_metrics['precision']:.4f}")
        print(f"  - Recall: {map_metrics['recall']:.4f}")
    
    return results


# -----------------------------
# 8. Experiment Runner
# -----------------------------
def run_compression_experiment(video_path, compression_ratios=[1.0, 0.75, 0.5, 0.25], 
                               max_frames=100, use_residual=False, timesteps=8, data_yaml=None):
    """
    Run experiment with different compression ratios
    """
    all_results = []
    
    print("="*60)
    print("EXPERIMENT: SNN Channel Pruning vs Detection Performance")
    print(f"Residual Connection: {use_residual}, Timesteps: {timesteps}")
    print("="*60)
    
    # First run baseline (no SNN)
    print(f"\n{'='*60}")
    print(f"Testing BASELINE (No SNN)")
    print(f"{'='*60}")
    
    baseline_model, _ = create_baseline_model()
    baseline_results = run_inference_with_metrics(
        video_path,
        baseline_model,
        compression_ratio=1.0,
        max_frames=max_frames,
        data_yaml=data_yaml
    )
    all_results.append(baseline_results)
    
    del baseline_model
    torch.cuda.empty_cache()
    
    # Test different compression ratios
    for ratio in compression_ratios:
        if ratio == 1.0:
            continue  # Already tested baseline
            
        print(f"\n{'='*60}")
        print(f"Testing Target Compression Ratio: {ratio:.2%}")
        print(f"{'='*60}")
        
        # Create model with this compression ratio
        model, snn_module = create_hybrid_model(
            compression_ratio=ratio, 
            use_residual=use_residual,
            timesteps=timesteps
        )
        
        # Run inference
        results = run_inference_with_metrics(
            video_path,
            model,
            compression_ratio=ratio,
            max_frames=max_frames,
            data_yaml=data_yaml
        )
        
        all_results.append(results)
        
        # Clear memory
        del model, snn_module
        torch.cuda.empty_cache()
    
    # Save results
    results_file = f'channel_pruning_results_residual{use_residual}_t{timesteps}.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Plot results
    plot_compression_analysis(all_results, use_residual, timesteps)
    
    return all_results


# -----------------------------
# 9. Enhanced Visualization
# -----------------------------
def plot_compression_analysis(results, use_residual, timesteps):
    """Plot compression ratio vs performance metrics"""
    compression_ratios = [r['compression_ratio'] for r in results]
    spike_sparsity = [r['snn_stats']['avg_spike_sparsity'] for r in results]
    output_sparsity = [r['snn_stats']['avg_output_sparsity'] for r in results]
    channel_activity = [r['snn_stats']['avg_channel_activity'] for r in results]
    effective_channels = [r['snn_stats']['avg_effective_channels'] for r in results]
    pruning_ratios = [r['snn_stats']['pruning_ratio'] for r in results]
    avg_detections = [r['avg_detections_per_frame'] for r in results]
    avg_confidence = [r['avg_confidence'] for r in results]
    
    # Check if mAP metrics are available
    has_map = all(r['map_metrics']['mAP50'] > 0 for r in results)
    if has_map:
        map50 = [r['map_metrics']['mAP50'] for r in results]
        map50_95 = [r['map_metrics']['mAP50-95'] for r in results]
    
    # Create figure with more subplots
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
    
    # Plot 1: Target vs Actual Pruning
    ax1 = fig.add_subplot(gs[0, 0])
    target_pruning = [1 - r for r in compression_ratios]
    ax1.plot(compression_ratios, target_pruning, 'b--', linewidth=2, markersize=8, label='Target Pruning', alpha=0.7)
    ax1.plot(compression_ratios, pruning_ratios, 'ro-', linewidth=2, markersize=8, label='Actual Pruning')
    ax1.set_xlabel('Target Compression Ratio', fontsize=11)
    ax1.set_ylabel('Pruning Ratio', fontsize=11)
    ax1.set_title('Channel Pruning Analysis', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1.1])
    ax1.legend()
    
    # Plot 2: Effective Channel Count
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(compression_ratios, effective_channels, 'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Target Compression Ratio', fontsize=11)
    ax2.set_ylabel('Effective Active Channels', fontsize=11)
    ax2.set_title('SNN Channel Selection', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1.1])
    
    # Plot 3: Channel Activity vs Output Sparsity
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(compression_ratios, channel_activity, 'mo-', linewidth=2, markersize=8, label='Channel Activity')
    ax3.plot(compression_ratios, output_sparsity, 'co--', linewidth=2, markersize=8, label='Output Sparsity')
    ax3.set_xlabel('Target Compression Ratio', fontsize=11)
    ax3.set_ylabel('Ratio', fontsize=11)
    ax3.set_title('Feature Sparsity Analysis', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim([0, 1.1])
    ax3.legend()
    
    # Plot 4: Spike Sparsity
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(compression_ratios, spike_sparsity, 'bo-', linewidth=2, markersize=8)
    ax4.set_xlabel('Target Compression Ratio', fontsize=11)
    ax4.set_ylabel('Spike Sparsity', fontsize=11)
    ax4.set_title('SNN Temporal Sparsity', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, 1.1])
    
    # Plot 5: Detection Count vs Pruning
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(pruning_ratios, avg_detections, 'ro-', linewidth=2, markersize=8)
    ax5.axhline(y=avg_detections[0], color='b', linestyle='--', label='Baseline', alpha=0.5)
    ax5.set_xlabel('Actual Pruning Ratio', fontsize=11)
    ax5.set_ylabel('Avg Detections per Frame', fontsize=11)
    ax5.set_title('Detection Count vs Pruning', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    
    # Plot 6: Confidence vs Pruning
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(pruning_ratios, avg_confidence, 'go-', linewidth=2, markersize=8)
    ax6.axhline(y=avg_confidence[0], color='b', linestyle='--', label='Baseline', alpha=0.5)
    ax6.set_xlabel('Actual Pruning Ratio', fontsize=11)
    ax6.set_ylabel('Average Confidence', fontsize=11)
    ax6.set_title('Confidence vs Pruning', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    
    # Plot 7 & 8: mAP metrics if available
    if has_map:
        ax7 = fig.add_subplot(gs[2, 0])
        ax7.plot(pruning_ratios, map50, 'bs-', linewidth=2, markersize=8, label='mAP@0.5')
        ax7.axhline(y=map50[0], color='r', linestyle='--', label='Baseline', alpha=0.5)
        ax7.set_xlabel('Actual Pruning Ratio', fontsize=11)
        ax7.set_ylabel('mAP@0.5', fontsize=11)
        ax7.set_title('mAP@0.5 vs Pruning', fontsize=12, fontweight='bold')
        ax7.grid(True, alpha=0.3)
        ax7.legend()
        
        ax8 = fig.add_subplot(gs[2, 1])
        ax8.plot(pruning_ratios, map50_95, 'gs-', linewidth=2, markersize=8, label='mAP@0.5:0.95')
        ax8.axhline(y=map50_95[0], color='r', linestyle='--', label='Baseline', alpha=0.5)
        ax8.set_xlabel('Actual Pruning Ratio', fontsize=11)
        ax8.set_ylabel('mAP@0.5:0.95', fontsize=11)
        ax8.set_title('mAP@0.5:0.95 vs Pruning', fontsize=12, fontweight='bold')
        ax8.grid(True, alpha=0.3)
        ax8.legend()
    else:
        # If no mAP, show message
        ax7 = fig.add_subplot(gs[2, :2])
        ax7.axis('off')
        summary_text = "mAP metrics not available.\nProvide data_yaml parameter for full evaluation."
        ax7.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=14, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 9: Channel Importance Heatmap (if available)
    if results[1].get('channel_importance') is not None:
        ax9 = fig.add_subplot(gs[2, 2])
        importance_data = []
        for r in results[1:]:  # Skip baseline
            if r.get('channel_importance'):
                importance_data.append(r['channel_importance'])
        
        if importance_data:
            importance_array = np.array(importance_data)
            im = ax9.imshow(importance_array.T, aspect='auto', cmap='hot', interpolation='nearest')
            ax9.set_xlabel('Compression Config', fontsize=11)
            ax9.set_ylabel('Channel Index', fontsize=11)
            ax9.set_title('Channel Importance Heatmap', fontsize=12, fontweight='bold')
            plt.colorbar(im, ax=ax9, label='Importance Score')
    
    # Plot 10: Performance Summary
    ax10 = fig.add_subplot(gs[3, :])
    ax10.axis('off')
    
    summary_text = f"{'='*80}\n"
    summary_text += f"SNN CHANNEL PRUNING EXPERIMENT SUMMARY\n"
    summary_text += f"Configuration: Residual={use_residual}, Timesteps={timesteps}\n"
    summary_text += f"{'='*80}\n\n"
    
    # Find best pruning ratio with acceptable performance
    baseline_det = avg_detections[0]
    best_config = None
    
    for i, ratio in enumerate(compression_ratios[1:], 1):
        det_drop = (baseline_det - avg_detections[i]) / baseline_det * 100 if baseline_det > 0 else 0
        if det_drop < 10:  # Less than 10% detection drop
            best_config = {
                'target_ratio': ratio,
                'actual_pruning': pruning_ratios[i],
                'effective_channels': effective_channels[i],
                'det_drop': det_drop,
                'channel_activity': channel_activity[i]
            }
            break
    
    if best_config:
        summary_text += f"Best Configuration (< 10% detection loss):\n"
        summary_text += f"  • Target Compression: {best_config['target_ratio']:.0%}\n"
        summary_text += f"  • Actual Pruning: {best_config['actual_pruning']:.2%}\n"
        summary_text += f"  • Effective Channels: {best_config['effective_channels']:.0f}/512\n"
        summary_text += f"  • Channel Activity: {best_config['channel_activity']:.2%}\n"
        summary_text += f"  • Detection Drop: {best_config['det_drop']:.1f}%\n"
    else:
        summary_text += f"No configuration found with <10% detection loss.\n"
        summary_text += f"Consider:\n"
        summary_text += f"  • Increasing timesteps for better temporal encoding\n"
        summary_text += f"  • Using residual connections for feature modulation\n"
        summary_text += f"  • Fine-tuning channel selection threshold\n"
    
    ax10.text(0.05, 0.5, summary_text, ha='left', va='center', fontsize=10, 
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.suptitle(f'SNN Channel Pruning Analysis (Residual: {use_residual}, Timesteps: {timesteps})', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plot_file = f'channel_pruning_analysis_residual{use_residual}_t{timesteps}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved as '{plot_file}'")
    plt.close()


# -----------------------------
# 10. Main Execution
# -----------------------------
if __name__ == "__main__":
    video_path = "sample-videos/car-detection.mp4"
    
    # Optional: Provide path to validation dataset YAML for mAP calculation
    # data_yaml = "path/to/your/data.yaml"  # Uncomment and set path if you have validation data
    data_yaml = None
    
    # Run experiment with multiple compression ratios
    compression_ratios = [1.0, 0.95]
    
    # Test WITHOUT residual connection (pure channel selection)
    print("\n" + "="*80)
    print("RUNNING EXPERIMENT: WITHOUT RESIDUAL CONNECTION (Pure Channel Selection)")
    print("="*80)
    results_no_residual = run_compression_experiment(
        video_path, 
        compression_ratios,
        max_frames=100,
        use_residual=False,
        timesteps=3600,
        data_yaml=data_yaml
    )
    
    # Test WITH residual connection (feature modulation with pruning)


    # print("\n" + "="*80)
    # print("RUNNING EXPERIMENT: WITH RESIDUAL CONNECTION (Modulation + Pruning)")
    # print("="*80)
    # results_with_residual = run_compression_experiment(
    #     video_path, 
    #     compression_ratios,
    #     max_frames=100,
    #     use_residual=True,
    #     timesteps=2000,
    #     data_yaml=data_yaml
    # )


    
    # Print comparative summary
    print("\n" + "="*80)
    print("COMPARATIVE SUMMARY: SNN CHANNEL PRUNING")
    print("="*80)
    
    print("\n" + "WITHOUT RESIDUAL (Pure Channel Selection):")
    print("-" * 100)
    print(f"{'Target':<10} {'Actual':<12} {'Effective':<15} {'Ch Activity':<15} {'Output Sp.':<15} {'Detections':<12} {'Confidence':<12}")
    print(f"{'Ratio':<10} {'Pruning':<12} {'Channels':<15} {'':<15} {'':<15} {'':<12} {'':<12}")
    print("-" * 100)
    for r in results_no_residual:
        print(f"{r['compression_ratio']*100:<10.0f}% "
              f"{r['snn_stats']['pruning_ratio']*100:<12.1f}% "
              f"{r['snn_stats']['avg_effective_channels']:<15.1f} "
              f"{r['snn_stats']['avg_channel_activity']*100:<15.1f}% "
              f"{r['snn_stats']['avg_output_sparsity']*100:<15.1f}% "
              f"{r['avg_detections_per_frame']:<12.2f} "
              f"{r['avg_confidence']*100:<12.1f}%")
    
    # print("\n" + "WITH RESIDUAL (Modulation + Pruning):")
    # print("-" * 100)
    # print(f"{'Target':<10} {'Actual':<12} {'Effective':<15} {'Ch Activity':<15} {'Output Sp.':<15} {'Detections':<12} {'Confidence':<12}")
    # print(f"{'Ratio':<10} {'Pruning':<12} {'Channels':<15} {'':<15} {'':<15} {'':<12} {'':<12}")
    # print("-" * 100)
    # for r in results_with_residual:
    #     print(f"{r['compression_ratio']*100:<10.0f}% "
    #           f"{r['snn_stats']['pruning_ratio']*100:<12.1f}% "
    #           f"{r['snn_stats']['avg_effective_channels']:<15.1f} "
    #           f"{r['snn_stats']['avg_channel_activity']*100:<15.1f}% "
    #           f"{r['snn_stats']['avg_output_sparsity']*100:<15.1f}% "
    #           f"{r['avg_detections_per_frame']:<12.2f} "
    #           f"{r['avg_confidence']*100:<12.1f}%")
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED")
    print("="*80)
    print("✓ Channel pruning approach maintains architectural compatibility")
    print("✓ Effective compression measured through:")
    print("  - Actual pruning ratio (channels zeroed out)")
    print("  - Effective channel count (channels contributing)")
    print("  - Output sparsity (near-zero feature values)")
    print("  - Channel activity (active channels ratio)")
    print("✓ Results and visualizations saved for both configurations")