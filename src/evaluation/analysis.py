import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel, SDPBackend
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from src.config import VISUALIZATIONS_DIR, STATS_DIR

def analyze_model_complexity(model, input_res=(1, 224, 224), device='cuda'):
    """
    Analyze model complexity. Returns (macs, params) or (None, None) on failure.

    MACs are counted with PyTorch's FlopCounterMode: convolutions, linear layers
    and the matrix products inside attention. Element-wise operations,
    normalization and pooling are not counted. thop is not used because it
    reports nothing for nn.MultiheadAttention.
    """
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        model = model.to(device).eval()
        dummy_input = torch.randn(1, *input_res).to(device)

        # Fused attention kernels hide their matrix products from the counter
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            model(dummy_input)
        macs = counter.get_total_flops() // 2  # the counter reports 2 FLOPs per MAC

        params = sum(p.numel() for p in model.parameters())

        return macs, params
    except Exception as e:
        print(f"Complexity analysis failed for {model.__class__.__name__}: {e}")
        return None, None
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)

def compare_efficiency(models_dict, device='cuda'):
    """
    Compare multiple models efficiency with VERTICAL bar chart.
    models_dict: {'ModelName': (model_instance, input_channels)}
    """
    results = []
    print("\nComparing Efficiency across models...")
    
    for name, (model, in_channels) in models_dict.items():
        input_res = (in_channels, 224, 224)
        macs, params = analyze_model_complexity(model, input_res=input_res, device=device)
        if macs is not None:
            results.append({
                'Model': name,
                'GFLOPs': macs / 1e9,
                'Params_M': params / 1e6
            })
            print(f"  {name}: {macs/1e9:.2f} GFLOPs, {params/1e6:.1f}M params")
    
    if not results:
        print("No models analyzed successfully.")
        return None
        
    df = pd.DataFrame(results)
    # Round to 2 decimal places for cleaner output
    df['GFLOPs'] = df['GFLOPs'].round(3)
    df['Params_M'] = df['Params_M'].round(3)
    # Sort by GFLOPs for the first chart
    df_flops = df.sort_values(by='GFLOPs', ascending=True).reset_index(drop=True)
    # Sort by Params for the second chart
    df_params = df.sort_values(by='Params_M', ascending=True).reset_index(drop=True)
    df.to_csv(os.path.join(STATS_DIR, "efficiency_comparison.csv"), index=False)
    
    # Get Hybrid as baseline
    hybrid_row = df[df['Model'] == 'Hybrid']
    baseline_flops = hybrid_row['GFLOPs'].values[0] if not hybrid_row.empty else df['GFLOPs'].min()
    baseline_params = hybrid_row['Params_M'].values[0] if not hybrid_row.empty else df['Params_M'].min()
    
    # Create two horizontal bar charts (one below the other)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
    plt.rcParams.update({'font.size': 14})
    
    def get_color(model_name):
        if 'Hybrid' in model_name or 'Tiny' in model_name:
            return 'limegreen'
        elif 'Mobile' in model_name:
            return 'orange'
        else:
            return 'dodgerblue'
            
    # Chart 1: GFLOPs
    df_flops = df.sort_values(by='GFLOPs', ascending=True).reset_index(drop=True)
    colors1 = [get_color(name) for name in df_flops['Model']]
    bars1 = ax1.barh(df_flops['Model'], df_flops['GFLOPs'], color=colors1, edgecolor='black')
    ax1.set_xlabel('GFLOPs (lower is better)', fontsize=14)
    ax1.set_title('Computational Cost (GFLOPs)', fontsize=16, fontweight='bold')
    ax1.grid(True, axis='x', linestyle='--', alpha=0.7)
    
    # Add values at the end of bars
    for bar in bars1:
        width = bar.get_width()
        ax1.text(width + (df_flops['GFLOPs'].max() * 0.01), bar.get_y() + bar.get_height()/2, 
                 f'{width:.3f}', ha='left', va='center', fontsize=12)

    # Chart 2: Parameters
    df_params = df.sort_values(by='Params_M', ascending=True).reset_index(drop=True)
    colors2 = [get_color(name) for name in df_params['Model']]
    bars2 = ax2.barh(df_params['Model'], df_params['Params_M'], color=colors2, edgecolor='black')
    ax2.set_xlabel('Parameters (Millions, lower is better)', fontsize=14)
    ax2.set_title('Parameter Count (Millions)', fontsize=16, fontweight='bold')
    ax2.grid(True, axis='x', linestyle='--', alpha=0.7)
    
    # Add values at the end of bars
    for bar in bars2:
        width = bar.get_width()
        ax2.text(width + (df_params['Params_M'].max() * 0.01), bar.get_y() + bar.get_height()/2, 
                 f'{width:.3f}M', ha='left', va='center', fontsize=12)

    # Create a custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='limegreen', edgecolor='black', label='Our Hybrid Models'),
        Patch(facecolor='orange', edgecolor='black', label='Mobile Baselines'),
        Patch(facecolor='dodgerblue', edgecolor='black', label='Standard Baselines')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3, fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, "efficiency_comparison.png"), dpi=150, bbox_inches='tight')
    print(f"Efficiency chart saved to {VISUALIZATIONS_DIR}/efficiency_comparison.png")
    plt.close()
    return df

def benchmark_all_models(device='cuda', num_runs=100, batch_size=1):
    """
    Benchmark all models for inference time and memory footprint.
    Includes GPU warmup for consistent measurements and CPU benchmarks for edge deployment.
    Returns a DataFrame with results for each model.
    """
    import time
    import tempfile
    from src.models.hybrid import HybridTumorClassifier, TinyHybrid
    from src.models.ablation import get_ablation_model
    from src.models.baselines import get_baselines
    
    print("\n" + "="*70)
    print("BENCHMARKING ALL MODELS: Inference Time & Memory Footprint")
    print("="*70)
    
    # =========================================================================
    # GPU WARMUP - Run a dummy model first to initialize CUDA properly
    # This ensures consistent memory measurements for all subsequent models
    # =========================================================================
    if device == 'cuda' and torch.cuda.is_available():
        print("\n[Warmup] Initializing CUDA context...")
        warmup_model = TinyHybrid(num_classes=4).to(device)
        warmup_input = torch.randn(1, 1, 224, 224).to(device)
        for _ in range(20):
            with torch.no_grad():
                _ = warmup_model(warmup_input)
        torch.cuda.synchronize()
        del warmup_model, warmup_input
        torch.cuda.empty_cache()
        # Reset stats AFTER warmup
        torch.cuda.reset_peak_memory_stats(device)
        print("[Warmup] CUDA context initialized.\n")
    
    results = []
    
    # Define all models to benchmark (matching Table 5.1 in paper)
    models_config = {}
    
    # Custom models (1 channel)
    models_config['TinyHybrid'] = (lambda: TinyHybrid(num_classes=4), 1)
    models_config['Tiny: No All Attn'] = (lambda: get_ablation_model('Tiny: No All Attn', num_classes=4), 1)
    models_config['Hybrid'] = (lambda: HybridTumorClassifier(num_classes=4), 1)
    models_config['Hybrid: Optimized'] = (lambda: get_ablation_model('Hybrid: Optimized', num_classes=4), 1)
    
    # Add baselines dynamically (3 channels) - use actual names from get_baselines()
    baselines = get_baselines(num_classes=4)
    for baseline_name in baselines.keys():
        # Create lambda with proper closure to avoid late binding issues
        models_config[baseline_name] = (lambda n=baseline_name: get_baselines(num_classes=4)[n], 3)
    
    for name, (model_fn, in_channels) in models_config.items():
        print(f"\nBenchmarking {name}...")
        
        try:
            # Create model on GPU first
            model = model_fn().to(device)
            model.eval()
            
            # 1. Model file size (save to temp file and measure)
            with tempfile.NamedTemporaryFile(suffix='.pth', delete=True) as f:
                torch.save(model.state_dict(), f.name)
                file_size_mb = os.path.getsize(f.name) / (1024 * 1024)
            
            # 2. GPU memory footprint (with fresh reset)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
            
            dummy_input = torch.randn(batch_size, in_channels, 224, 224).to(device)
            
            # Forward pass to allocate memory
            with torch.no_grad():
                _ = model(dummy_input)
            torch.cuda.synchronize()
            
            gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            
            # 3. GPU Inference time (warmup + measurement)
            for _ in range(10):
                with torch.no_grad():
                    _ = model(dummy_input)
            torch.cuda.synchronize()
            
            gpu_times = []
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.no_grad():
                    _ = model(dummy_input)
                torch.cuda.synchronize()
                end = time.perf_counter()
                gpu_times.append((end - start) * 1000)
            
            avg_gpu_time = np.mean(gpu_times)
            
            # 4. CPU Inference time (for edge deployment)
            model_cpu = model.cpu()
            dummy_input_cpu = torch.randn(batch_size, in_channels, 224, 224)
            
            # CPU warmup
            for _ in range(5):
                with torch.no_grad():
                    _ = model_cpu(dummy_input_cpu)
            
            cpu_times = []
            cpu_runs = min(num_runs, 20)  # Fewer runs for CPU (slower)
            for _ in range(cpu_runs):
                start = time.perf_counter()
                with torch.no_grad():
                    _ = model_cpu(dummy_input_cpu)
                end = time.perf_counter()
                cpu_times.append((end - start) * 1000)
            
            avg_cpu_time = np.mean(cpu_times)
            
            # 5. Get MACs and params
            model_gpu = model_fn().to(device)
            macs, params = analyze_model_complexity(model_gpu, input_res=(in_channels, 224, 224), device=device)
            gflops = macs / 1e9 if macs else None
            params_m = params / 1e6 if params else None
            del model_gpu
            
            results.append({
                'Model': name,
                'Params (M)': round(params_m, 3) if params_m else None,
                'GFLOPs': round(gflops, 3) if gflops else None,
                'GPU Inf (ms)': round(avg_gpu_time, 2),
                'CPU Inf (ms)': round(avg_cpu_time, 1),
                'GPU Mem (MB)': round(gpu_memory_mb, 1),
                'File Size (MB)': round(file_size_mb, 2),
            })
            
            print(f"  ✓ GPU: {avg_gpu_time:.2f}ms | CPU: {avg_cpu_time:.1f}ms | Mem: {gpu_memory_mb:.1f}MB | File: {file_size_mb:.2f}MB")
            
            # Cleanup
            del model, model_cpu
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            results.append({
                'Model': name,
                'Params (M)': None,
                'GFLOPs': None,
                'GPU Inf (ms)': None,
                'CPU Inf (ms)': None,
                'GPU Mem (MB)': None,
                'File Size (MB)': None,
            })
    
    # Create DataFrame and save
    df = pd.DataFrame(results)
    
    # Sort by GPU inference time
    df = df.sort_values('GPU Inf (ms)', ascending=True, na_position='last')
    
    # Save to CSV
    output_path = os.path.join(STATS_DIR, "benchmark_results.csv")
    df.to_csv(output_path, index=False)
    
    # Print formatted table
    print("\n" + "="*80)
    print("BENCHMARK RESULTS (sorted by GPU inference time)")
    print("="*80)
    print(df.to_string(index=False))
    print(f"\nResults saved to: {output_path}")
    
    # Print edge deployment summary
    print("\n" + "-"*40)
    print("EDGE DEPLOYMENT SUMMARY (CPU inference)")
    print("-"*40)
    df_sorted_cpu = df.sort_values('CPU Inf (ms)', ascending=True, na_position='last')
    print(df_sorted_cpu[['Model', 'Params (M)', 'CPU Inf (ms)', 'File Size (MB)']].to_string(index=False))
    
    return df


def analyze_probability_distribution(model, test_loader, device, class_names):
    """Analyze the probability distribution of predictions."""
    print("Analyzing Probability Distributions...")
    model.eval()
    
    all_probs, all_preds, all_labels = [], [], []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            all_probs.append(probabilities.cpu().numpy())
            all_preds.append(probabilities.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    entropy = -np.sum(all_probs * np.log(all_probs + 1e-8), axis=1)
    max_probs = all_probs.max(axis=1)
    correct_mask = all_preds == all_labels
    
    fig = plt.figure(figsize=(16, 8))
    
    # 1. Confidence Distribution
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(max_probs, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(max_probs.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {max_probs.mean():.2f}')
    ax1.set_xlabel('Confidence')
    ax1.set_title('Prediction Confidence Distribution')
    ax1.legend()
    
    # 2. Entropy
    ax2 = plt.subplot(2, 3, 2)
    ax2.hist(entropy, bins=30, color='coral', edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Entropy')
    ax2.set_title('Prediction Entropy (Lower=Better)')
    
    # 3. Accuracy by Class
    ax3 = plt.subplot(2, 3, 3)
    class_accs = []
    for i, name in enumerate(class_names):
        mask = all_labels == i
        if mask.sum() > 0:
            class_accs.append((all_preds[mask] == all_labels[mask]).mean())
        else:
            class_accs.append(0)
    bars = ax3.bar(class_names, class_accs, color=plt.cm.Set3(np.linspace(0, 1, len(class_names))), edgecolor='black')
    ax3.set_ylim(0, 1)
    ax3.set_title('Accuracy per Class')
    for bar, acc in zip(bars, class_accs):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{acc:.0%}', ha='center')
    
    # 4. Summary Stats
    ax4 = plt.subplot(2, 3, 4)
    ax4.axis('off')
    stats_text = f"Overall Accuracy: {correct_mask.mean()*100:.1f}%\n"
    stats_text += f"Total Samples: {len(all_labels)}\n"
    stats_text += f"Mean Confidence: {max_probs.mean():.3f}\n"
    stats_text += f"Mean Entropy: {entropy.mean():.3f}"
    ax4.text(0.5, 0.5, stats_text, ha='center', va='center', fontsize=14, 
             bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('Probability Distribution Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, "probability_analysis.png"), dpi=150)
    plt.close()
