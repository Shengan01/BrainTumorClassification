"""Command-line entry point: python main.py --mode <mode> [--model NAME] [--epochs N] [--batch_size N].

Each --mode runs one function below (see MODES at the end of the file). Models are named as in
the results tables: "Hybrid", "TinyHybrid", an ablation such as "Tiny: No Transformer"
(src/models/ablation.py) or a pretrained baseline such as "MobileNetV3" (src/models/baselines.py).
Checkpoints are saved as experiments/models/<name>_model.pth (best CV fold).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch

from src.config import (DEVICE, CLASS_NAMES, EXPERIMENTS_DIR, N_FOLDS,
                        EPOCHS_CUSTOM, EPOCHS_PRETRAINED, LR_CUSTOM, LR_PRETRAINED,
                        PATIENCE_CUSTOM, PATIENCE_PRETRAINED, set_seed)
from src.data.dataset import get_data_path, get_dataloaders, get_datasets
from src.models.hybrid import HybridTumorClassifier, TinyHybrid
from src.models.ablation import get_ablation_model, ABLATION_NAMES
from src.models.baselines import get_baselines
from src.training.trainer import train_model
from src.evaluation.metrics import test_and_report
from src.evaluation.analysis import (analyze_model_complexity, analyze_probability_distribution,
                                     compare_efficiency, benchmark_all_models)
from src.evaluation.performance import measure_model_metrics
from src.evaluation.stats import compare_models
from src.visualization.plots import plot_confusion_matrix, create_architecture_diagram
from src.visualization.eda import imshow_samples, plot_class_distribution

NUM_CLASSES = len(CLASS_NAMES)
CUSTOM_MODELS = {"Hybrid": HybridTumorClassifier, "TinyHybrid": TinyHybrid}


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------

def is_custom(name):
    """Hybrid, TinyHybrid and their ablations: grayscale input, trained from scratch."""
    return name in CUSTOM_MODELS or name in ABLATION_NAMES


def build_custom(name):
    if name in CUSTOM_MODELS:
        return CUSTOM_MODELS[name](num_classes=NUM_CLASSES)
    return get_ablation_model(name, num_classes=NUM_CLASSES)


def build_baseline(name):
    baselines = get_baselines(num_classes=NUM_CLASSES)
    if name not in baselines:
        raise ValueError(f"Unknown model: {name}. Use Hybrid, TinyHybrid, an ablation or one of {list(baselines)}")
    return baselines[name]


def safe_name(name):
    return name.lower().replace(" ", "_")


def checkpoint_path(name, allow_last=False):
    """Best CV fold (<name>_model.pth); with allow_last, else the trainer's last save (<name>.pth)."""
    best = os.path.join(EXPERIMENTS_DIR, f"{safe_name(name)}_model.pth")
    last = os.path.join(EXPERIMENTS_DIR, f"{safe_name(name)}.pth")
    if os.path.exists(best):
        return best
    if allow_last and os.path.exists(last):
        return last
    return None


def load_checkpoint(model, path):
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model


def test_loader_for(channels, batch_size):
    """The (unshuffled) test set, grayscale for the custom models or RGB for the baselines."""
    _, _, test_ds = get_datasets(get_data_path(), channels=channels)
    return get_dataloaders(test_ds, test_ds, test_ds, batch_size=batch_size)[2]


def evaluate_on_test(model, test_loader, name):
    """Evaluate one model on the test set and save its confusion matrix."""
    print(f"Evaluating {name} on Test Set...")
    acc, _, auc, cm, _ = test_and_report(model, test_loader, DEVICE, CLASS_NAMES)
    plot_confusion_matrix(cm, CLASS_NAMES, model_name=name, accuracy=acc, auc=auc)
    print(f"  {name}: Test Acc={acc:.4f}, AUC={auc:.4f}")
    return {'Model': name, 'Test_Accuracy': acc, 'Test_AUC': auc}


def evaluate_checkpoint(name, build, test_loader, allow_last=False):
    """Load the saved weights of `name`, if any, and evaluate them. Returns a result row or None."""
    path = checkpoint_path(name, allow_last)
    if path is None:
        return None
    model = None
    try:
        model = load_checkpoint(build(), path)
        return evaluate_on_test(model, test_loader, name)
    except RuntimeError:
        print(f"  Skipping {name}: incompatible weights (architecture mismatch)")
        return None
    finally:
        del model
        torch.cuda.empty_cache()


def cross_validate(name, build, train_ds, epochs, lr, patience, batch_size):
    """K-fold CV on the training split.

    Saves the best fold's weights as <name>_model.pth and the best validation accuracy of
    each fold as cv_results_<name>.pkl (read by --mode compare).
    """
    from sklearn.model_selection import KFold
    from torch.utils.data import Subset

    indices, base_dataset = train_ds.indices, train_ds.dataset
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_results, best_acc, best_weights = [], 0.0, None
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n--- CV Fold {fold+1}/{N_FOLDS} for {name} ---")
        t_data = Subset(base_dataset, [indices[i] for i in train_idx])
        v_data = Subset(base_dataset, [indices[i] for i in val_idx])
        t_loader, v_loader, _ = get_dataloaders(t_data, v_data, v_data, batch_size=batch_size)

        model = build().to(DEVICE)
        model, stats = train_model(model, t_loader, v_loader, DEVICE, name=f"{name}_Fold{fold}",
                                   epochs=epochs, lr=lr, patience=patience)
        fold_acc = max(stats['val_acc'])
        fold_results.append(fold_acc)
        if fold_acc > best_acc:
            best_acc = fold_acc
            best_weights = model.state_dict().copy()

    print(f"CV Results ({name}): {fold_results}, Mean: {np.mean(fold_results):.4f}")
    if best_weights is not None:
        path = os.path.join(EXPERIMENTS_DIR, f"{safe_name(name)}_model.pth")
        torch.save(best_weights, path)
        print(f"Best fold model saved to {path}")
    torch.save({name: fold_results}, os.path.join(EXPERIMENTS_DIR, f"cv_results_{safe_name(name)}.pkl"))
    return fold_results


def load_cv_results():
    results = {}
    for f in glob.glob(os.path.join(EXPERIMENTS_DIR, "cv_results_*.pkl")):
        results.update(torch.load(f))
    return results


def efficiency_models():
    """Every model with its number of input channels, for the efficiency comparison."""
    all_models = {name: (m, 3) for name, m in get_baselines(num_classes=NUM_CLASSES).items()}
    all_models['Hybrid'] = (HybridTumorClassifier(num_classes=NUM_CLASSES), 1)
    all_models['TinyHybrid'] = (TinyHybrid(num_classes=NUM_CLASSES), 1)
    return all_models


# ----------------------------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------------------------

def run_train(args):
    """Train Hybrid once on the fixed train/val split, then evaluate it on the test set."""
    train_ds, val_ds, test_ds = get_datasets(get_data_path())
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size)
    model = HybridTumorClassifier(num_classes=NUM_CLASSES).to(DEVICE)
    model, _ = train_model(model, train_loader, val_loader, DEVICE, name="Hybrid",
                           epochs=args.epochs or EPOCHS_CUSTOM, lr=LR_CUSTOM, patience=PATIENCE_CUSTOM)
    evaluate_on_test(model, test_loader, "Hybrid")


def run_cv(args):
    """Cross-validate one model (--model)."""
    name = args.model
    if is_custom(name):
        build, channels = (lambda: build_custom(name)), 1
        epochs, lr, patience = args.epochs or EPOCHS_CUSTOM, LR_CUSTOM, PATIENCE_CUSTOM
    else:
        build, channels = (lambda: build_baseline(name)), 3
        epochs, lr, patience = args.epochs or EPOCHS_PRETRAINED, LR_PRETRAINED, PATIENCE_PRETRAINED
    train_ds, _, _ = get_datasets(get_data_path(), channels=channels)
    cross_validate(name, build, train_ds, epochs, lr, patience, args.batch_size)


def run_baselines(args):
    """Fine-tune every pretrained baseline once and evaluate it on the test set."""
    train_ds, val_ds, test_ds = get_datasets(get_data_path(), channels=3)
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size)
    results = []
    for name, model in get_baselines(num_classes=NUM_CLASSES).items():
        print(f"\n--- Baseline: {name} ---")
        model, _ = train_model(model.to(DEVICE), train_loader, val_loader, DEVICE, name=name,
                               epochs=args.epochs or EPOCHS_PRETRAINED, lr=LR_PRETRAINED, patience=PATIENCE_PRETRAINED)
        results.append(evaluate_on_test(model, test_loader, name))
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(os.path.join(EXPERIMENTS_DIR, "baselines_test_results.csv"), index=False)


def run_ablation(args):
    """Train every ablation once on the fixed split and evaluate it on the test set."""
    train_ds, val_ds, test_ds = get_datasets(get_data_path())
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size)
    results = []
    for name in ABLATION_NAMES:
        print(f"\n--- Ablation: {name} ---")
        model = get_ablation_model(name, num_classes=NUM_CLASSES).to(DEVICE)
        model, _ = train_model(model, train_loader, val_loader, DEVICE, name=name,
                               epochs=args.epochs or EPOCHS_CUSTOM, lr=LR_CUSTOM, patience=PATIENCE_CUSTOM)
        results.append(evaluate_on_test(model, test_loader, name))
    pd.DataFrame(results).to_csv(os.path.join(EXPERIMENTS_DIR, "ablation_test_results.csv"), index=False)


def run_test(args):
    """Evaluate every saved checkpoint on the test set (experiments/models/all_test_results.csv)."""
    loader_1ch = test_loader_for(1, args.batch_size)
    loader_3ch = test_loader_for(3, args.batch_size)

    results = []
    for name in list(CUSTOM_MODELS) + ABLATION_NAMES:
        allow_last = name in ABLATION_NAMES
        results.append(evaluate_checkpoint(name, lambda: build_custom(name), loader_1ch, allow_last))
    for name, model in get_baselines(num_classes=NUM_CLASSES).items():
        results.append(evaluate_checkpoint(name, lambda: model, loader_3ch, allow_last=True))

    results = [r for r in results if r is not None]
    if results:
        pd.DataFrame(results).to_csv(os.path.join(EXPERIMENTS_DIR, "all_test_results.csv"), index=False)
        print("\nAll results saved to experiments/all_test_results.csv")


def run_pipeline(args):
    """The full run: EDA, CV of every model, test evaluation, statistics, figures, efficiency."""
    from src.visualization.plots import display_predictions_with_probabilities, plot_final_results_table

    print("=" * 60)
    print("STARTING FULL PIPELINE WITH CV (Overnight Run)")
    print("=" * 60)

    print("\n[1/7] Running EDA...")
    data_path = get_data_path()
    train_ds, val_ds, test_ds = get_datasets(data_path)
    train_loader, _, test_loader = get_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size)
    imshow_samples(train_loader, title="Pipeline_Train_Samples")
    plot_class_distribution(train_ds, val_ds, test_ds, CLASS_NAMES)

    print("\n[2/7] Cross-Validation for Hybrid-based models...")
    custom_names = list(CUSTOM_MODELS) + ABLATION_NAMES
    train_ds_1ch, _, _ = get_datasets(data_path, channels=1)
    for name in custom_names:
        cross_validate(name, lambda n=name: build_custom(n), train_ds_1ch,
                       args.epochs or EPOCHS_CUSTOM, LR_CUSTOM, PATIENCE_CUSTOM, args.batch_size)

    print("\n[3/7] Cross-Validation for Baselines...")
    train_ds_3ch, _, _ = get_datasets(data_path, channels=3)
    baseline_names = list(get_baselines(num_classes=NUM_CLASSES))
    for name in baseline_names:
        cross_validate(name, lambda n=name: build_baseline(n), train_ds_3ch,
                       EPOCHS_PRETRAINED, LR_PRETRAINED, PATIENCE_PRETRAINED, args.batch_size)

    print("\n[4/7] Final Test Evaluation...")
    loader_1ch = test_loader_for(1, args.batch_size)
    loader_3ch = test_loader_for(3, args.batch_size)
    final_results = [evaluate_checkpoint(n, lambda n=n: build_custom(n), loader_1ch) for n in custom_names]
    final_results += [evaluate_checkpoint(n, lambda n=n: build_baseline(n), loader_3ch) for n in baseline_names]
    plot_final_results_table([r for r in final_results if r is not None])

    print("\n[5/7] Statistical Comparison...")
    all_cv_results = load_cv_results()
    if len(all_cv_results) >= 2:
        compare_models(all_cv_results)

    print("\n[6/7] Generating Visualizations...")
    create_architecture_diagram()
    model = load_checkpoint(HybridTumorClassifier(num_classes=NUM_CLASSES), checkpoint_path("Hybrid"))
    analyze_probability_distribution(model, test_loader, DEVICE, CLASS_NAMES)
    display_predictions_with_probabilities(model, test_loader, DEVICE, CLASS_NAMES)

    print("\n[7/7] Efficiency Comparison...")
    compare_efficiency(efficiency_models(), device=DEVICE)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)


def run_visualize(args):
    """Interpretability figures: TinyHybrid attention maps, ablation comparison, DenseNet, ViT."""
    from src.evaluation.interpretability import (
        gradcam_captum, integrated_gradients_captum, occlusion_sensitivity, analyze_with_shap,
        visualize_ablation_comparison, hybrid_attention_map, hybrid_attention_compact
    )

    print("Generating Architecture Diagram...")
    create_architecture_diagram()
    loader_1ch = test_loader_for(1, batch_size=4)

    path = checkpoint_path("TinyHybrid")
    if path:
        print("\n--- TinyHybrid Model (Hybrid Attention) ---")
        model = load_checkpoint(TinyHybrid(num_classes=NUM_CLASSES), path)
        methods = [
            ("4-row", hybrid_attention_map),        # image, CNN features, SmoothGrad, Transformer rollout
            ("Compact", hybrid_attention_compact),  # one row: the combined map only
            ("SHAP", analyze_with_shap),
            ("IG", integrated_gradients_captum),
            ("Occlusion", occlusion_sensitivity),
        ]
        for label, method in methods:
            try:
                method(model, loader_1ch, DEVICE, CLASS_NAMES, model_name="TinyHybrid")
            except Exception as e:
                print(f"TinyHybrid {label} failed: {e}")

    print("\n--- Ablation Model Comparison ---")
    try:
        visualize_ablation_comparison(loader_1ch, DEVICE, CLASS_NAMES, EXPERIMENTS_DIR)
    except Exception as e:
        print(f"Ablation comparison failed: {e}")
        import traceback
        traceback.print_exc()

    path = checkpoint_path("DenseNet121")
    if path:
        print("\n--- DenseNet121 (GradCAM) ---")  # GradCAM suits a pure CNN
        model = load_checkpoint(build_baseline("DenseNet121"), path)
        try:
            target_layer = model.features.denseblock4.denselayer16.conv2  # last conv of the last dense block
            gradcam_captum(model, test_loader_for(3, batch_size=4), DEVICE, CLASS_NAMES,
                           model_name="DenseNet121", target_layer=target_layer)
        except Exception as e:
            print(f"DenseNet GradCAM failed: {e}")

    path = checkpoint_path("ViT")
    if path:
        print("\n--- ViT (Integrated Gradients) ---")  # gradients suit a Transformer better than GradCAM
        model = load_checkpoint(build_baseline("ViT"), path)
        try:
            integrated_gradients_captum(model, test_loader_for(3, batch_size=4), DEVICE, CLASS_NAMES, model_name="ViT")
        except Exception as e:
            print(f"ViT visualization failed: {e}")


def run_analyze(args):
    """Hybrid complexity and confidence analysis, then the efficiency comparison of all models."""
    path = checkpoint_path("Hybrid")
    if path:
        model = load_checkpoint(HybridTumorClassifier(num_classes=NUM_CLASSES), path)
        analyze_model_complexity(model, input_res=(1, 224, 224))
        analyze_probability_distribution(model, test_loader_for(1, batch_size=32), DEVICE, CLASS_NAMES)

    print("\nRunning Efficiency Comparison...")
    compare_efficiency(efficiency_models(), device=DEVICE)


def run_profile(args):
    measure_model_metrics(lambda: HybridTumorClassifier(num_classes=NUM_CLASSES), DEVICE)


def run_benchmark(args):
    """Inference time and memory of every model."""
    print("Running comprehensive benchmark for all models...")
    benchmark_all_models(device=DEVICE, num_runs=100, batch_size=1)


def run_eda(args):
    train_ds, val_ds, test_ds = get_datasets(get_data_path())
    train_loader, _, _ = get_dataloaders(train_ds, val_ds, test_ds, batch_size=32)
    print("Generating EDA plots...")
    imshow_samples(train_loader, title="Train_Samples")
    plot_class_distribution(train_ds, val_ds, test_ds, CLASS_NAMES)
    print("EDA plots saved to visualizations/")


def run_compare(args):
    """Statistical comparison of every model that has CV results."""
    all_results = load_cv_results()
    if not all_results:
        print("No CV results found. Run --mode cv --model [Name] first.")
    elif len(all_results) < 2:
        print(f"Found {len(all_results)} models ({list(all_results)}). Need at least 2 for comparison.")
        print("Run CV for more models: python main.py --mode cv --model MobileNetV3")
    else:
        compare_models(all_results)


def evaluate_three_class(model, loader):
    """Accuracy and macro one-vs-rest AUC on a dataset without the 'No Tumor' class.

    Only the Glioma (0), Meningioma (1) and Pituitary (3) logits are kept; they become labels 0, 1, 2.
    """
    from sklearn.metrics import roc_auc_score

    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))[:, [0, 1, 3]]
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(torch.softmax(logits, dim=1).cpu().numpy())

    accuracy = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    try:
        auc = roc_auc_score(np.array(all_labels), np.array(all_probs), multi_class='ovr', average='macro')
    except Exception as e:
        print(f"    AUC calculation failed: {e}")
        auc = 0.0
    return accuracy, auc


def run_cross_eval(args):
    """Evaluate the trained models on an independent dataset (Bangladesh Brain Cancer MRI)."""
    from torchvision import transforms
    from src.data.dataset import get_bangladesh_data_path, BangladeshDataset

    print("=" * 60)
    print("CROSS-DATASET EVALUATION")
    print("=" * 60)

    print("\nLoading trained models...")
    candidates = [(n, lambda n=n: build_custom(n)) for n in ["Hybrid", "TinyHybrid", "Hybrid: Optimized", "Tiny: No All Attn"]]
    candidates += [(n, lambda m=m: m) for n, m in get_baselines(num_classes=NUM_CLASSES).items()]
    models_to_eval = {}
    for name, build in candidates:
        path = checkpoint_path(name)
        if path:
            try:
                models_to_eval[name] = load_checkpoint(build(), path)
                print(f"  Loaded {name}")
            except Exception as e:
                print(f"  Failed to load {name}: {e}")
    if not models_to_eval:
        print("No trained models found! Run --mode pipeline first.")
        return

    # 6,056 images of 3 tumor types: brain_glioma, brain_menin, brain_tumor (pituitary).
    print("\n--- Evaluating on Bangladesh Brain Cancer MRI Dataset (3-class: Glioma, Meningioma, Pituitary) ---")
    data_path = get_bangladesh_data_path()
    if data_path is None:
        print("  Failed to download Bangladesh dataset, skipping...")
        return

    # The same preprocessing as the test transforms of the training data.
    transform_1ch = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    transform_3ch = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        ds_1ch = BangladeshDataset(data_path, transform=transform_1ch)
        loader_1ch = get_dataloaders(ds_1ch, ds_1ch, ds_1ch, batch_size=args.batch_size)[2]
        print(f"  Dataset classes: {ds_1ch.classes}")
        print(f"  Total images: {len(ds_1ch)}")
    except Exception as e:
        print(f"  Error loading 1-channel data: {e}")
        import traceback
        traceback.print_exc()
        return
    try:
        ds_3ch = BangladeshDataset(data_path, transform=transform_3ch)
        loader_3ch = get_dataloaders(ds_3ch, ds_3ch, ds_3ch, batch_size=args.batch_size)[2]
    except Exception:
        loader_3ch = None

    results = []
    for name, model in models_to_eval.items():
        loader = loader_1ch if is_custom(name) else loader_3ch
        if loader is None:
            continue
        try:
            accuracy, auc = evaluate_three_class(model, loader)
        except Exception as e:
            print(f"  {name} failed: {e}")
            continue
        print(f"  {name}: Accuracy={accuracy:.4f}, AUC={auc:.4f}")
        results.append({'Dataset': 'Bangladesh', 'Model': name, 'Accuracy': accuracy, 'AUC': auc})

    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(EXPERIMENTS_DIR, "cross_eval_bangladesh_results.csv"), index=False)
        print("\n" + "=" * 60)
        print("CROSS-DATASET EVALUATION RESULTS (3-CLASS TUMOR TYPES)")
        print("=" * 60)
        print(df.to_string(index=False))
        print(f"\nResults saved to {EXPERIMENTS_DIR}/cross_eval_bangladesh_results.csv")


MODES = {
    "train": run_train,
    "cv": run_cv,
    "ablation": run_ablation,
    "visualize": run_visualize,
    "analyze": run_analyze,
    "baselines": run_baselines,
    "compare": run_compare,
    "profile": run_profile,
    "benchmark": run_benchmark,
    "eda": run_eda,
    "pipeline": run_pipeline,
    "test": run_test,
    "cross_eval": run_cross_eval,
}


def main():
    parser = argparse.ArgumentParser(description="Brain tumor MRI classification: Hybrid / TinyHybrid and baselines")
    parser.add_argument("--mode", type=str, required=True, choices=list(MODES))
    parser.add_argument("--model", type=str, default="Hybrid", help="Model name (for --mode cv)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    set_seed()  # before any model is created, so runs are reproducible
    print(f"Running in {args.mode} mode on {DEVICE}")
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
