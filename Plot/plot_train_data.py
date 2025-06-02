import re
import matplotlib.pyplot as plt
import os

def extract_metrics_from_file(filepath):
    train_losses = []
    val_metrics = []

    with open(filepath, 'r') as f:
        for line in f:
            # Match: Train Loss: 7.0130 | Val Metric: 0.9671
            match = re.search(r"Train Loss:\s*([0-9.]+)\s*\|\s*Val Metric:\s*([0-9.]+)", line)
            if match:
                train_loss = float(match.group(1))
                val_metric = float(match.group(2))
                train_losses.append(train_loss)
                val_metrics.append(val_metric)

    return train_losses, val_metrics


def save_combined_plot(all_train_losses, all_val_metrics, file_labels, dataset_name):
    plt.figure(figsize=(14, 5))

    # Subplot 1: Training Loss
    plt.subplot(1, 2, 1)
    for i, losses in enumerate(all_train_losses):
        plt.plot(range(1, len(losses) + 1), losses, label=f'{file_labels[i]}')
    plt.title(f'Training Loss - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Subplot 2: Validation Metric
    plt.subplot(1, 2, 2)
    for i, metrics in enumerate(all_val_metrics):
        plt.plot(range(1, len(metrics) + 1), metrics, label=f'{file_labels[i]}')
    plt.title(f'Validation Metric - {dataset_name}')
    plt.xlabel('Epoch')
    if dataset_name == "OPV2V":
        plt.ylabel('AP@0.5')
    elif dataset_name == "V2X-Real":
        plt.ylabel('mAP@0.3')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"train_val_comparison_{dataset_name}.png")
    plt.close()


if __name__ == "__main__":
    dataset = "OPV2V"
    #dataset = "V2X-Real"
    log_files = [
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/Single_Agent_rt-detr.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/PerceptNet-V2X_rt-detr.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/Single_Agent_yolo12.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/PerceptNet-V2X_yolo12.txt"
        # Add more files if needed
    ]

    all_train_losses = []
    all_val_metrics = []
    file_labels = []

    for filepath in log_files:
        if os.path.exists(filepath):
            train_losses, val_metrics = extract_metrics_from_file(filepath)
            print(f"Extracted {len(train_losses)} training losses and {len(val_metrics)} validation metrics from {filepath}")
            all_train_losses.append(train_losses)
            all_val_metrics.append(val_metrics)
            clean_label = os.path.splitext(os.path.basename(filepath))[0]
            file_labels.append(clean_label)
        else:
            print(f"File not found: {filepath}")

    save_combined_plot(all_train_losses, all_val_metrics, file_labels, dataset)