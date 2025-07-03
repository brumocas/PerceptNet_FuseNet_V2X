import re
import matplotlib.pyplot as plt
import os

def extract_metrics_from_file(filepath):
    train_losses = []
    val_metrics = []

    with open(filepath, 'r') as f:
        for line in f:
            match = re.search(r"Train Loss:\s*([0-9.]+)\s*\|\s*Val Metric:\s*([0-9.]+)", line)
            if match:
                train_loss = float(match.group(1))
                val_metric = float(match.group(2))
                train_losses.append(train_loss)
                val_metrics.append(val_metric)

    return train_losses, val_metrics


def save_training_loss_plot(all_train_losses, file_labels, dataset_name):
    plt.figure(figsize=(7, 5))
    for i, losses in enumerate(all_train_losses):
        plt.plot(range(1, len(losses) + 1), losses, label=file_labels[i])
    #plt.title(f'Training Loss - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    #plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"train_loss_{dataset_name}.pdf")
    plt.close()


def save_validation_metric_plot(all_val_metrics, file_labels, dataset_name):
    plt.figure(figsize=(7, 5))
    for i, metrics in enumerate(all_val_metrics):
        plt.plot(range(1, len(metrics) + 1), metrics, label=file_labels[i])
    #plt.title(f'Validation Metric - {dataset_name}')
    plt.xlabel('Epoch')
    ylabel = 'AP@0.5' if dataset_name == "OPV2V" else 'mAP@0.3'
    plt.ylabel(ylabel)
    #plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"val_metric_{dataset_name}.pdf")
    plt.close()


if __name__ == "__main__":
    dataset = "OPV2V"
    #dataset = "V2X-Real"

    log_files = [
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/Single_Agent_RT-DETR-X.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/PerceptNet-V2X_RT-DETR-X.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/Single_Agent_YOLOV12-X.txt",
        f"/home/bruno/Workspace/Master/MscDissertation/Plot/logs_{dataset}/PerceptNet-V2X_YOLOV12-X.txt"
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

    save_training_loss_plot(all_train_losses, file_labels, dataset)
    save_validation_metric_plot(all_val_metrics, file_labels, dataset)