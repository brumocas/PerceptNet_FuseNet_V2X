import matplotlib.pyplot as plt
import seaborn as sns

def plot_error_vs_ap(
    dataset_name,
    errors,
    perceptnet_scores_dict,
    single_agent_baselines_dict,
    save_path=None,
    error_type='Positional error std (m)',
    metric_label='AP @ IoU 0.7'
):
    """
    Plots AP vs error curves for multiple models on a dataset using seaborn styling.
    rt-detr -> blue, yolo12 -> red
    """
    sns.set(style='whitegrid', context='talk')  # Seaborn style
    plt.figure(figsize=(12, 7))

    # Plot perceptnet model lines
    for label, ap_values in perceptnet_scores_dict.items():
        color = 'red' if 'rt-detr' in label.lower() else 'blue'
        marker = 'x' if 'rt-detr' in label.lower() else 'o'
        plt.plot(
            errors,
            ap_values,
            marker=marker,
            linestyle='-',
            linewidth=2,
            markersize=10,
            label=label,
            color=color
        )

    # Plot single-agent baselines as horizontal lines
    for label, baseline in single_agent_baselines_dict.items():
        color = 'red' if 'rt-detr' in label.lower() else 'blue'
        plt.axhline(
            y=baseline,
            linestyle='--',
            linewidth=2,
            color=color,
            label=label
        )

    # Labeling and layout
    #plt.title(f'Impact of {error_type} on {metric_label} ({dataset_name})')
    plt.xlabel(error_type)
    plt.ylabel(metric_label)
    plt.xticks(errors)
    plt.grid(True)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.xlim(min(errors), max(errors))
    plt.ylim(70, 100)  # Or adjust to your desired AP range

    if save_path:
        if not save_path.lower().endswith('.pdf'):
            save_path = save_path.rsplit('.', 1)[0] + '.pdf'
        plt.savefig(save_path, dpi=1000, format='pdf')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


# Example usage:
if __name__ == "__main__":
    #----------------- Pos Culver scores for OPV2V dataset -----------------
    # Std error data for OPV2V dataset
    errors = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    perceptnet_scores = {
        'PerceptNet-V2X-YOLOV12-X': [86.03, 86.00, 85.92, 83.70, 79.55, 74.58],
        'PerceptNet-V2X-RT-DETR-X': [87.55, 87.55, 87.38, 85.18, 81.28, 76.26]
    }

    single_agent_scores = {
        'Single_Agent-YOLOV12-X': 72.98,
        'Single_Agent-RT-DETR-X': 71.99
    }

    plot_error_vs_ap(
        dataset_name="Culver",
        errors=errors,
        perceptnet_scores_dict=perceptnet_scores,
        single_agent_baselines_dict=single_agent_scores,
        save_path='pos_error_OPV2V_Culver.png',
        error_type='Positional error std (m)',
        metric_label='AP@0.5'
    ) 

    #----------------- Pos Default scores for OPV2V dataset -----------------
    perceptnet_scores = {
        'PerceptNet-V2X-YOLOV12-X': [92.86, 91.88, 91.88, 91.86, 90.38, 86.03],
        'PerceptNet-V2X-RT-DETR-X': [95.63, 94.71, 94.68, 94.54, 92.26, 89.26]
    }

    single_agent_scores = {
        'Single_Agent-YOLOV12-X': 80.96,
        'Single_Agent-RT-DETR-X': 85.96
    }

    plot_error_vs_ap(
        dataset_name="Default",
        errors=errors,
        perceptnet_scores_dict=perceptnet_scores,
        single_agent_baselines_dict=single_agent_scores,
        save_path='pos_error_OPV2V_Default.png',
        error_type='Positional error std (m)',
        metric_label='AP@0.5'
    ) 

    
    #----------------- Heading scores for Culver dataset -----------------
    # Std error data for OPV2V dataset
    errors = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    perceptnet_scores = {
        'PerceptNet-V2X-YOLOV12-X': [86.03, 86.01, 84.81, 82.29, 78.59, 73.97],
        'PerceptNet-V2X-RT-DETR-X': [87.55, 87.48, 86.33, 84.08, 80.86, 78.41]
    }

    single_agent_scores = {
        'Single_Agent-YOLOV12-X': 72.98,
        'Single_Agent-RT-DETR-X': 71.99
    }

    plot_error_vs_ap(
        dataset_name="Culver",
        errors=errors,
        perceptnet_scores_dict=perceptnet_scores,
        single_agent_baselines_dict=single_agent_scores,
        save_path='heading_error_OPV2V_Culver.png',
        error_type='Heading error std (°)',
        metric_label='AP@0.5'
    ) 

    #----------------- Heading scores for OPV2V dataset -----------------
    perceptnet_scores = {
        'PerceptNet-V2X-YOLOV12-X': [92.86, 91.88, 91.86, 90.77, 88.62, 86.33],
        'PerceptNet-V2X-RT-DETR-X': [95.63, 95.59, 94.61, 93.50, 92.35, 90.21]
    }

    single_agent_scores = {
        'Single_Agent-YOLOV12-X': 80.96,
        'Single_Agent-RT-DETR-X': 85.96
    }

    plot_error_vs_ap(
        dataset_name="Default",
        errors=errors,
        perceptnet_scores_dict=perceptnet_scores,
        single_agent_baselines_dict=single_agent_scores,
        save_path='heading_error_OPV2V_Default.png',
        error_type='Heading error std (°)',
        metric_label='AP@0.5'
    )
    