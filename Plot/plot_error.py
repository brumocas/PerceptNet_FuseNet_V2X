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
        plt.savefig(save_path, dpi=500)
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
        'PerceptNet-V2X-YOLO12': [89.99, 89.98, 89.93, 88.77, 83.70, 78.54],
        'PerceptNet-V2X-RT-DETR': [94.92, 93.95, 93.89, 92.78, 87.85, 81.45]
    }

    single_agent_scores = {
        'Single_Agent-YOLO12': 75.02,
        'Single_Agent-RT-DETR': 79.8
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
        'PerceptNet-V2X-YOLO12': [96.68, 96.67, 95.72, 95.7, 94.29, 90.99],
        'PerceptNet-V2X-RT-DETR': [97.8, 97.8, 97.79, 97.75, 96.36, 90.87]
    }

    single_agent_scores = {
        'Single_Agent-YOLO12': 85.9,
        'Single_Agent-RT-DETR': 86.75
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

    
    #----------------- Heading scores for OPV2V dataset -----------------
    # Std error data for OPV2V dataset
    errors = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    perceptnet_scores = {
        'PerceptNet-V2X-YOLO12': [89.99, 89.98, 89.86, 86.56, 82.95, 79.39],
        'PerceptNet-V2X-RT-DETR': [94.92, 93.96, 93.86, 90.66, 87.27, 83.78]
    }

    single_agent_scores = {
        'Single_Agent-YOLO12': 75.02,
        'Single_Agent-RT-DETR': 79.8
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
        'PerceptNet-V2X-YOLO12': [96.68, 96.67, 95.72, 94.68, 92.61, 90.42],
        'PerceptNet-V2X-RT-DETR': [97.8, 97.79, 97.77, 96.70, 94.63, 92.43]
    }

    single_agent_scores = {
        'Single_Agent-YOLO12': 85.9,
        'Single_Agent-RT-DETR': 86.75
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
    