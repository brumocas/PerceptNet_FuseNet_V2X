# PerceptNet-V2X & FuseNet-V2X

This repository contains implementations of **PerceptNet-V2X** and **FuseNet-V2X**, two advanced models for collaborative perception in vehicle-to-everything (V2X) scenarios.

<img src="image_1.gif" width="400"> | <img src="image_2.gif" width="400">

## Usage

1. **Clone the repository:**
    ```bash
    git clone https://github.com/brumocas/PerceptNet_FuseNet_V2X.git
    cd PerceptNet_FuseNet_V2X/
    ```

2. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3. **Navigate to the dataset directory:**
    ```bash
    cd Architectures_OPV2V_V2X-R/
    ```
    *(Or use `Architectures_V2X_Real/` as appropriate.)*

4. **Train the model:**
    ```bash
    python train.py --config hypes_yaml/PerceptNet_V2X_single_agent.yaml
    ```

5. **Evaluate the model:**
    ```bash
    python eval_ap.py --config hypes_yaml/PerceptNet_V2X_single_agent.yaml --weights runs/perceptnet_single_agent_rt-detr_1.pth
    ```

6. **Run inference:**
    ```bash
    python inference.py --config hypes_yaml/PerceptNet_V2X_single_agent.yaml --weights runs/perceptnet_single_agent_rt-detr_1.pth
    ```

## Datasets

- **OPV2V:** [Download here](https://mobility-lab.seas.ucla.edu/opv2v/)
- **V2X-R:** [Download here](https://huggingface.co/datasets/hx24/V2X-R/tree/main)
- **V2X-Real:** [Download here](https://mobility-lab.seas.ucla.edu/v2x-real/)

## Pretrained Weights

- **OPV2V & V2X-R Weights:** [Google Drive Link](https://drive.google.com/drive/folders/1-02O9W1m0tmL8c68UAwmVB8KM7XKVIWk?usp=sharing)
- **V2X-Real Weights:** [Google Drive Link](https://drive.google.com/drive/folders/1Z5aIspiTocHR1vpXUUjiUKfmA32MphAV?usp=sharing)

## Citation

If you use this code, please cite the corresponding papers:

```
@ARTICLE{11214316,
  author={Costa, Bruno Torres and Pereira, Celso and Maykol Pinto, Andry},
  journal={IEEE Access}, 
  title={PerceptNet-V2X: Perception Network for Vehicle to Everything Scenarios in Autonomous Driving}, 
  year={2025},
  volume={13},
  number={},
  pages={182645-182660},
  keywords={Collaboration;Detectors;Three-dimensional displays;Point cloud compression;Computer architecture;Real-time systems;Accuracy;Autonomous vehicles;Robustness;Benchmark testing;Collaborative perception;autonomous driving;deep learning;information fusion;object detection},
  doi={10.1109/ACCESS.2025.3624285}}
```