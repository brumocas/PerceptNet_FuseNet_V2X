# PerceptNet-V2X & FuseNet-V2X

This repository contains implementations of **PerceptNet-V2X** and **FuseNet-V2X**, two advanced models for collaborative perception in vehicle-to-everything (V2X) scenarios.

<img src="image_1.gif" width="400">  <img src="image_2.gif" width="400">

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

## Trained Weights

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

```
@InProceedings{10.1007/978-3-032-30156-7_13,
author="Torres Costa, Bruno
and Pereira, Celso
and Pinto, Andry Maykol",
editor="Pinto, V{\'i}tor H.
and Lima, Jos{\'e}
and Dias, Andr{\'e}
and Ferre, Manuel",
title="FuseNet-V2X:A Collaborative Perception Architecture for Autonomous Driving Scenarios",
booktitle="ROBOT 2025: Advances in Robotics",
year="2027",
publisher="Springer Nature Switzerland",
address="Cham",
pages="176--191",
abstract="Collaborative perception has emerged as a promising approach to address the limitations of single-agent sensing in autonomous driving (AD), particularly in scenarios involving occlusions and limited sensor range. This work presents FuseNet-V2X, a lightweight and real-time early collaboration framework for 2D object detection in vehicle-to-everything (V2X) settings. FuseNet-V2X employs a Bird's Eye View (BEV) representation to project 3D point clouds into compact 2D grids, facilitating efficient and spatially consistent feature fusion among Connected and Automated Vehicles (CAVs). The architecture is modular and designed for plug-and-play compatibility with modern 2D object detectors such as YOLO, offering both flexibility and practicality. Additionally, this work studies the impact of using BEV and Range View (RV) representations in early collaboration scenarios, providing insights into their respective advantages and trade-offs. Experimental results on the OPV2V dataset demonstrate that FuseNet-V2X achieves an Average Precision (AP) of 92.66{\%} at an Intersection over Union (IoU) threshold of 0.5, surpassing prior early fusion methods by nearly 4{\%}. Similarly, on the V2X-R dataset under standard LiDAR sensing conditions, FuseNet-V2X achieves 92.46{\%} AP@0.5, reflecting an approximate improvement of 3{\%} over existing approaches. Furthermore, FuseNet-V2X maintains real-time performance, with inference latency of 20.17 ms on a standard NVIDIA GeForce RTX 4050 Laptop GPU. These results indicate that FuseNet-V2X holds strong potential for scalable deployment in real-world AD systems. Code at: https://github.com/brumocas/PerceptNet{\_}FuseNet{\_}V2X.",
isbn="978-3-032-30156-7"
}
```
