# Task 5: Neural Style Transfer

PyTorch implementation of **Neural Style Transfer** (*A Neural Algorithm of Artistic Style*, Gatys et al., 2015) using a frozen pre-trained **VGG19** feature extractor (`torchvision.models.vgg19`), Gram-matrix style representations, and Total Variation regularization.

## Folder Structure

```text
.
├── data/
│   ├── content/
│   │   ├── observatory_mountain.png   # Content scene 1
│   │   └── harbor_lighthouse.png      # Content scene 2
│   └── style/
│       ├── starry_swirl_impasto.png   # Cobalt & gold swirling impasto brushstrokes
│       └── cubist_stained_glass.png   # Bold geometric stained-glass mosaic
├── src/
│   ├── __init__.py
│   ├── prepare_styles.py              # Asset generator for content & style canvases
│   ├── style_transfer.py              # VGG19 extractor, Gram matrices, TV loss & Adam optimization
│   └── run_experiments.py             # Runs style-transfer pairings & builds comparison grids
├── tests/
│   └── test_task5.py                  # Unit tests for Gram matrix, TV loss, VGG19 layers, image I/O
├── outputs/
│   ├── style_transfer_comparison.png  # Content | Style | Stylized Output comparison
│   ├── style_transfer_progression.png # Step 0 -> 60 -> 140 -> 220 optimization progression
│   ├── stylized_observatory.png       # Stylized Observatory output
│   ├── stylized_lighthouse.png        # Stylized Lighthouse output
│   └── style_transfer_metrics.json    # Loss curves & experiment metadata
├── Task_5_Neural_Style_Transfer.ipynb
├── requirements.txt
└── README.md
```

## Architecture & Objective

- **Feature Extractor (`VGG19FeatureExtractor`)**: Frozen ImageNet-pretrained `VGG19` trimmed through `conv5_1` (`29` feature layers), normalizing inputs with ImageNet mean/std.
- **Content Loss**: Mean squared error at `conv4_2` (`content_weight = 1.0`).
- **Style Loss**: Mean squared error between normalized Gram matrices $G_{ij} = \frac{1}{C \cdot H \cdot W} \sum_k F_{ik} F_{jk}$ across `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1` (`style_weight = 1e5`).
- **Total Variation Regularization**: Anisotropic L1 spatial smoothness penalty (`tv_weight = 10.0`).

### Observed Optimization Results (`288×288`, `220` Adam steps, `lr=0.03`)

| Experiment | Initial Total Loss (Step 1) | Final Total Loss (Step 220) | Final Style Loss | Runtime (CPU) |
| --- | ---: | ---: | ---: | ---: |
| `observatory_x_starry_impasto` | `12508.73` | `117.85` | `0.000420` | `111.10s` |
| `lighthouse_x_stained_glass` | `27256.45` | `587.74` | `0.002949` | `106.03s` |

## Visual Results

- **Style Transfer Comparison (`outputs/style_transfer_comparison.png`)**:
  ![Style Transfer Comparison](outputs/style_transfer_comparison.png)
- **Optimization Progression (`outputs/style_transfer_progression.png`)**:
  ![Style Transfer Progression](outputs/style_transfer_progression.png)

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run both Neural Style Transfer experiments:**
   ```bash
   python src/run_experiments.py --max-size 288 --steps 220 --style-weight 100000 --tv-weight 10.0
   ```

3. **Apply style transfer to any custom content & style image pair:**
   ```bash
   python src/style_transfer.py --content path/to/content.jpg --style path/to/style.jpg --output outputs/custom_stylized.png --steps 250
   ```

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
