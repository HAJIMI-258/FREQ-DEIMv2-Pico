# FREQ-DEIMv2-Pico

FREQ-DEIMv2-Pico is a lightweight grapevine disease detector that uses frequency-adaptive encoding and query enhancement.

## Data

| Dataset | Training images | Validation images | Category IDs in order from 0 |
| --- | ---: | ---: | --- |
| [NCHU-D5](https://aidata.nchu.edu.tw/smarter/dataset/smarter_04_g14088_0_grap_20230118_img1_g14088) | 1,080 | 308 | Black pox, powdery mildew, rust, downy mildew, Pierce's disease |
| [Downy/Powdery 2022](https://doi.org/10.17632/5c8h6sh495.1) | 710 | 347 | Powdery mildew, downy mildew |

Use COCO bounding boxes with zero-based category IDs. NCHU-D5 uses whole-leaf annotations. Downy/Powdery uses symptom regions and the 2022 structured split. Keep negative images in the image list with no annotations.

## Training

Use Python 3.10 or 3.11 and a CUDA GPU with BF16 support. Set `COCO_WEIGHTS` to the local path of the [DEIMv2-Pico COCO checkpoint](https://github.com/Intellindust-AI-Lab/DEIMv2).

```bash
pip install -r requirements.txt
mkdir -p data
ln -s /path/to/clean_v2 data/clean_v2
export COCO_WEIGHTS=/path/to/pico_coco.pth
```

Each dataset directory contains COCO annotations in `annotations/instances_train.json` and `annotations/instances_val.json`. Image paths are relative to the dataset directory.

### NCHU-D5

```bash
python tools/prepare_cache.py nchu
python train.py -c configs/nchu.yml -t "$COCO_WEIGHTS"
```

### Downy/Powdery 2022

```bash
python tools/prepare_cache.py downy
python train.py -c configs/downy.yml -t "$COCO_WEIGHTS"
```

| Dataset directory | Validation metric | Trained weights |
| --- | --- | --- |
| NCHU_D5 | AP50:95 | [NCHU-D5](weights/NCHU-D5_FREQ-DEIMv2-Pico.pth) |
| DownyPowdery_2022 | AP50 | [Downy/Powdery](weights/Downy-Powdery_FREQ-DEIMv2-Pico.pth) |

## Loading weights

Each file contains the EMA parameters used for validation under the key `model`.

```python
import torch
from engine.core import YAMLConfig

cfg = YAMLConfig("configs/nchu.yml")
cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
model = cfg.model
weights = torch.load("weights/NCHU-D5_FREQ-DEIMv2-Pico.pth",
                     map_location="cpu", weights_only=True)
model.load_state_dict(weights["model"], strict=True)
model.eval()
```

## License

The [DEIMv2 license](LICENSE.md) permits non-commercial use. Changes to the [upstream code](https://github.com/Intellindust-AI-Lab/DEIMv2) cover frequency-adaptive encoding, image-conditioned prototype classification, visibility-gated query compensation, box-aware CutMix and the training configurations for both datasets.
