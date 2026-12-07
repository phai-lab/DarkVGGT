# Dataset preparation

Run from the repository root. Every dataset is written to `dataset/<name>`, where training and evaluation read it;
our train/test splits are in `splits/`. `--lingbot-path` is a clone of
[LingBot-Depth](https://github.com/Robbyant/lingbot-depth), which densifies the training depth (GPU).

```bash
pip install -r training/dataset_preparation/requirements_data.txt
```

## ViViD++

```bash
python training/dataset_preparation/download_mirrors.py vivid
```

Our processed datasets are available here: [indoor](https://huggingface.co/datasets/mskweon/vivid_indoor),
[outdoor](https://huggingface.co/datasets/mskweon/vivid_outdoor). For the official bags, please request them from the
[ViViD++ authors](https://forms.gle/o1boKS4LL6jzCR137).

## STheReO

```bash
python training/dataset_preparation/preprocess_sthereo.py --data-dir <sequences> --lingbot-path <lingbot-depth>
```

`<sequences>` holds one folder per sequence from the [official download page](https://sites.google.com/view/rpmsthereo/download).

## Dark3R (v1.0)

```bash
python training/dataset_preparation/preprocess_dark3r.py --data-dir <release> --fetch --thermal-root <pseudo-thermal frames>
```

`--fetch` downloads the [official release](https://github.com/andrewyguo/Dark3R) into `<release>`. Dark3R has no
thermal camera: `<pseudo-thermal frames>` holds [ThermalGen](https://github.com/arplaboratory/ThermalGen) frames as
`<scene_id>/<stem>.png`.

## OdomBeyondVision Handheld (v1.1)

```bash
python training/dataset_preparation/preprocess_obv.py --data-dir <Handheld> --lingbot-path <lingbot-depth>
```

`<Handheld>` holds the `Rosbags/Handheld/*.bag` and `Rosbags/Handheld/gt/gt_*.bag` files of the
[OdomBeyondVision Google Drive](https://drive.google.com/drive/folders/1cJ4w3Dj21EMIox2ZSx7TSdzflxNHhTVL) in one folder.
