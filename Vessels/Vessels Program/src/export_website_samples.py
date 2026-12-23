from __future__ import annotations

import argparse

import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import torchvision.transforms as T


MODEL_PATH = "models/unet_best.pt"
THRESHOLD = 0.5
IMAGE_SIZE = 256


#--------------------------------------
# Unet Stuff
#--------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=64):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base*2)
        self.enc3 = DoubleConv(base*2, base*4)
        self.enc4 = DoubleConv(base*4, base*8)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(base*8, base*16)

        self.up4 = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4 = DoubleConv(base*16, base*8)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = DoubleConv(base*8, base*4)

        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = DoubleConv(base*4, base*2)

        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = DoubleConv(base*2, base)

        self.head = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.head(d1)  # logits (no sigmoid here)

#---------------------------------------
# Send Data to the dashboard
#---------------------------------------
def send_progress(current, total):

    print(
        json.dumps({
            "current": current,
            "total": total
        }),
        flush=True
    )

def to_display_img(x):
    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    )[:, None, None]

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]

    x = (x.cpu() * std + mean).clamp(0, 1)

    return (
        x.permute(1, 2, 0).numpy() * 255
    ).astype(np.uint8)


def dice_iou(pred, gt, eps=1e-7):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    dice = (
        2 * intersection + eps
    ) / (
        pred.sum() + gt.sum() + eps
    )

    iou = (
        intersection + eps
    ) / (
        union + eps
    )

    return float(dice), float(iou)


def binary_png(mask):
    return Image.fromarray(
        mask.astype(np.uint8) * 255,
        mode="L",
    )


def make_error_overlay(original, pred, gt, alpha=180):
    """
    TP = green
    FP = blue
    FN = red
    """

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    base = Image.fromarray(original).convert("RGBA")

    overlay = np.zeros(
        (gt.shape[0], gt.shape[1], 4),
        dtype=np.uint8,
    )

    # TP = green
    overlay[tp] = [0, 255, 0, alpha]

    # FP = blue
    overlay[fp] = [0, 0, 255, alpha]

    # FN = red
    overlay[fn] = [255, 0, 0, alpha]

    overlay_img = Image.fromarray(
        overlay,
        mode="RGBA",
    )

    return Image.alpha_composite(
        base,
        overlay_img,
    )

def get_image(imagePath):
    normalize = T.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
    resize_img = T.Resize(
            (256, 256),
            interpolation=T.InterpolationMode.BILINEAR,
        )   


    pilImage = Image.open(imagePath).convert("RGB")
    pilImage = resize_img(pilImage)
    pilImage = TF.to_tensor(pilImage)
    pilImage = normalize(pilImage)

    return pilImage


@torch.no_grad()
def main():

    # implement arguments for input folders and output folders
    parser = argparse.ArgumentParser(
        description="Evaluate VesselSeg U-Net predictions."
        )

    parser.add_argument(
        "--input",
        required=True,
        default="website_samples",
        help="Path to input folder",
        )
    parser.add_argument(
        "--output",
        required=True,
        default="website_samples",
        help="Path to output folder",
        )

    args = parser.parse_args()


    # -----------------------------------------
    # Device
    # -----------------------------------------

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Device: {device}")

    # -----------------------------------------
    # Dataset
    # -----------------------------------------

    inputDir = Path(args.input)

    # -----------------------------------------
    # Model
    # -----------------------------------------

    model = UNet(
        in_channels=3,
        out_channels=1,
        base=64,
    ).to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    print(f"Loaded: {MODEL_PATH}")

    # -----------------------------------------
    # Output
    # -----------------------------------------

    OUTPUT_DIR = Path(args.output)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------
    # Process selected samples
    # -----------------------------------------
    imageAmount = 0;
    for image in inputDir.iterdir():
        imageAmount += 1
    # for category, wanted_sample_id in SAMPLES.items():
    for index, image in enumerate(inputDir.iterdir(), start=1):
        
        print()
        print(
            f"image: "
            f"{image}"
        )

        # -------------------------------------
        # Dataset image + GT
        # -------------------------------------

        x = get_image(image)


        original_256 = to_display_img(x)

        # -------------------------------------
        # Prediction
        # -------------------------------------

        logits = model(
            x.unsqueeze(0).to(device)
        )[0, 0]

        probability = (
            torch.sigmoid(logits)
            .cpu()
            .numpy()
        )

        pred = probability >= THRESHOLD

        # -------------------------------------
        # Directory
        # -------------------------------------

        sample_dir = (
            OUTPUT_DIR
        )

        sample_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # -------------------------------------
        # Save model-sized original
        # -------------------------------------

        imageResizeName = image.stem + "_resize.png"

        Image.fromarray(
            original_256
        ).save(
            sample_dir / imageResizeName
        )

        # -------------------------------------
        # Copy FULL resolution original
        # -------------------------------------

        raw_path = image

        if raw_path.exists():
            extension = raw_path.suffix.lower()

            print(
                f"  Full image: {raw_path}"
            )

        else:
            print(
                f"  WARNING: full image not found: "
                f"{raw_path}"
            )

        # -------------------------------------
        # Save masks
        # -------------------------------------

        # binary_png(gt).save(
        #     sample_dir / "ground_truth.png"
        # )

        maskName = image.stem + "_AI.png"

        binary_png(pred).save(
            sample_dir / maskName
        )

        # -------------------------------------
        # Probability map
        # -------------------------------------

        # prob_img = (
        #     np.clip(
        #         probability,
        #         0,
        #         1,
        #     ) * 255
        # ).astype(np.uint8)

        # Image.fromarray(
        #     prob_img,
        #     mode="L",
        # ).save(
        #     sample_dir / "probability.png"
        # )

        # -------------------------------------
        # Error overlay
        # -------------------------------------

        # error_overlay = make_error_overlay(
        #     original_256,
        #     pred,
        #     gt,
        # )

        # error_overlay.save(
        #     sample_dir / "error_overlay.png"
        # )

        # -------------------------------------
        # Metrics file
        # -------------------------------------
        
        # with open(
        #     sample_dir / "metrics.txt",
        #     "w",
        # ) as f:

        #     f.write(
        #         f"ISIC ID: {isic_id}\n"
        #     )

        #     f.write(
        #         f"Sample ID: "
        #         f"{wanted_sample_id}\n"
        #     )

        #     f.write(
        #         f"Threshold: {THRESHOLD}\n"
        #     )

        #     f.write(
        #         f"Dice: {dice:.6f}\n"
        #     )

        #     f.write(
        #         f"IoU: {iou:.6f}\n"
        #     )

        send_progress(index, imageAmount)
            
    print()
    print(
        f"Finished. Samples saved to: "
        f"{OUTPUT_DIR.resolve()}"
    )
    print(
        json.dumps({
            "finished": True
        }),
        flush=True
    )


if __name__ == "__main__":
    main()


