# 13-view loading-bay image evaluation

Run on Linux with Blender 4.5.9 on `PATH`. Use Python 3.12, the CPU builds of torch 2.5.1 and torchvision 0.20.1, `lpips==0.1.4`, and the image-processing package versions in `results.json`. The `lpips` package includes the learned `weights/v0.1/squeeze.pth` calibration layers. Place the official torchvision `squeezenet1_1-b8a52dc0.pth` in `$TORCH_HOME/hub/checkpoints/` for offline use. `environment` records SHA-256 for both weight files. Use a fresh process for each run.

```sh
python evaluate.py --submission "$SUBMISSION_DIR" --task "$TASK_DIR" --output results.json
```

`--submission` contains `scene.blend` and `coordinate_transform.json`. `--task` contains `inputs.json`, `images/` and `cameras/`. The output filename is relative to the current directory unless an absolute path is supplied. The evaluator binds itself and its Blender child to at most two CPUs from the caller's affinity mask. Torch uses one compute thread and one interop thread.

## Controlled rendering and calibration

The evaluator opens the saved scene with automatic Python execution disabled and runs its own Blender helper. It selects each canonical camera at frame 1 and renders temporary RGB PNGs using Cycles on CPU with 16 samples, seed 42, fixed sampling and denoising. Render width is 384 pixels. Height is rounded from the reference aspect ratio, giving 384 × 256 for all thirteen views. The scene supplies its materials, illumination, color management and compositor. The scorer ignores submission PNGs and the submission's Python renderer.

For each saved camera, the helper obtains Blender's evaluated projection matrix, including the scene pixel aspect ratio. It compares the resulting pixel-space K to the reference K scaled by the exact width and height ratios. It converts the supplied OpenCV camera orientation to Blender axes and transforms the reference position using the declared dataset-to-scene similarity. The three acceptance limits are 0.5 pixels in any K entry, 2 mm in camera-center distance, and 0.05 degrees of angular error. Failure aborts the run. The reference SHA-256, native dimensions, image pairing and undistorted model are checked. Evaluation uses the complete frame, with OpenCV area downsampling and EXIF rotation disabled.

## Reference controls and scoring

Edge-SSIM uses 8-bit grayscale, 5 × 5 Gaussian smoothing (sigma 1.2), 3 × 3 Sobel gradient magnitude clipped to [0,255], and Gaussian local SSIM (sigma 1.5, data range 255, population covariance). Larger values indicate closer alignment. LPIPS uses the official SqueezeNet v0.1 model in evaluation mode on RGB scaled to [-1,1]. Smaller distances indicate closer perceptual appearance.

For each view and each metric, compute the full-credit anchor `F` between the reference and its quality-85 JPEG round trip at evaluation resolution. Compute the zero-credit anchor `Z` as the median of its 12 raw comparisons against every other reference view. This allows small encoding changes at full credit and sets zero at the typical mismatch from a different camera in the same room. The normalized value is `clip((raw - Z) / (F - Z), 0, 1)` for both metrics. The denominator's sign accounts for LPIPS direction. Identity and a 5% horizontal translation with reflected padding are diagnostic controls. All endpoints are independent of the submitted scene. These anchors express an engineering scoring choice specific to this reference set.

Take the arithmetic mean inside each region and sum those means using the six fixed weights in `config.json`. `checks.edge.normalized` and `checks.lpips.normalized` each multiply by six for D2 points. `weighted_raw` is a descriptive weighted mean before normalization. `views` contains raw values, anchors, diagnostics, normalized values, hashes and camera errors. The aggregate evaluator supplies the separate Gemini score.
