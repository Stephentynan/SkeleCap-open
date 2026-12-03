# Model card: SkeleCap-open (base pose model)

**Status: no weights released yet.** Fields marked "no estimate" are unknown until training and evaluation are done.

## Model
- Task: 2D and 3D keypoint estimation from a single image crop, for people and other body plans.
- Architecture: DINOv3 ViT-L/16 backbone, deconvolution neck, per-keypoint tokens, SimCC x/y heads, depth bins,
  visibility, per-keypoint uncertainty, body-plan embedding. See `pose/model.py`.
- Input: a person or animal crop; reference size 384 x 512 (24 x 32 patches).
- Output: per-keypoint coordinates, depth, visibility and uncertainty, in the model family's local keypoint order.

## Intended use
Assisting animators and developers who need skeletons from video. It does not generate artwork.

## Training data
Openly licensed datasets whose licences allow commercial use, plus our own labelled Blender renders. Summary and sources:
[DATA_CARD.md](DATA_CARD.md).

## Evaluation
Planned: held-out real footage, per body plan and visual style, compared with MediaPipe. Results: no estimate yet.

## Limits
- Not trained or evaluated on every species or art style; accuracy will vary by body plan and style.
- Not for safety-critical, medical or surveillance use.
- Use of the weights is subject to the DINOv3 License, including its trade-control and no-military-use terms.

## Licence
Code: Apache-2.0. Weights (when released): DINOv3 License. Built with DINOv3.
