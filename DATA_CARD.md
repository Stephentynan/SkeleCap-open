# Data card: SkeleCap-open

**Status: training has not started; this describes the plan and the sources approved so far.**

## What the model is trained on
1. Openly licensed public datasets whose licences allow commercial use (for example CC0, CC BY, MIT). Every source and its
   licence is listed in the public credits file:
   https://github.com/stephentynan/SkeleCap/blob/main/DATA_CREDITS.md
2. Our own scenes rendered in Blender from openly licensed characters and motion, with exact labels.
3. Data that its owners have agreed in writing to let us use. Each licence is kept on file. Owners are credited only if
   they ask.

## What it is not trained on
- Data under non-commercial terms, unless its owner gave written permission.
- Data under share-alike terms: that data is used only in the separate hosted commercial layer, never in this model.

## Processing
Images are cropped around each subject. Keypoints from different datasets are mapped into one shared keypoint
definition, with per-source masks for keypoints a source does not label. Details of filtering and balancing: no estimate
yet; they will be written here with the first release.

## Redistribution
Training datasets are not redistributed. See https://github.com/stephentynan/SkeleCap/blob/main/DATA_POLICY.md

## People in the data
Where data shows real people, we follow the consent terms it was collected under. We do not try to identify anyone.
