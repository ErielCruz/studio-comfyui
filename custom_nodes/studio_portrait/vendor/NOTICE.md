# Attribution

Model architecture code is adapted from Alibaba ModelScope, commit `6ac899ed17aee369a2ed2cf9fa9655e64c40d0dd`, `modelscope/models/cv/skin_retouching/`, under Apache License 2.0. Copyright notices are retained. See LICENSE.

Changes: replace the inpainting module's absolute SDK import with a relative import; remove global warning suppression and an unused training override. Inference architecture and checkpoint keys are unchanged. Models are downloaded separately, never stored in Git. No ModelScope SDK or remote wrapper is executed.

Associated research: Lei et al., ABPN: Adaptive Blend Pyramid Network for Real-Time Local Retouching of Ultra High-Resolution Photo, CVPR 2022. The supplied blemish detector/healer and blend predictor are used conservatively; the upstream whitening operation is not used.
