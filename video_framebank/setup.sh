#!/usr/bin/env bash
# One-time setup for the frame-bank model. Run from anywhere:  bash video_framebank/setup.sh
# Clones EdgeTAM and EfficientViT at the commits we used into video_framebank/third_party/, applies our one-line
# EdgeTAM patch (needed on Apple MPS), downloads both public checkpoints, and installs Python packages into the
# active environment (Python 3.10+, PyTorch 2.3+ recommended; make a venv first).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party && cd third_party

if [ ! -d EdgeTAM ]; then
  git clone -q https://github.com/facebookresearch/EdgeTAM.git
  git -C EdgeTAM checkout -q 7711e012a30a2402c4eaab637bdb00a521302c91
  git -C EdgeTAM apply ../../edgetam_mps.patch
fi
if [ ! -d efficientvit ]; then
  git clone -q https://github.com/mit-han-lab/efficientvit.git
  git -C efficientvit checkout -q de7d7733cc0329f391b33f1f459271562ec27bd5
fi

mkdir -p EdgeTAM/checkpoints efficientvit/assets/checkpoints/efficientvit_sam
[ -f EdgeTAM/checkpoints/edgetam.pt ] || \
  curl -L --fail -o EdgeTAM/checkpoints/edgetam.pt https://huggingface.co/facebook/EdgeTAM/resolve/main/edgetam.pt
[ -f efficientvit/assets/checkpoints/efficientvit_sam/efficientvit_sam_l0.pt ] || \
  curl -L --fail -o efficientvit/assets/checkpoints/efficientvit_sam/efficientvit_sam_l0.pt \
    https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt

python -m pip install -q torch torchvision
SAM2_BUILD_CUDA=0 python -m pip install -q -e EdgeTAM   # sam2 package + hydra; no CUDA extension needed
python -m pip install -q timm einops onnx onnxsim opencv-python av pycocotools \
  "git+https://github.com/facebookresearch/segment-anything.git" \
  "git+https://github.com/davisvideochallenge/davis2017-evaluation.git"
cd .. && python -c "import sys; sys.argv=['x']; import final_eval, common; common.load_model('efficientvit-sam-l0'); print('setup ok')"
