# Deeplearning NYCU AI

This repository contains coursework and experiments for NYCU Deep Learning(2025 spring).

## Project overview
This is my NYCU Deep Learning (Spring 2025) project repository. It includes homework implementations, experiment notebooks, reports, and competition results across computer vision, NLP, and reinforcement learning.

## Lab coverage
- `HW1-HW2`: course fundamentals and practice exercises.
- `HW3`: flower classification.
- `HW4`: semantic segmentation on BCSS.
- `HW5`: object detection on Pascal VOC.
- `HW6`: text summarization with Seq2Seq models.
- `HW7`: image generation.
- `HW8`: Super Mario World reinforcement learning competition.

## Leaderboard ranking
| Lab | Ranking |
| --- | --- |
| Lab3 flower classification | 3/32 |
| Lab4 Semantic Segmentation on BCSS  | 7/32 |
| Lab5 Object Detection on Pascal VOC | 1/32 |
| Lab6 Text Summarization with Seq2Seq Model | 6/38 |
| Lab7 Image Generation  | 9/32 |
| Lab8 Super Mario World RL Competition | 4/44 |

## Directory layout
- `HW1` to `HW8`: homework code, notebooks, and reports.
- `docs/REPO_STRUCTURE.md`: quick index of the cleaned project layout.
- `scripts/cleanup_ignored.sh`: helper script to preview/apply cleanup for ignored artifacts.

## Git policy in this repo
To keep GitHub pushes stable and lightweight:
- Keep source files only (`.py`, `.ipynb`, small `.csv`, docs).
- Exclude model weights, checkpoints, training runs, local datasets, and archives.

The ignore rules are defined in `.gitignore`.

## Cleanup helper
Preview what will be removed:
```bash
bash scripts/cleanup_ignored.sh
```

Apply cleanup:
```bash
bash scripts/cleanup_ignored.sh apply
```

## If you need to version large files
Use Git LFS for selected files, for example:
```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
```

## Recommended push workflow
```bash
git status
git add .
git commit -m "chore: organize repository for GitHub push"
git push origin main
```
