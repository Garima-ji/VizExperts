# Data

The sample data is not tracked in git (large binaries). Put it here:

```
data/
├── AI_sample_CAD/              <- extract AI_sample_CAD-*.zip here
│   ├── FG_00.png               CAD render (4032×3024)
│   ├── BG_00.png               real photo
│   ├── BG_00_TestImage.png     edited photo: top-right washer + nut removed
│   ├── BG_00_TestImage2.png    edited photo: top-right stack rotated 70.5° and re-pasted
│   ├── BG_00_TestImage3.png    edited photo: top-left nut scribbled over
│   ├── Mask_00_00.bmp          part labels (red channel = StencilValue)
│   ├── 0000.json               StencilValue -> part name
│   └── TestCase2/              second assembly (2902×2176); its JSON key is "0000_00.bmp"
│       ├── FG_00.png
│       ├── BG_00.png           real photo: the top two plate bolts are missing
│       ├── Mask_00_00.bmp
│       └── 0000.json
└── expected/                   ground truth used by tests and evaluation (tracked)
    ├── case1.yaml
    └── case2.yaml
```

Tests that need these files are skipped automatically when they are absent.
