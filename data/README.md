# Data

Raw data are not stored in this repository. To fetch both datasets and verify their checksums, run:

```bash
python scripts/download_data.py
```

| Key | Dataset | Source | Licence | Local file |
|---|---|---|---|---|
| `uci` | Concrete Compressive Strength (Yeh, 2007): 1030 laboratory records, 8 inputs, ages 1–365 d | UCI Machine Learning Repository, https://doi.org/10.24432/C5PK67 | CC BY 4.0 | `data/raw/uci/Concrete_Data.xls` |
| `guangxi` | Dataset of compressive strength and slump of normal concrete (Lu & Qiu, 2024): 1670 production records, ages 7 and 28 d (sheet 1, compressive strength) | Mendeley Data, https://doi.org/10.17632/zrsbhndz9f.1 | CC BY 4.0 | `data/raw/guangxi/guangxi.xlsx` |

SHA-256 checksums:

```
710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4  data/raw/uci/Concrete_Data.xls
f9a39a9e6f1745774966bb100eb498208968ab33831ad5c4a00d0d3b50c74d27  data/raw/guangxi/guangxi.xlsx
```

**Processing.** The pipeline removes no records. Columns are renamed to the short names defined in `DATASETS` in `src/pipeline.py`. A *mixture identifier* is the unique tuple of all proportion columns, rounded to 0.01 kg/m³.

Please cite the original dataset creators when you use these data.
