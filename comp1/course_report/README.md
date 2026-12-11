<p align="center"><a href="README.md"><img src="../../.github/assets/lang-zh-on.svg" alt="繁體中文"></a> <a href="README.en.md"><img src="../../.github/assets/lang-en-off.svg" alt="English"></a></p>

# 課程報告的分析程式：實驗設計與分析期末報告

← 回到 [競賽一](../README.md)

本資料夾是國立成功大學「實驗設計與分析」期末報告《從圍棋棋譜集辨識玩家——AI CUP 2026 競賽實驗之回顧與重新分析》的分析程式。報告以課程的方法（配對比較、變異數分析、隨機化完全區集設計、因子設計）重新分析競賽一保存的逐題分數；報告中的數字都由這些程式輸出的 JSON 檔產生。

## 程式

| 程式 | 內容 | 輸出 |
|---|---|---|
| `tools/load_data.py` | 由競賽保存的逐題分數與驗證情節設定，整理出 19,200 題 × 14 個配方的長表，並核對各組平均與競賽紀錄一致（也整理競賽二的資料） | `data/comp1_long.csv.gz` |
| `tools/a15_recompute.py` | 以競賽的計分程式，把四項附加證據補齊為 16 種組合並重新計分；已保存的 6 種逐題完全重現 | `data/a15_per_question.npz` |
| `tools/ch5_comp1.py` | 第五章：兩樣本與配對 *t* 檢定、樣本數與檢定力、變異數的 *F* 檢定 | `data/ch5_comp1.json`、圖 5.1 |
| `tools/ch67_comp1.py` | 第六、七章：單因子變異數分析、殘差檢查、多重比較、正交對比、無母數檢定、隨機化完全區集設計、變異成分、相對效率 | `data/ch67_comp1.json`、圖 6.1、7.1 |
| `tools/review_calc.py` | 第五至七章的補充檢定（誤差變異數、Bonferroni 配對比較、檢定力等） | `data/review_calc.json` |
| `tools/ch8f_comp1.py` | 第三章的初步觀察與第八章的因子設計（四因子、三因子、二因子） | `data/ch8f_comp1.json`、圖 3.1、8.1–8.3 |
| `tools/supp_comp1.py` | 第三、五、七章的補充數字 | `data/supp_comp1.json` |
| `tools/report_fig_style.py` | 圖表樣式（Times New Roman ＋ 標楷體） | — |

`review_calc.py` 同時包含另一份報告（競賽二）的補充計算，會讀取 `ch5_comp2.py`、`ch67_comp2.py` 的輸出，所以這兩支程式也一併放在這裡。

## 執行

需要 Python 3.12 與 NumPy、SciPy、pandas、statsmodels、matplotlib。輸入是競賽執行時保存的結果（`runs/` 下的 `per_question.npz`、`RESULT.json`、各組驗證情節的 `EPISODES.json` 等），這些檔案不在 git 中；以環境變數 `AICUP_COMP1_DIR`（競賽二為 `AICUP_COMP2_DIR`）指定競賽資料夾的位置。`a15_recompute.py` 另外需要競賽的評估程式 `scripts/final_eval_20261123_v1.py`，請以競賽的環境執行。

依序執行（在 `comp1/course_report/` 下）：

```bash
python tools/load_data.py
python tools/a15_recompute.py
python tools/ch5_comp1.py
python tools/ch67_comp1.py
python tools/ch5_comp2.py      # review_calc.py 需要
python tools/ch67_comp2.py     # review_calc.py 需要
python tools/review_calc.py
python tools/ch8f_comp1.py
python tools/supp_comp1.py
```

輸出寫到 `data/`（JSON 與中間檔）與 `render/figs/`（圖），兩者都不進 git。
