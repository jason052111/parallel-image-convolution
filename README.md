# 基於 OpenMP 與 CUDA 的平行影像卷積效能分析

這是我們平行程式設計課的分組專題。我們以高斯模糊為例，想比較同一個影像卷積工作在 CPU 單執行緒、OpenMP 和 CUDA 上的執行時間，也會測試 GPU 使用 shared memory 後的差異。

目前先完成 C++ 單執行緒版本，作為後續檢查正確性與計算加速比的基準。OpenMP 和 CUDA 會沿用同一組輸入與濾波器，確認結果一致後再比較效能。

## 目前進度

- [x] 高斯濾波器權重與灰階測試影像
- [x] 單執行緒 CPU 卷積
- [x] 邊界處理、已知答案與誤差指標的測試
- [x] 重複計時、CSV 格式輸出與 PGM 圖片輸出
- [ ] OpenMP 版本與執行緒數比較
- [ ] 基本 CUDA 版本
- [ ] shared memory CUDA 版本
- [ ] 平行版本的輸出驗證
- [ ] 真實影像輸入、完整實驗與圖表
- [ ] 期末報告與簡報

## 編譯與執行

目前在 WSL 使用 `g++` 和 GNU Make 編譯，程式採 C++17。進入專案資料夾後執行：

```bash
make all test
mkdir -p artifacts
./build/convolution 512 512 7 30 artifacts/blurred.pgm
```

`make all test` 會編譯主程式並執行正確性測試。測試通過後會印出 `PASS`。

主程式的參數如下，最後的輸出路徑可以省略：

```text
./build/convolution width height kernel_size runs [output.pgm]
```

上面的範例會使用 512×512 影像、7×7 濾波器，先暖機 3 次，再正式量測 30 次，最後把圖片存到 `artifacts/blurred.pgm`。不帶參數時，預設也是 `512 512 7 30`，但不會儲存圖片。

程式目前產生固定的漸層與棋盤格測試圖。終端機會印出執行時間中位數、Q1、Q3，以及每秒處理的百萬像素數。若要保留 CSV，可以使用：

```bash
./build/convolution 512 512 7 30 > results/serial_512_k7.csv
```

Windows 也可以用 MSYS2 UCRT64 的 `g++` 與 `mingw32-make all test` 編譯，執行檔會產生在 `build/convolution.exe`。

## 第一次 CPU 測試

目前已在 WSL 跑過以下設定，正確性測試通過，並成功輸出模糊後的圖片：

| 項目 | 結果 |
|---|---|
| 影像／濾波器 | 512×512／7×7 |
| sigma | 7/6 |
| 執行緒數／量測次數 | 1／30 |
| 時間中位數 | 7.670711 ms |
| Q1／Q3 | 7.652211／7.684040 ms |
| 吞吐量 | 34.174670 MPixel/s |

這筆先記錄第一次跑通的結果，硬體資訊與編譯器版本會在正式實驗時補齊。後續各版本會在同一台機器、相同編譯設定下重新量測。

## 實作規格

為了讓不同版本能直接比較，我們先固定以下設定：

- 影像使用灰階 `float`，像素值介於 0～1，以 row-major 儲存。
- 使用直接二維卷積，濾波器邊長為正奇數；預設 `sigma = kernel_size / 6`。
- 超出影像範圍的座標使用最近的邊界像素（clamp-to-edge）。
- 輸入與輸出尺寸相同，使用獨立的輸出緩衝區。
- 產生輸入、建立濾波器、配置記憶體與圖片寫檔放在計時範圍外。
- 平行版本會和 serial 比較最大絕對誤差、相對 L2 誤差，先以最大絕對誤差 `1e-4` 作為驗證門檻。

完整實驗預計測試影像邊長 `256、512、1024、2048、4096`，濾波器邊長 `3、7、15、31`。OpenMP 會改變執行緒數；CUDA 會分開記錄 kernel 時間，以及包含 H2D／D2H 傳輸的總處理時間。正式量測會一起記錄 CPU/GPU 型號、編譯器、編譯選項和 CUDA／驅動版本。

## 檔案位置

| 路徑 | 內容 |
|---|---|
| `include/convolution.hpp` | 共用資料結構與函式宣告 |
| `src/convolution.cpp` | 高斯權重、測試圖、serial 卷積、誤差比較與圖片寫檔 |
| `src/main.cpp` | 參數處理、計時與 CSV 輸出 |
| `tests/test_convolution.cpp` | 正確性測試 |
| `docs/project_proposal.tex` | ACM Sigconf 格式的 proposal，使用 XeLaTeX |
| `results/` | 正式實驗的 CSV 與環境紀錄 |
| `artifacts/` | 本機圖片與臨時輸出，已加入 `.gitignore` |
| `.github/workflows/cpu.yml` | push／pull request 時的 CPU 自動編譯與測試設定 |

## 合作方式

工作先分成 CPU/OpenMP、CUDA，以及實驗與報告三個部分，實際人員分配再一起確認。共用的資料結構放在 `include/convolution.hpp`，修改介面前先和其他組員討論。

各自從最新的 `main` 開分支，例如 `feature/openmp`、`feature/cuda` 或 `feature/experiments`。完成一段工作、通過測試後再開 pull request，讓另一位組員看過後合併。`main` 保持可以編譯與執行。

正式實驗的 CSV 與環境資訊放進 `results/`；編譯產物與臨時圖片留在本機。

## 參考文獻

- Park et al. (2011), [Design and Performance Evaluation of Image Processing Algorithms on GPUs](https://doi.org/10.1109/TPDS.2010.115).
- Ibrahim et al. (2021), [Gaussian Blur through Parallel Computing](https://doi.org/10.5220/0010513301750179).
- Hartung et al. (2012), [GPU Acceleration of Image Convolution using Spatially-varying Kernel](https://doi.org/10.1109/ICIP.2012.6467202).
