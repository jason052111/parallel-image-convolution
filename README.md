# OpenMP 與 CUDA 平行影像卷積效能分析

以高斯模糊為案例，比較單執行緒 CPU、OpenMP、基本 CUDA 與 shared memory CUDA。這個 repository 只放分組專題，可獨立 clone、編輯與提交。

## 目前進度與第一個目標

- 已完成：C++ 單執行緒直接二維卷積、共同資料結構、正確性檢查、CPU 基準計時與 CSV 輸出。
- 已準備：GitHub Actions 的 CPU 自動編譯／檢查流程；推送後才能確認遠端執行結果。
- 尚待實作：OpenMP、兩個 CUDA 版本、真實影像讀取、完整實驗與圖表。
- 第一個里程碑：每位組員都能在自己的環境編譯、執行檢查，並完成一個小型 pull request。

## 快速開始

CPU 基準只需要支援 C++17 的編譯器與 GNU Make，不需要 GPU。請先進入這個 repository 根目錄。

Linux／課程工作站：

```sh
make all test
./build/convolution 512 512 7 30
```

Windows（MSYS2 UCRT64 的 g++ 與 mingw32-make 已加入 PATH）：

```powershell
mingw32-make all test
.\build\convolution.exe 512 512 7 30
```

參數依序是 `width height kernel_size runs`。不帶參數時使用 `512 512 7 30`；濾波器尺寸必須是正奇數。

程式目前產生固定的漸層／棋盤格灰階測試圖，不需先下載圖片。選擇性的第五個參數可將模糊結果輸出為 PGM，例如：

```sh
./build/convolution 512 512 7 30 blurred.pgm
```

PGM 預覽圖與臨時輸出請放到 `artifacts/`；該資料夾不會提交。若要在其中輸出，先自行建立資料夾。

## 組員共同遵守的介面

共同宣告在 `include/convolution.hpp`。主要規格如下：

| 項目 | 規格 |
|---|---|
| 輸入／輸出 | 灰階 `float`、row-major，輸入通常正規化至 `[0,1]` |
| 卷積 | 直接二維卷積，濾波器需要翻轉；高斯權重本身對稱 |
| 邊界 | clamp-to-edge，超出座標使用最近的有效像素 |
| 輸出尺寸 | 與輸入相同，使用獨立且預先配置的輸出緩衝區 |
| 高斯權重 | 各版本共用；預設 `sigma = kernel_size / 6`，權重總和約為 1 |
| 驗證 | 與 serial 比較最大絕對誤差及相對 L2 誤差；初始絕對誤差門檻 `1e-4` |
| 計時 | 配置／產生輸入在計時外；3 次暖機、預設 30 次量測，輸出中位數與四分位數 |

後續 OpenMP 版本建議實作 `convolve_openmp(input, kernel, output)`，沿用既有型別並使用 `OMP_NUM_THREADS` 控制執行緒數。修改共用介面前先和其他組員討論。CUDA 版本請分別保留 kernel 計時與含 H2D／D2H 的總時間。

## 建議分工

三位組員先共同跑通 CPU 基準，再自行決定以下三個工作由誰負責：

| 工作 | 主要內容 | 建議分支 |
|---|---|---|
| CPU／OpenMP | 多核心卷積、執行緒數實驗與正確性比較 | `feature/openmp` |
| CUDA | 基本 kernel、shared memory 分塊、裝置計時 | `feature/cuda` |
| 實驗與報告 | 真實影像輸入、參數掃描、環境紀錄、繪圖與報告 | `feature/experiments` |

這是分工建議，尚未指定到個人。共用標頭與輸入規格一起確認，避免各自產生不相容的版本。

## Git 合作流程

1. repository 擁有者先在 GitHub 加入另外兩位組員；組員接受邀請後 clone 專題 repository。
2. 每個工作建立自己的分支；`main` 保持可編譯與通過檢查。
3. 完成一小段工作就提交，推送分支後開 pull request，請另一位組員確認。
4. 合併後，開始下一個工作前先更新本機 `main`。

```sh
git switch main
git pull --ff-only
git switch -c feature/openmp
# 編輯並執行 make all test
git add src include tests Makefile
git commit -m "Add OpenMP convolution"
git push -u origin feature/openmp
```

使用 `git add` 指定這次實際變更的檔案。論文 PDF、編譯產物、整包下載資料集及臨時輸出不需要提交；正式實驗的小型 CSV 與環境紀錄請放 `results/`。

## 正式效能實驗

目前計時僅供確認流程，還不能形成 OpenMP／CUDA 的比較結論。正式實驗時使用同一台機器，記錄 CPU/GPU、核心數、編譯器與選項、CUDA／驅動、執行緒數及日期。

依 proposal 預計測試影像邊長 `256, 512, 1024, 2048, 4096`，以及濾波器 `3, 7, 15, 31`。先跑小尺寸確認正確性，再逐步擴大；大型 serial 測試會花更多時間。GPU 的純計算加速比與包含資料傳輸的加速比要分開報告。

## 專案檔案

```text
include/convolution.hpp       共用介面、資料型別、誤差指標
src/convolution.cpp           高斯權重、serial、輸出與驗證工具
src/main.cpp                  CPU benchmark 與 CSV 輸出
tests/test_convolution.cpp    已知答案、邊界與錯誤檢查
docs/project_proposal.tex    原有 ACM Sigconf proposal（XeLaTeX）
results/                     正式實驗紀錄
.github/workflows/cpu.yml     每次 push／PR 執行 CPU 檢查
```

## 參考文獻

- Park et al. (2011), *Design and Performance Evaluation of Image Processing Algorithms on GPUs*. https://doi.org/10.1109/TPDS.2010.115
- Ibrahim et al. (2021), *Gaussian Blur through Parallel Computing*. https://doi.org/10.5220/0010513301750179
- Hartung et al. (2012), *GPU Acceleration of Image Convolution using Spatially-varying Kernel*. https://doi.org/10.1109/ICIP.2012.6467202
