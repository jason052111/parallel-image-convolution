# 基於 OpenMP 與 CUDA 的平行影像卷積效能分析

這是我們平行程式設計課的分組專題。我們以高斯模糊為例，比較同一個直接二維卷積在 CPU 單執行緒、OpenMP、基本 CUDA 和 shared memory CUDA 上的效能。

目前四種版本都已完成並通過正確性測試，也已收集不同影像尺寸、卷積核大小、執行緒數和 CUDA block 形狀的比較資料。結果、環境紀錄與八張圖表都放在這個 repository，接下來會整理期末報告與簡報。

## 環境與編譯

我們目前在 WSL2 的 Ubuntu 24.04.2 上執行，使用 C++17。

| 項目 | 目前使用的環境 |
|---|---|
| CPU | Intel Core i5-13600K |
| WSL 可見的邏輯 CPU | 20 個；OpenMP 數字表示設定的執行緒數 |
| GPU | NVIDIA GeForce RTX 4070 |
| CPU 編譯器 | g++ 13.3.0 |
| CUDA Toolkit | 12.9，nvcc 12.9.86 |
| 繪圖環境 | Python 3.13.5、Matplotlib 3.10.8 |

原始環境資訊保留在 `results/*_info.txt` 與 `results/cuda/*_info.txt`。`nvidia-smi` 的 CUDA UMD 欄位與我們實際使用的 Toolkit 版本分別記錄。

進入 repository 根目錄後，先編譯 CPU 程式並執行測試：

```bash
make all test
```

CUDA 部分需要可用的 NVIDIA GPU、Windows 端驅動，以及 WSL 內的 CUDA Toolkit，並確認 `nvcc` 在 PATH 中。WSL 的設定可參考 [NVIDIA 官方說明](https://docs.nvidia.com/cuda/wsl-user-guide/)。

```bash
make cuda-blocks cuda-test cuda-block-test
```

這會建立 `16x16`、`32x8` 兩種 block 的執行檔，並檢查 GPU 輸出是否與 Serial 相符。CPU 的 `all`、`test` 目標可獨立執行。

Makefile 預設使用 RTX 4070 對應的 `-arch=sm_89`。換成其他 GPU 時，請依硬體調整 `NVCCFLAGS` 中的架構設定。`CXX`、`CXXFLAGS`、`NVCC`、`NVCCFLAGS` 和 `PYTHON` 都可以在執行 make 時覆寫。

## 執行與量測

### Serial 與 OpenMP

```bash
./build/convolution serial 2048 2048 7 30
OMP_NUM_THREADS=4 ./build/convolution openmp 2048 2048 7 30
```

參數依序為影像寬、高、卷積核邊長及量測次數。CPU 程式也保留省略模式名稱的用法，預設執行 Serial。

```text
./build/convolution [serial|openmp] [width height kernel_size runs [output.pgm]]
```

不指定尺寸時，預設為 `512 512 7 30`。若要輸出模糊後的圖片，可加上最後一個參數：

```bash
mkdir -p artifacts
./build/convolution serial 512 512 7 30 artifacts/blurred.pgm
```

### CUDA

```bash
./build/convolution_cuda basic 2048 2048 7 30
./build/convolution_cuda shared 2048 2048 7 30
./build/convolution_cuda_32x8 shared 2048 2048 7 30
```

`convolution_cuda` 使用 `16x16` block，`convolution_cuda_32x8` 使用 `32x8`。兩種配置每個 block 都有 256 個執行緒，實際設定也會寫入 CSV 的 `block_x`、`block_y` 欄位。

目前 CUDA 程式會輸出四種計時：

| `timing_scope` | 量測範圍 |
|---|---|
| `h2d` | 影像與權重傳入 GPU，加上等待傳輸完成的同步 |
| `kernel` | 用 CUDA events 量測卷積 kernel |
| `d2h` | 先確認卷積完成，再量測結果傳回 CPU |
| `end_to_end` | 用主機計時器量測 H2D、卷積與 D2H 的完整流程 |

各分項在不同階段獨立取樣，因此分項中位數相加可能與 `end_to_end` 不同。傳輸列的卷積吞吐量與誤差欄位留白；GPU 正確性由 `kernel`、`end_to_end` 的誤差欄確認。

要同時保存摘要與每次執行的時間，可以使用：

```bash
mkdir -p artifacts/benchmarks
./build/convolution_cuda shared 2048 2048 7 30 \
    --samples artifacts/benchmarks/shared_2048_k7_samples.csv \
    > artifacts/benchmarks/shared_2048_k7.csv
```

`--samples` 放在指令最後。四種計時各量測 30 次時，逐次紀錄共 120 筆，`iteration` 在各階段分別編號。這個範例將試跑結果存進本機的 `artifacts/benchmarks/`；正式實驗放進 `results/`，新增批次時另取檔名保留舊資料。

### CUDA 初始化成本

```bash
./build/convolution_cuda startup
```

每次命令啟動新程序，量測一次 `cudaSetDevice(0)` 與 `cudaDeviceSynchronize()`。這筆是 CUDA 初始化 API 的耗時，範圍不包含程序載入、明確的影像緩衝區配置與一次完整卷積。我們已保存 10 次新程序的紀錄，與穩態處理時間分開分析。

## 已收集的實驗資料

我們目前採固定部分條件、改變另一個因素的方式比較，並保存各批資料。

| 比較項目 | 已測試的設定 |
|---|---|
| 影像尺寸 | `256、512、1024、2048、4096`，固定 `7x7` 卷積核；Serial、OpenMP 1/2/4 執行緒、兩種 CUDA |
| 卷積核大小 | `3、7、15、31`，固定 `2048x2048`；Serial、OpenMP 1/2/4 執行緒、兩種 CUDA |
| OpenMP 擴展性 | 固定 `2048x2048、7x7`，使用 `1、2、4、8、16` 執行緒 |
| CUDA block | 固定 `2048x2048`，四種卷積核，Basic 與 Shared 各比較 `16x16`、`32x8` |
| 傳輸分項 | 固定 `2048x2048、7x7、16x16 block`，兩種 CUDA 都有四種分項與逐次時間 |
| 初始化 | 10 個新程序，各量測一次初始化 API |

影像尺寸與卷積核尚未跑完整交叉組合。不同批次有觀察到時間波動，我們保留重測資料，分析時明確標示取用的批次。

| 位置 | 內容 |
|---|---|
| `results/serial_*.csv`、`results/openmp_*.csv` | CPU 主實驗摘要 |
| `results/cuda/basic_*.csv`、`results/cuda/shared_*.csv` | CUDA 主實驗摘要；早期檔案有 kernel、end-to-end 兩列 |
| `results/cuda/block_comparison/` | block 形狀比較 |
| `results/recheck_4096_k7/`、`results/cuda/recheck_4096_k7/` | 獨立保留的重測批次 |
| `results/cuda/transfer_breakdown/` | 新增的四種計時摘要與逐次時間檔 |
| `results/cuda/startup/` | 初始化 API 紀錄 |
| `results/figures/` | 報告圖表與來源清單 |

目前逐次時間檔涵蓋新增的兩組傳輸實驗；較早的實驗保存中位數、Q1、Q3 等摘要。

## 重現圖表

繪圖套件固定在 `requirements.txt`。Matplotlib 3.10.8 需要 [Python 3.10 以上](https://pypi.org/project/matplotlib/3.10.8/)，我們實際使用 Python 3.13.5。

組員可以建立獨立環境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

已有可用的 Matplotlib 環境時，直接執行資料檢查與繪圖：

```bash
make check-results
make plots
```

`check-results` 會核對選用 CSV 的設定、誤差及四分位數，並確認新傳輸實驗的 240 筆逐次時間與摘要一致。`plots` 會產生八張 600 DPI PNG，並更新 `figure_sources.json`，記錄使用的 CSV、檔案雜湊與圖表統計方式。

| 圖檔 | 比較內容 |
|---|---|
| `image_time_k7.png` | 影像尺寸與 CPU／GPU 含傳輸處理時間 |
| `image_speedup_k7.png` | 相對 Serial 的加速比，區分 GPU kernel 與含傳輸結果 |
| `gpu_time_scopes_k7.png` | GPU kernel 與含傳輸時間 |
| `openmp_scaling_2048_k7.png` | OpenMP 加速比與平行效率 |
| `kernel_size_2048.png` | 卷積核大小對處理時間的影響 |
| `block_kernel_2048.png` | 兩種 block 形狀的 kernel 時間 |
| `transfer_breakdown_2048_k7.png` | H2D、kernel、D2H 與含傳輸時間 |
| `cuda_startup.png` | 10 次初始化 API 耗時 |

時間圖上的誤差棒表示同一批次的 Q1～Q3。加速比用各版本的時間中位數計算，OpenMP 平行效率為加速比除以執行緒數。主實驗曲線使用固定的主實驗檔案；block 比較、傳輸分項與重測各自保存並標示來源。

![固定 7x7 卷積核下的影像尺寸比較](results/figures/image_time_k7.png)

![固定 2048x2048、7x7 的 OpenMP 擴展性](results/figures/openmp_scaling_2048_k7.png)

## 實作與計時約定

- 輸入為程式生成的漸層加棋盤格灰階圖，使用 row-major `float`，像素介於 0～1。
- 採直接二維卷積，卷積核邊長為正奇數，高斯權重總和為 1，預設 `sigma = kernel_size / 6`。
- 超出影像範圍時使用最近的邊界像素，也就是 clamp-to-edge。
- 輸入與輸出尺寸相同，使用獨立緩衝區。
- 正式效能測試會在計時前配置緩衝區，各階段先暖機，再量測指定次數。產生影像、建立權重、正確性檢查、統計與寫檔均在計時外。
- GPU 分項與含傳輸測試共用同一份主機影像及已配置的裝置緩衝區。H2D 包含影像與權重。
- 平行版本以 Serial 為基準，檢查最大絕對誤差及相對 L2 誤差，最大絕對誤差門檻為 `1e-4`。

`convolve_cuda_basic`、`convolve_cuda_shared` 是正確性測試用的單次呼叫介面，會在每次呼叫中配置 GPU 記憶體；正式效能量測使用 `benchmark_cuda`，重複使用計時前配置的記憶體。

## 檔案配置

| 路徑 | 用途 |
|---|---|
| `include/convolution.hpp` | 共同影像、卷積核、誤差資料與卷積函式介面 |
| `include/cuda_benchmark.hpp` | GPU 計時結果與初始化計時介面 |
| `src/convolution.cpp` | 共用資料準備、Serial、OpenMP、誤差比較、PGM 輸出 |
| `src/convolution_cuda.cu` | Basic／Shared kernels、裝置記憶體管理與分項計時 |
| `src/main.cpp`、`src/main_cuda.cpp` | CPU／CUDA 指令列與 CSV 輸出 |
| `tests/` | CPU 與 CUDA 正確性測試 |
| `scripts/plot_results.py` | 資料驗證、圖表與來源清單 |
| `docs/project_proposal.tex` | ACM Sigconf 格式提案，使用 XeLaTeX |
| `.github/workflows/cpu.yml` | CPU 自動編譯、正確性測試、CLI 與 Python 語法檢查 |
| `build/`、`artifacts/` | 本機編譯產物與圖片輸出，Git 會忽略 |

## 分組合作

我們把工作分成 CPU/OpenMP、CUDA，以及實驗與報告三部分。介面修改先與其他組員確認，讓各版本維持相同的輸入、邊界規則與計時定義。

程式、測試、實驗 CSV、環境紀錄和正式圖表都放進 Git。編譯產物、Python 虛擬環境與試跑圖片留在本機。各自從最新的 `main` 開功能分支，完成修改、通過相關檢查後再開 pull request，讓另一位組員看過後合併。

CPU 正確性測試會在 push／pull request 時執行。CUDA 測試在有 NVIDIA GPU 與 Toolkit 的機器上執行；繪圖可直接使用已提交的 CSV。

## 後續工作

- 整理結果分析、ACM 格式期末報告與簡報。
- 對照提案交代實際實驗範圍、測量波動與限制。
- 真實影像讀取、原始浮點影像輸出及其餘設定的逐次時間保存尚未加入。

## 參考文獻

- Park et al. (2011), [Design and Performance Evaluation of Image Processing Algorithms on GPUs](https://doi.org/10.1109/TPDS.2010.115).
- Ibrahim et al. (2021), [Gaussian Blur through Parallel Computing](https://doi.org/10.5220/0010513301750179).
- Hartung et al. (2012), [GPU Acceleration of Image Convolution using Spatially-varying Kernel](https://doi.org/10.1109/ICIP.2012.6467202).
