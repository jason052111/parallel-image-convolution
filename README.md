# 基於 OpenMP 與 CUDA 的平行影像卷積效能分析

這是我們平行程式設計課的分組專題。我們以高斯模糊為例，比較同一個直接二維卷積在 CPU 單執行緒、OpenMP、基本 CUDA 和 shared memory CUDA 上的效能。

目前四種版本、正確性測試與主要效能實驗都已完成。我們補上 OpenMP 排程與各執行緒完成時間的三批實驗，並把 16 threads 加入 CPU／GPU 比較。報告與簡報使用這批新結果，專案共有十三張效能圖。

## 報告與目前進度

| 檔案 | 內容 |
|---|---|
| [期末報告 PDF](output/pdf/final_report.pdf) | 8 頁 ACM Sigconf 報告，包含設計、實驗方法、排程診斷、相關研究及組員分工 |
| [LaTeX 原始檔](docs/final_report/final_report.tex) | 報告正文，使用 XeLaTeX 編譯 |
| [Overleaf 套件](output/final_report_overleaf.zip) | 可直接上傳的 LaTeX、表格與圖片 |
| [口頭報告簡報](output/slides/final_presentation.pptx) | 可編輯 PowerPoint，16 頁主講 10 分鐘，另附 8 頁問答資料 |
| [簡報 PDF](output/slides/final_presentation.pdf) | 方便組員閱讀與核對版面 |
| [編譯說明](docs/final_report/BUILD.txt) | 本機編譯、Overleaf 設定及報告資料重現方式 |
| [專題提案](docs/project_proposal.tex) | 原先的研究問題與實驗規劃 |

程式、實驗、圖表、書面報告與簡報已整理完成，接下來共同審閱並練習口頭報告。報告也說明相對提案的調整，以及與課程 HW6 的共同點和延伸。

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

`test` 包含原有 CPU 測試，以及 14 種輸入情境搭配 1/2/4/8/16 個執行緒的 OpenMP 矩陣，共 70 次比較。若只要執行新增的矩陣測試，可用 `make openmp-test`。既有通過紀錄保存在 [OpenMP 驗證紀錄](results/validation/openmp_correctness.txt)。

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
| OpenMP 擴展性 | 新三批：固定 `2048x2048、7x7`，使用 `1、2、4、6、8、12、16` 執行緒 |
| OpenMP 排程與診斷 | `4、6、8、12、16` 執行緒，各測 static、dynamic,1、dynamic,16、guided，另分開記錄各執行緒完成時間 |
| CPU 影像尺寸補測 | 五個尺寸各測 Serial、OpenMP 4／16，三批；GPU 圖沿用原主實驗並標明不同時段 |
| CUDA block | 固定 `2048x2048`，四種卷積核，Basic 與 Shared 各比較 `16x16`、`32x8` |
| CUDA block 重測 | 固定 `2048x2048`，`7x7` 與 `31x31` 卷積核，兩種版本、兩種 block 形狀，重複三批 |
| 傳輸分項 | 固定 `2048x2048、7x7、16x16 block`，兩種 CUDA 都有四種分項與逐次時間 |
| 初始化 | 10 個新程序，各量測一次初始化 API |

影像尺寸與卷積核尚未跑完整交叉組合。不同批次有觀察到時間波動，我們保留重測資料，分析時明確標示取用的批次。

| 位置 | 內容 |
|---|---|
| `results/serial_*.csv`、`results/openmp_*.csv` | CPU 主實驗摘要 |
| `results/cuda/basic_*.csv`、`results/cuda/shared_*.csv` | CUDA 主實驗摘要；早期檔案有 kernel、end-to-end 兩列 |
| `results/cuda/block_comparison/` | block 形狀比較 |
| `results/cuda/block_stability/20261205_164145/` | 三批 block 重測；各批摘要、逐次時間及當時的環境與原始碼雜湊 |
| `results/recheck_4096_k7/`、`results/cuda/recheck_4096_k7/` | 獨立保留的重測批次 |
| `results/cuda/transfer_breakdown/` | 新增的四種計時摘要與逐次時間檔 |
| `results/cuda/startup/` | 初始化 API 紀錄 |
| `results/figures/` | 報告圖表與來源清單 |
| `results/validation/` | OpenMP 正確性矩陣的通過紀錄 |
| `results/openmp_study/20261212_105511_false/` | 新 CPU 三批實驗、執行緒診斷、環境與原始碼快照 |

原本兩組傳輸與 block 重測共保存 3120 筆逐次時間。新 CPU 補測另保存 3870 筆時間與 16560 筆執行緒紀錄。較早的實驗保存中位數、Q1、Q3 等摘要，各批分開比較，不合併成一組樣本。

如果之後要再做三批 block 重測，可以執行下列指令。它會重新編譯 CUDA，在新的時間戳記資料夾保存結果，不會覆蓋既有實驗：

```bash
bash scripts/run_block_stability.sh
```

目前報告明確使用 `20261205_164145` 這批資料；新增批次不會自動取代報告來源。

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
make check-report
make plots
make report-data
```

`check-results` 檢查原有主圖的 66 個 CSV 與傳輸實驗的 240 筆時間。`check-report` 同時核對原有報告資料及新 OpenMP 補測，包括原始樣本分位數、配置、執行緒列數與保存的表格。這兩項檢查都不重跑效能測試；`check-report` 只需 Python 標準函式庫。

`plots` 保留原有八張圖及來源清單。`report-data` 更新 block 重測圖與四張 OpenMP 補測圖，並更新 `docs/final_report/` 中兩組生成表格與 JSON 來源清單。舊 CSV 與舊圖仍保留，圖表來源明確區分。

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
| `block_stability_report.png` | `7x7`、`31x31` 的三批 block 重測，分開比較 kernel 與含傳輸時間 |
| `image_time_cpu16_k7.png` | 新 CPU Serial／OMP4／OMP16 與原 GPU 的絕對時間，標明不同時段 |
| `openmp_scaling_study_k7.png` | 新三批、七種執行緒數的加速比與效率 |
| `openmp_scheduling_study_k7.png` | 四種 runtime 排程，各批分開呈現 |
| `openmp_thread_balance_k7.png` | 每個執行緒完成時間與逐次完成時間差 |

原有時間圖上的誤差棒表示同一批次的 Q1～Q3；三批 block 重測圖上的各點則是該批 30 次時間的中位數。加速比用各版本的時間中位數計算，OpenMP 平行效率為加速比除以執行緒數。主實驗曲線使用固定的主實驗檔案；block 比較、傳輸分項與重測各自保存並標示來源。

![固定 7x7，加入 OMP16 並標明 CPU 與 GPU 不同量測時段](results/figures/image_time_cpu16_k7.png)

![固定 2048x2048、7x7 的 OpenMP 三批擴展性](results/figures/openmp_scaling_study_k7.png)

## OpenMP 排程與 16 threads 補充實驗

為了觀察 16 threads 效率下降的原因，我們另外比較 `static`、`dynamic,1`、`dynamic,16` 與 `guided`，並保存各執行緒的列數及完成時間。各種排程共用新的 `schedule(runtime)` 迴圈；原本的 Serial／OpenMP 程式保留，另外補測各影像尺寸的 OpenMP 16 threads。

在 WSL 的專案根目錄執行：

```bash
bash scripts/run_openmp_study.sh
```

若要同批重測 CUDA，供新的 CPU／GPU 比較使用，改執行 `WITH_CUDA=1 bash scripts/run_openmp_study.sh`。兩個指令擇一即可。每組預熱 3 次、正式 30 次，共 3 批；新資料存到 `results/openmp_study/時間戳記_false/`，不覆蓋舊資料。完成後會自動檢查並產生 `derived/` 整理表，操作與欄位定義見 [補充實驗說明](docs/openmp_study.txt)。

我們已完成 `20261212_105511_false` 這批實驗。2048²、7×7 的原版 static 在 16 threads 加速 7.75～7.85 倍、效率 48.4～49.1%。同一條 runtime 迴圈改用 dynamic,1，三批耗時減少 12.4～14.7%；獨立診斷的完成時間差由約 4.0～5.4 ms 降至 0.09～0.10 ms。結果已加入報告與簡報。

執行緒診斷與正式效能量測分開，避免探針影響 speedup。WSL 的 CPU 編號不代表已辨識實體 P／E 核心；這些結果支持動態分配改善執行進度不平均，仍不足以確定是 E-core 造成。CPU／GPU 圖也標明新 CPU 與原 GPU 量測時段不同，小影像時間接近，不宣稱穩定的 GPU 優勢。

## 編輯與重新打包報告

平常修改 `docs/final_report/final_report.tex`；表格由 `scripts/prepare_report.py` 產生。若修改實驗資料，需同步檢查正文中的數字與解讀，`report-data` 不會自動改寫正文。

組員可以把 [Overleaf 套件](output/final_report_overleaf.zip) 上傳為新專案，選擇 **XeLaTeX**，主檔選 `final_report.tex`。本機有 TeX Live 或 MiKTeX 時，也可從專案根目錄執行：

```bash
mkdir -p output/pdf
cd docs/final_report
xelatex -interaction=nonstopmode -halt-on-error -output-directory=../../output/pdf final_report.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=../../output/pdf final_report.tex
cd ../..
make report-package
```

`report-package` 會把目前正文、表格、來源清單、編譯說明與六張外部圖片放入 ZIP；架構圖已寫在 LaTeX 內。打包只需要 Python 標準函式庫，PDF 則需先用 XeLaTeX 重新編譯。可用 `python3 scripts/package_report.py --check-only` 確認 ZIP 與目前檔案一致。

報告 PDF 與 Overleaf ZIP 都會放進 Git，方便直接閱讀與下載。`build/`、試跑資料，以及 LaTeX 的中間產物留在本機。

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
| `scripts/prepare_report.py` | 報告資料核對、表格與三批重測圖 |
| `scripts/prepare_openmp_report.py` | 新 CPU 補測查核、報告表格、圖表及來源清單 |
| `scripts/package_report.py` | Overleaf 套件產生與內容核對 |
| `scripts/run_block_stability.sh` | 新增三批 CUDA block 重測 |
| `src/benchmark_openmp.cpp` | 排程比較、原本 static 的控制量測與各執行緒診斷 |
| `scripts/run_openmp_study.sh` | 執行三批 OpenMP 補充實驗並保存原始資料 |
| `scripts/check_openmp_study.py` | 補充實驗查核與整理表產生 |
| `docs/project_proposal.tex` | ACM Sigconf 格式提案，使用 XeLaTeX |
| `docs/final_report/` | 期末報告原始檔、生成表格、資料來源與編譯說明 |
| `output/pdf/final_report.pdf` | 編譯完成的期末報告 |
| `output/final_report_overleaf.zip` | 可上傳 Overleaf 的完整套件 |
| `.github/workflows/cpu.yml` | CPU 測試、CLI、Python 語法、報告資料及套件內容檢查 |
| `build/`、`artifacts/` | 本機編譯產物與圖片輸出，Git 會忽略 |

## 分組合作

目前分工如下，與期末報告第 7 節一致：

| 組員 | 負責內容 |
|---|---|
| 楊承恩 | Serial、OpenMP、CPU 正確性與擴展性分析、書面報告撰寫與整合 |
| 劉昱萱 | CUDA Basic、GPU 計時與資料傳輸結果分析、相關簡報與口頭報告 |
| 張介遠 | CUDA Shared、halo 與同步設計、block 比較分析、相關簡報與口頭報告 |

介面修改先與其他組員確認，讓各版本維持相同的輸入、邊界規則與計時定義。

程式、測試、實驗 CSV、環境紀錄和正式圖表都放進 Git。編譯產物、Python 虛擬環境與試跑圖片留在本機。各自從最新的 `main` 開功能分支，完成修改、通過相關檢查後再開 pull request，讓另一位組員看過後合併。

CPU 正確性測試、報告資料與 Overleaf 套件檢查會在 push／pull request 時執行。CUDA 測試在有 NVIDIA GPU 與 Toolkit 的機器上執行；繪圖可直接使用已提交的 CSV。

## 後續工作

- 共同核對更新後的報告與簡報，確認排程與計時範圍的說明。
- 練習 10 分鐘口頭報告與 3 分鐘問答。
- 共同審閱報告與簡報，依課程要求上傳 eCampus。

真實影像讀取、完整浮點影像輸出、可分離高斯濾波與 profiler 分析仍屬後續延伸；本次報告已交代實際範圍與限制。

## 參考文獻

- Park et al. (2011), [Design and Performance Evaluation of Image Processing Algorithms on GPUs](https://doi.org/10.1109/TPDS.2010.115).
- Ibrahim et al. (2021), [Gaussian Blur through Parallel Computing](https://doi.org/10.5220/0010513301750179).
- Hartung et al. (2012), [GPU Acceleration of Image Convolution using Spatially-varying Kernel](https://doi.org/10.1109/ICIP.2012.6467202).
