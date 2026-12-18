# 程式與實驗重現

本文件說明如何編譯程式、核對保存的數據，以及重現統計與圖表。專題成果與結論見 [README](../README.md)，各實驗的來源位置見 [資料索引](../results/README.md)。以下命令均從 repository 根目錄執行。

取得繳交版本：

```bash
git clone --branch feature/openmp --single-branch https://github.com/jason052111/parallel-image-convolution.git
cd parallel-image-convolution
```

## 環境

| 項目 | 實際量測環境 |
|---|---|
| 作業系統 | WSL2，Ubuntu 24.04.2，Linux 6.6.87.2-microsoft-standard-WSL2 |
| CPU | Intel Core i5-13600K；WSL 可見 20 個邏輯 CPU |
| GPU | NVIDIA GeForce RTX 4070，約 12 GB，compute capability 8.9 |
| CPU 編譯器 | g++ 13.3.0，C++17，`-O3 -fopenmp` |
| CUDA | Toolkit 12.9，nvcc 12.9.86 |
| 圖表 | Python 3.13.5、Matplotlib 3.10.8 |

指令以 WSL／Linux 為準。CPU 編譯需 GNU Make 與支援 OpenMP 的 C++17 編譯器；CUDA 另需可用的 NVIDIA GPU、驅動及 PATH 中的 `nvcc`。WSL 的 GPU 設定可參考 [NVIDIA WSL 說明](https://docs.nvidia.com/cuda/wsl-user-guide/)。`nvidia-smi` 的驅動／CUDA UMD 資訊與 `nvcc` 的 Toolkit 版本分別保存，兩者不是同一欄位。

本機試跑輸出可放在 Git 忽略的 `artifacts/`；正式實驗腳本使用時間戳記目錄保存新批次。重現時得到的時間會受硬體、背景負載與電源狀態影響，不保證與原數值完全相同。

## CPU 編譯與測試

```bash
make all test
make openmp-study-test
```

`test` 執行基本 CPU 測試及 OpenMP 正確性矩陣：14 種情境各測 1／2／4／8／16 threads，共 70 次比較。只執行矩陣可用 `make openmp-test`。`openmp-study-test` 另驗證 runtime 排程及診斷版本，包含 336 次與 Serial 的比較。

```bash
./build/convolution serial 512 512 7 30
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4 ./build/convolution openmp 512 512 7 30
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=16 ./build/convolution openmp 512 512 7 30
```

CPU 命令格式：

```text
./build/convolution [serial|openmp] [width height kernel_size runs [output.pgm]]
```

省略模式時執行 Serial；省略整組尺寸參數時預設為 `512 512 7 30`。卷積核邊長必須是正奇數，其餘數字為正整數。

```bash
mkdir -p artifacts
./build/convolution serial 512 512 7 30 artifacts/blurred.pgm
```

PGM 為供檢視的 8-bit 灰階輸出，量測與誤差比較使用的仍是 float32 緩衝區。寫檔不在卷積計時內。CPU CSV 保存版本、尺寸、卷積核、sigma、執行緒數、次數、中位數、Q1、Q3 與 MPixels/s。

## CUDA 編譯與測試

```bash
make cuda-blocks cuda-test cuda-block-test
```

`cuda-blocks` 建立 `16×16` 與 `32×8` 兩個版本；`cuda-test` 測 Basic，`cuda-block-test` 在兩種 block 下測 Basic／Shared 與 Serial 的一致性。也可以用 `make cuda cuda-test cuda-shared-test` 僅編譯、測試預設 block。

```bash
./build/convolution_cuda basic 512 512 7 30
./build/convolution_cuda shared 512 512 7 30
./build/convolution_cuda_32x8 shared 512 512 7 30
```

```text
./build/convolution_cuda basic|shared [width height kernel_size runs [output.pgm]] [--samples samples.csv]
./build/convolution_cuda startup
```

Makefile 預設 `NVCCFLAGS=-O3 -std=c++17 -arch=sm_89`，對應量測用的 RTX 4070。其他 GPU 可在 make 命令覆寫 `NVCCFLAGS`；`CXX`、`CXXFLAGS`、`NVCC` 與 `PYTHON` 亦可覆寫。更換編譯旗標後使用 `make -B` 重新編譯，避免沿用舊執行檔。

保存單組 CUDA 摘要及全部正式時間樣本：

```bash
mkdir -p artifacts/benchmarks
./build/convolution_cuda shared 512 512 7 30 \
    --samples artifacts/benchmarks/shared_512_k7_samples.csv \
    > artifacts/benchmarks/shared_512_k7.csv
```

`--samples` 必須位於命令最後。現在的程式分別輸出 `h2d`、`kernel`、`d2h`、`end_to_end` 四種範圍；各 30 次共 120 筆樣本，各範圍的 iteration 分開編號。早期保存的主實驗摘要只有 kernel 與 end-to-end，分析腳本保留這個差異。

傳輸列不填卷積吞吐量與輸出誤差；正確性由 kernel 及 end-to-end 的誤差欄確認。各分項獨立量測，分項中位數不應相加當成同一次呼叫的分解。

`startup` 每次啟動新程序，只量測 `cudaSetDevice(0)` 與 `cudaDeviceSynchronize()` 的 API 區間，不是完整的首次應用延遲。

## 核對保存資料

以下檢查只讀取資料，不重新測量、不改寫表格，也不需 CUDA。其中 `check-results` 與繪圖共用模組，需先依下一節安裝 Matplotlib；其餘兩個命令只使用 Python 標準函式庫。

```bash
make check-results
make check-report
python3 scripts/check_transfer_recheck.py results/cuda/transfer_recheck/20261213_232736 --check-only
```

| 命令 | 核對內容 |
|---|---|
| `check-results` | 原有八張圖的 66 個 CSV 來源，以及傳輸分項的 240 筆原始時間 |
| `check-report` | 表格、來源雜湊、原始樣本統計，以及 block、OpenMP、H2D 重測的數據與配置 |
| `check_transfer_recheck.py … --check-only` | H2D 補測的 8 組配置、3200 筆時間、分位數、來源與輸出誤差 |

分析固定選用指定的歷史批次，不會自動改選新產生的時間戳記目錄。完整來源列於 [report_sources.json](final_report/report_sources.json)、[openmp_sources.json](final_report/openmp_sources.json) 與 [h2d_sources.json](final_report/h2d_sources.json)。

## 從保存的 CSV 產生圖表

繪圖套件版本固定在 `requirements.txt`，Matplotlib 3.10.8 需 Python 3.10 以上：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make plots
make report-data
```

`plots` 產生原有八張圖及來源清單；`report-data` 更新三批 block 圖、四張 CPU 補測圖，整理 H2D 補測圖，並產生統計表格與來源清單。這些命令會寫入衍生檔案，原始 CSV 保留。不重新繪製圖表時，可用 `python3 scripts/prepare_report.py --no-plot`，H2D 圖沿用已保存的逐次曲線。

| `results/figures/` 圖檔 | 內容 |
|---|---|
| `image_time_k7.png` | 原主實驗的影像尺寸與 CPU／GPU 處理時間 |
| `image_speedup_k7.png` | 原主實驗相對 Serial 的加速比，區分 kernel 與含傳輸時間 |
| `gpu_time_scopes_k7.png` | GPU kernel 與含傳輸時間 |
| `openmp_scaling_2048_k7.png` | 原 CPU 批次的加速比與效率 |
| `kernel_size_2048.png` | 卷積核大小對時間的影響 |
| `block_kernel_2048.png` | 初次 block 形狀比較 |
| `transfer_breakdown_2048_k7.png` | 原 30 次傳輸分項 |
| `cuda_startup.png` | 10 個新程序的初始化 API 時間 |
| `block_stability_report.png` | 三批 block 重測的 kernel 與含傳輸時間 |
| `image_time_cpu16_k7.png` | 新 CPU Serial／OMP4／OMP16 與原 GPU 的絕對時間 |
| `openmp_scaling_study_k7.png` | 新 CPU 三批、七種執行緒數的加速比與效率 |
| `openmp_scheduling_study_k7.png` | 四種 runtime 排程的三批結果 |
| `openmp_thread_balance_k7.png` | 各執行緒完成時間與逐次完成時間差 |
| `h2d_recheck_report.png` | 四批 H2D 重測，各版保留完整 100 次樣本 |

原有圖的 Q1～Q3 描述單批時間分布；新 CPU 影像比較圖則用三批中位數的中位數及批次範圍。三批結果不合併成 90 次樣本。Kernel 與 end-to-end 加速比回答不同問題，分別呈現。

## 重新執行完整實驗

這些腳本會重新編譯與量測，並新增時間戳記目錄。閱讀、檢查已保存成果時不需要執行。

```bash
# 原 static 擴展性、runtime 排程、執行緒診斷、CPU 五種影像尺寸
bash scripts/run_openmp_study.sh

# CUDA 兩種版本、兩種 block、k=7/31 的三批實驗
bash scripts/run_block_stability.sh

# H2D 補測：四批，各版、各階段 100 次，交替執行順序
bash scripts/run_transfer_recheck.sh
```

OpenMP 預設三批、每組正式 30 次，`OMP_DYNAMIC=FALSE`、`OMP_PROC_BIND=false`，詳細矩陣及診斷欄位見 [openmp_study.txt](openmp_study.txt)。若要 CPU 與 GPU 在同批重新量測，將第一個命令改為 `WITH_CUDA=1 bash scripts/run_openmp_study.sh`，無須把兩個版本都執行一次。報告中的 CPU 補測未開啟此選項，GPU 仍取原主實驗。

傳輸補測完成後，腳本產生 `derived/` 摘要與逐次圖，也可用下列命令從新批次資料重新整理。將 `RESULT_DIRECTORY` 替換為該次實際目錄：

```bash
python3 scripts/check_transfer_recheck.py RESULT_DIRECTORY --plot
```

排程探針的時間不用來取代正式效能時間；guest CPU ID 也不代表實體 P／E 核心。為降低新實驗的干擾，各組循序執行，維持相同電源模式，避免同時執行其他效能測試。

## 自動檢查

[GitHub Actions](../.github/workflows/cpu.yml) 在 push／pull request 時執行 CPU 測試、命令列試跑、Python 語法及實驗數據查核。CUDA 正確性在具備 NVIDIA GPU 與 Toolkit 的量測機器上驗證，未在此 CPU workflow 執行。
