# 基於 OpenMP 與 CUDA 的平行影像卷積效能分析

**平行程式設計期末專題｜Group 20**

我們以高斯模糊為例，實作 Serial、OpenMP、CUDA Basic 與 CUDA Shared 四種版本，比較相同直接二維卷積在 CPU 與 GPU 上的效能。除了執行時間，也分析執行緒數、OpenMP 排程、卷積核大小、CUDA block 形狀，以及資料傳輸對整體效能的影響。

本專題的實作、實驗、書面報告與口頭報告皆已完成。這個 repository 保存原始碼、測試、實驗資料、圖表及報告，供閱讀與重現結果。

## 報告與程式入口

| 項目 | 內容 |
|---|---|
| [期末報告 PDF](output/pdf/final_report.pdf) | 8 頁 ACM Sigconf 報告，包含方法、結果、限制、相關研究與分工 |
| [正式口頭報告簡報](output/slides/group20_presentation.pptx) | 35 頁 PowerPoint，對應口頭報告使用的 `20.pptx` |
| [原始碼](src/)／[介面](include/)／[測試](tests/) | 四種卷積實作、效能量測與正確性驗證 |
| [實驗資料索引](results/README.md) | 各實驗的 CSV、整理表、圖表與報告來源 |
| [程式與實驗重現](docs/REPRODUCING.md) | 編譯、執行、資料檢查及圖表重現方式 |
| [專題提案](docs/project_proposal.tex) | 最初的研究問題與實驗規劃；實際完成範圍以期末報告為準 |

## 四種實作

| 版本 | 作法 | 比較目的 |
|---|---|---|
| Serial | 單一 CPU 執行緒逐一計算輸出像素 | 正確性與加速比的基準 |
| OpenMP | 使用 `parallel for schedule(static)` 分配輸出影像的列 | 觀察 CPU 多執行緒的擴展性 |
| CUDA Basic | 每個 GPU thread 計算一個輸出像素，從 global memory 讀取輸入 | 建立基本 GPU 版本 |
| CUDA Shared | 同一 block 合作載入 tile 與 halo，經同步後重用 shared memory 中的像素 | 比較資料重用是否改善效能 |

四種版本使用相同輸入、Gaussian 權重與邊界規則：

- 單精度（float32）灰階影像，輸入為固定的漸層加棋盤格，像素值介於 0～1。
- 直接二維卷積；卷積核邊長為正奇數，預設 `sigma = kernel_size / 6`，權重總和為 1。
- 邊界採 clamp-to-edge，輸出與輸入尺寸相同，使用獨立輸出緩衝區。
- 平行版本與 Serial 輸出比較最大絕對誤差及相對 L2 誤差。

排程比較另外使用 `src/benchmark_openmp.cpp` 的 `schedule(runtime)` 迴圈，讓 static、dynamic 與 guided 共用同一條計算路徑。原本的 OpenMP 版本仍保留 static。

## 實驗與主要結果

| 實驗 | 完成的比較 |
|---|---|
| 影像尺寸 | 固定 `7×7`，比較 `256²、512²、1024²、2048²、4096²`；CPU 補上三批 Serial、OpenMP 4／16 threads |
| CPU 強擴展性 | 固定 `2048²、7×7`，比較 static 的 `1、2、4、6、8、12、16` threads，重複三批 |
| OpenMP 排程 | `4、6、8、12、16` threads，比較 static、dynamic,1、dynamic,16、guided，另做各執行緒完成時間診斷 |
| 卷積核大小 | 固定 `2048²`，比較 `3×3、7×7、15×15、31×31` |
| CUDA block | 比較 `16×16` 與 `32×8`；其中 `7×7、31×31` 另有三批重測 |
| GPU 計時範圍 | 分別量測 H2D、kernel、D2H、含傳輸時間，以及 10 個新程序的 CUDA 初始化 API 時間 |
| 傳輸重測 | 固定 `2048²、7×7、16×16`，四批交替執行順序，各版本、各階段保留 100 次時間 |

主要觀察如下，完整數值及來源見期末報告第 5 節：

1. **CPU 執行緒增加仍能縮短時間，但加速比未達理想線性。** 在 `2048²、7×7` 的三批 static 實驗中，16 threads 加速 **7.75～7.85 倍**，平行效率為 **48.4～49.1%**。這裡的效率是加速比除以執行緒數，並非 CPU 使用率。
2. **Dynamic 能改善本次環境中的執行進度不平均。** 在相同 runtime 迴圈、16 threads 下，dynamic,1 相對 runtime static 的耗時減少 **12.4～14.7%**。分開量測的執行緒完成時間差也縮小；我們未辨識實體 P／E 核心，不能據此認定大小核是唯一原因。
3. **Shared memory 的 kernel 改善不等於整體時間同幅改善。** 原主實驗中，Shared 相對 Basic 的 kernel 加速比，在 `k=3、7、15、31` 分別約 **1.07、1.51、1.35、1.55**，沒有隨卷積核大小單調增加。含傳輸時間也未穩定優於 Basic。
4. **Block 形狀沒有在所有情況下都較好的選擇。** 三批重測中，Shared 的 `31×31` 卷積以 `32×8` block 得到較短的 kernel 時間，但含傳輸時間仍未同步改善。
5. **初始化與穩態處理時間需要分開看。** CUDA 初始化 API 的 10 次量測中位數約 **160.715 ms**；這不是每張影像都要重付的卷積成本，也不包含完整的程序啟動與首次影像處理。

![不同影像尺寸的 CPU 與 GPU 處理時間](results/figures/image_time_cpu16_k7.png)

上圖的 CPU 為三批補測、GPU 為原主實驗，兩者量測時段不同，誤差棒定義也不同。此圖呈現絕對時間的差異，不能當作相同系統狀態下的配對實驗，或混用新舊 Serial 基準計算加速比。

### H2D 四批補測

我們另完成四批傳輸重測，每版、每批、每個階段各保留 100 次時間，並交替 Basic／Shared 的執行順序。結果沒有顯示 Shared 的 H2D 持續較慢，也沒有每批都出現相同的前段變慢現象；傳輸時間仍有波動。

這組資料保存在 [transfer_recheck/20261213_232736](results/cuda/transfer_recheck/20261213_232736/)，**已納入期末報告第 5.6 節**，包含四批比較表、逐次時間圖與分析。原本的 30 次傳輸資料仍保留，兩組結果分開呈現，未替換影像尺寸主實驗。

## 計時與驗證方式

影像生成、權重建立、明確的緩衝區配置、正確性檢查與檔案輸出均在正式計時之外。各組先暖機，再重複量測；主要效能實驗每組 30 次，H2D 重測各階段 100 次，使用中位數、Q1 與 Q3 描述結果。

| 計時項目 | 範圍 |
|---|---|
| CPU | 主機時鐘包住完整卷積呼叫；OpenMP 包含平行區域管理及結束同步 |
| H2D | 主機影像與權重傳入 GPU，並等待完成 |
| Kernel | 輸入已在 GPU，以 CUDA events 記錄 kernel 時間 |
| D2H | 先確認 kernel 完成，再量測輸出傳回主機 |
| End-to-end | 已配置緩衝區的 H2D → kernel → D2H 穩態流程 |

GPU 四種範圍分別取樣，**各分項的中位數不能直接相加成同一次處理的分解**。End-to-end 不包含 OS 程序啟動、CUDA 初始化、明確的記憶體配置或 I/O。各執行緒診斷也與正式效能量測分開，避免計時探針影響主要結果。

原 OpenMP 的 70 次正確性比較均與 Serial 完全一致；排程及診斷版本另通過 336 次小影像比較。報告選用的 CUDA 效能資料，最大絕對誤差至多約 `2.38e-7`，低於 `1e-4` 門檻。測試涵蓋邊界、非方形影像、單列／單行、非對稱遮罩、不完整 block 與 shared memory 超限等情境。

## 編譯與執行

量測環境為 WSL2／Ubuntu 24.04.2，CPU 為 Intel Core i5-13600K，GPU 為 NVIDIA GeForce RTX 4070；使用 g++ 13.3.0、C++17 與 CUDA Toolkit 12.9（nvcc 12.9.86）。完整環境紀錄與各批原始碼快照保存在 `results/`。

以下指令在 repository 根目錄的 WSL／Linux 終端執行。

```bash
# CPU 編譯、正確性測試及單組量測
make all test
./build/convolution serial 512 512 7 30
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=16 ./build/convolution openmp 512 512 7 30

# OpenMP 排程實驗程式的正確性測試
make openmp-study-test
```

CUDA 需可用的 NVIDIA GPU 與 CUDA Toolkit：

```bash
make cuda-blocks cuda-test cuda-block-test
./build/convolution_cuda basic 512 512 7 30
./build/convolution_cuda shared 512 512 7 30
```

參數依序為模式、影像寬、高、卷積核邊長、量測次數。程式將統計結果輸出為 CSV。Makefile 預設使用 RTX 4070 的 `-arch=sm_89`；其他 GPU 可透過 `NVCCFLAGS` 覆寫架構設定。

只核對已保存的原始資料與報告表格，不需 GPU，也不會重新跑效能實驗：

```bash
make check-report
python3 scripts/check_transfer_recheck.py results/cuda/transfer_recheck/20261213_232736 --check-only
```

以上資料檢查只使用 Python 標準函式庫。繪圖另需 `requirements.txt` 中的 Matplotlib；完整指令見 [重現說明](docs/REPRODUCING.md)。

## 專案結構

```text
include/              影像、卷積與 CUDA 計時介面
src/                  四種卷積實作、命令列程式、OpenMP 排程診斷
scripts/              實驗執行、原始資料查核、統計與圖表工具
tests/                CPU／CUDA 正確性測試
results/              CSV、環境與原始碼快照、整理表及圖表
docs/                 提案、期末報告原始檔、實驗與重現說明
output/               期末報告 PDF、正式簡報與繳交連結
Makefile              編譯、測試及資料檢查入口
```

`build/`、`artifacts/` 與虛擬環境為本機產物，不納入版本控制。正式檔案見 [成果索引](output/README.md)。

## 範圍與限制

本專題固定直接二維卷積，比較平行化與記憶體設計；使用合成灰階影像，沒有實作真實影像讀取、可分離高斯卷積或 FFT 卷積。CPU 未做手動 SIMD 調校；GPU 主機端使用一般 `vector` 記憶體，未使用 pinned memory 或多 streams 重疊傳輸與計算。

我們未量測實體 P／E 核心配置、cache 命中率、DRAM 頻寬或 occupancy，也未鎖定 GPU 時脈。因此，負載平衡與 Shared 的結果以實測現象為結論，硬體層面的原因保留為可能解釋。各批資料分開保存，不刪除較慢樣本，也不以重測的較快結果取代原主實驗。

## 成員與分工

| 學號 | 成員 | 負責內容 |
|---|---|---|
| 314551147 | 楊承恩 | Serial、OpenMP、CPU 正確性與擴展性分析、書面報告撰寫與整合 |
| 314551156 | 劉昱萱 | CUDA Basic、GPU 計時與資料傳輸分析、相關簡報與口頭報告 |
| 314560023 | 張介遠 | CUDA Shared、halo 與同步設計、block 比較分析、相關簡報與口頭報告 |

## 參考文獻

- Park et al. (2011), [Design and Performance Evaluation of Image Processing Algorithms on GPUs](https://doi.org/10.1109/TPDS.2010.115).
- Ibrahim et al. (2021), [Gaussian Blur through Parallel Computing](https://doi.org/10.5220/0010513301750179).
- Hartung et al. (2012), [GPU Acceleration of Image Convolution using Spatially-varying Kernel](https://doi.org/10.1109/ICIP.2012.6467202).
