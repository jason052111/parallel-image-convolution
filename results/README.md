# 實驗資料索引

這個目錄保存原始 CSV、環境紀錄、原始碼快照、衍生統計及圖表。主要成果見 [期末報告](../output/pdf/final_report.pdf)，程式與操作方式見 [重現說明](../docs/REPRODUCING.md)。

## 報告採用的資料

| 實驗 | 來源位置 | 內容與報告對應 |
|---|---|---|
| CPU 原主實驗 | 本目錄的 `serial_*.csv`、`openmp_*.csv` | 影像尺寸、卷積核大小、原 OpenMP 1／2／4／8／16 threads 摘要；不同設定的覆蓋範圍不同 |
| GPU 原主實驗 | [cuda/](cuda/) 下的 `basic_*.csv`、`shared_*.csv` | Basic／Shared 的影像與卷積核實驗；早期摘要只有 kernel、end-to-end 兩種範圍 |
| CPU 4096² 重測 | [recheck_4096_k7/](recheck_4096_k7/) | Serial 與 OpenMP 1 thread，三次獨立重測 |
| GPU 4096² 重測 | [cuda/recheck_4096_k7/](cuda/recheck_4096_k7/) | Basic 與 Shared，三次獨立重測 |
| 初次 block 比較 | [cuda/block_comparison/](cuda/block_comparison/) | 固定 2048²，卷積核 3／7／15／31，16×16 與 32×8 |
| 三批 block 重測 | [cuda/block_stability/20261205_164145/](cuda/block_stability/20261205_164145/) | 2048²，k=7／31，兩版本、兩種 block；報告第 5.7 節 |
| 原傳輸分項 | [cuda/transfer_breakdown/](cuda/transfer_breakdown/) | 2048²、7×7、16×16，各版各範圍 30 次；報告表 8、第 5.6 節 |
| 四批 H2D 重測 | [cuda/transfer_recheck/20261213_232736/](cuda/transfer_recheck/20261213_232736/) | 2048²、7×7、16×16，各版各範圍 100 次，交替執行順序；報告第 5.6 節 |
| CUDA 初始化 | [cuda/startup/](cuda/startup/) | 10 個新程序，各一次初始化 API 區間；報告第 5.6 節 |
| CPU 三批補測 | [openmp_study/20261212_105511_false/](openmp_study/20261212_105511_false/) | 原 static 擴展性、runtime 排程、執行緒診斷、五種影像尺寸的 Serial／OMP4／OMP16；報告第 5.2～5.4 節 |
| OpenMP 驗證 | [validation/openmp_correctness.txt](validation/openmp_correctness.txt) | 原 OpenMP 14 種情境 × 5 種執行緒數，共 70 次比較 |
| 圖表 | [figures/](figures/) | 14 張效能圖，保留早期主圖及補測圖 |

報告的傳輸分項及三批 block 重測共保存 3120 筆原始時間；CPU 補測另保存 3870 筆時間與 16560 筆執行緒紀錄。早期主實驗保留的是中位數、Q1、Q3 等摘要，不將其描述為已有全部逐次時間。

報告來源與 SHA-256 記錄在 [report_sources.json](../docs/final_report/report_sources.json)、[openmp_sources.json](../docs/final_report/openmp_sources.json) 與 [h2d_sources.json](../docs/final_report/h2d_sources.json)。原主圖另有 [figure_sources.json](figures/figure_sources.json)。新批次不會自動取代這些來源。

## OpenMP 補測從哪裡看

[20261212_105511_false/derived/](openmp_study/20261212_105511_false/derived/) 可直接查看整理後的資料：

| 檔案 | 要回答的問題 |
|---|---|
| `static_scaling.csv` | 1／2／4／6／8／12／16 threads 的 static 時間、加速比與效率 |
| `scheduling_comparison.csv` | 相同 runtime 迴圈下，四種排程的效能差異 |
| `image_scaling.csv` | 五種影像尺寸的 Serial、OpenMP 4／16 threads |
| `thread_summary.csv` | 每批、各執行緒的列數與時間摘要 |
| `thread_balance.csv` | 每次迭代的工作列數範圍、完成時間差與同步區間 |
| `original_vs_runtime_static.csv` | 原版 static 與 runtime static 的控制比較，不能當作排程改善 |
| `cpu_summary.csv` | 全部 CPU 效能配置及來源 |
| `analysis_notes.txt` | 批次、探針及 CPU ID 的判讀限制 |

`r1/`、`r2/`、`r3/` 保存三批摘要、`*_samples.csv` 與逐次執行緒紀錄；`manifest.csv` 是配置索引。`environment/`、`source/`、`source_sha256.txt` 與當次 Git 狀態保留量測背景，`COMPLETED.txt` 記錄該批流程已完成。

執行緒診斷是獨立、有探針的量測。每次迭代先算最晚與最早完成的時間差，再取中位數；這不等於把各執行緒完成時間的中位數相減。Thread ID 僅在各自程序內有效，guest CPU ID 不代表已辨識 host P／E 核心。

## 四批傳輸補測

資料位置：[cuda/transfer_recheck/20261213_232736/](cuda/transfer_recheck/20261213_232736/)。固定 2048²、7×7、16×16 block，四批、兩版本、四階段各 100 次，共 3200 筆時間，其中 H2D 為 800 筆。奇數批先 Basic，偶數批先 Shared，兩者循序執行。

**這組補測已納入新版報告第 5.6 節**，新增四批 H2D 比較表及逐次曲線。原 30 次傳輸實驗仍以獨立表圖保留，亦未改寫影像尺寸主實驗。

| 批次 | 執行順序 | Basic H2D 中位數（ms） | Shared H2D 中位數（ms） |
|---|---|---:|---:|
| 1 | Basic → Shared | 1.601 | 1.284 |
| 2 | Shared → Basic | 1.302 | 1.327 |
| 3 | Basic → Shared | 1.489 | 1.486 |
| 4 | Shared → Basic | 1.390 | 1.281 |

本次沒有觀察到 Shared H2D 穩定較慢；逐次時間仍有尖峰，無法僅憑這組量測確定是背景程式、時脈或其他因素造成。

整理結果位於 [derived/](cuda/transfer_recheck/20261213_232736/derived/)：

- [h2d_comparison.csv](cuda/transfer_recheck/20261213_232736/derived/h2d_comparison.csv)：每批兩版本的 H2D 比較。
- [transfer_summary.csv](cuda/transfer_recheck/20261213_232736/derived/transfer_summary.csv)：四階段各自的中位數與分位數。
- [h2d_segments.csv](cuda/transfer_recheck/20261213_232736/derived/h2d_segments.csv)：依執行順序每十次分段，供觀察漂移。
- [h2d_by_iteration.png](cuda/transfer_recheck/20261213_232736/derived/h2d_by_iteration.png)：保留全部正式 H2D 樣本的曲線。

`r1/`～`r4/` 保存摘要與逐次時間。前十次未刪除，分段統計不取代完整 100 次統計；不同批次也不合併。執行前後的環境快照無法還原每一次干擾事件。

## 數據判讀與查核

- 單位為毫秒；MPixels/s 使用 `width × height / (1000 × median_ms)`。
- 主要組態先暖機，再量測 30 次，以排序後線性插值取得中位數、Q1 與 Q3。
- 三批 CPU 影像比較使用各批中位數的中位數及批次範圍；Q1～Q3 與批次範圍是不同定義。
- 原版 static 加速比使用同批 Serial；runtime 排程改善使用同批、同執行緒數的 runtime static。
- CPU 補測與原 GPU 資料時段不同，不能混用 Serial 基準計算配對加速比。
- H2D、kernel、D2H、end-to-end 分別取樣，其中位數不能相加當作單次呼叫的分解。

從 repository 根目錄執行以下命令，只讀取資料，不重跑效能實驗：

```bash
make check-report
python3 scripts/check_transfer_recheck.py results/cuda/transfer_recheck/20261213_232736 --check-only
```
