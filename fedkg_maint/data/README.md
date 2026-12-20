# Data provenance

The sandbox used to develop this project could not reach NASA / Kaggle, so the files here were taken from public GitHub
mirrors of the official datasets (C-MAPSS: jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction; Azure PdM:
mado510/MicrosoftAzurePredictiveMaintenance). Row counts match the official files:

| file | rows |
|---|---|
| cmapss/train_FD001..FD004.txt | 20631 / 53759 / 24720 / 61249 |
| cmapss/test_FD001..FD004.txt  | 13096 / 33991 / 16596 / 41214 |
| azure/PdM_telemetry.csv | 876100 (+ header) |
| azure/PdM_errors.csv / PdM_failures.csv / PdM_maint.csv / PdM_machines.csv | 3919 / 761 / 3286 / 100 (+ header) |

To use the official copies instead, download them and overwrite these files keeping the same names:
* C-MAPSS: https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data  (train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt)
* Azure PdM: https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance  (the five PdM_*.csv files)

Delete `azure/.arrays_cache.npz` if you replace the Azure files (it is rebuilt automatically on first use).
