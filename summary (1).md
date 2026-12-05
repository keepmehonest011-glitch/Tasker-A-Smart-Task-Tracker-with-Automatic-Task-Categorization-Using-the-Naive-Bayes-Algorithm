# TaskWise results

Rows 181 | train 144 | test 37

## Held-out metrics (full training set)

{'accuracy': 0.6756756756756757, 'macro_precision': 0.6732026143790849, 'macro_recall': 0.6688034188034188, 'macro_f1': 0.6084291187739463}

## Training-size comparison

 size  draws  accuracy_mean  accuracy_std  macro_f1_mean  macro_f1_std  train_ms_mean  train_ms_std  train_ms_median  predict_ms_mean  predict_ms_std  predict_ms_median  tracemalloc_peak_kib  rss_delta_mb_mean  rss_delta_mb_std  model_size_kib  vocabulary_size
   50     10         0.6081        0.0427         0.5588        0.0502         5.2908        1.4148           5.0364           0.4722          0.2109             0.4154               47.7705             0.1844            0.0186         10.1963              152
  100     10         0.7000        0.0392         0.6564        0.0517         5.2262        0.9657           5.0666           0.4347          0.1271             0.3893               76.4590             0.2023            0.0188         16.6924              262
  144      1         0.6757        0.0000         0.6084        0.0000         5.7623        0.7350           5.6845           0.4468          0.1179             0.4036               93.1973             0.2352            0.0292         20.5986              327

Scratch vs scikit-learn prediction agreement: 1.0000
