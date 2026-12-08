# ABR MLP and LSTM comparison

## Verified evaluation alignment

Both prediction files contain the same 2,578 unique target timestamps, from 2020-09-15 14:00:00 to 2020-12-31 23:00:00, with identical observed consumption. Metrics below were recomputed from saved predictions. Both notebooks use ABR, a one-hour horizon, 168 historical consumption values and target-hour sine/cosine. Both fit scalers on training data only and select weights using validation loss. The LSTM uses the MLP split file with row-count assertions.

## Test results

                 Model    MAE    RMSE     R2   Bias  Peak_MAE  Peak_RMSE  Peak_Bias
Previous-hour baseline 3.2253  5.8509 0.8456 0.0126    9.7548    13.5151    -3.6932
 Previous-day baseline 5.1701 10.3276 0.5191 0.1750   16.8173    26.7017   -11.5191
Previous-week baseline 5.8603  9.3535 0.6055 0.9857   17.6191    20.5902   -10.4002
                   MLP 3.5417  4.8229 0.8951 0.8479    8.1040    10.3968    -5.1659
                  LSTM 3.2544  5.3132 0.8727 0.4275   10.4348    14.6266    -5.2372

High consumption is defined using the training P90 threshold of 71.908 kWh. There are 69 such test hours.

## Interpretation

The previous-hour baseline has the lowest test MAE. LSTM has lower MAE than MLP, while MLP has lower RMSE and higher R2 than LSTM and all baselines. Thus the preferred model depends on the error criterion. MLP reduces the contribution of large errors but has a positive mean bias. All conclusions refer to these saved single-run experiments.

Hourly MAE (largest values first for each model):

              MLP    LSTM
data_hora                
0          2.3977  1.5249
1          2.3769  1.3854
2          2.3869  1.4949
3          2.3068  1.6126
4          2.2754  1.4719
5          2.8700  2.4242
6          3.0610  3.2179
7          3.6919  3.8489
8          5.8393  9.8459
9          5.7228  7.7412
10         4.9633  3.9232
11         4.6741  4.9449
12         4.4401  3.5408
13         4.3284  2.4870
14         3.3691  3.1519
15         3.6252  2.7850
16         4.2875  4.4512
17         3.9003  3.6935
18         3.3476  2.9326
19         3.5183  2.5401
20         3.3473  2.8157
21         3.1380  2.3309
22         2.5550  2.0691
23         2.5932  1.9086

Monthly MAE:

              MLP    LSTM
data_hora                
2020-09    4.7064  4.7205
2020-10    4.9074  5.2342
2020-11    2.5080  1.5755
2020-12    2.5970  2.1703

## Experimental differences and limitations

MLP uses TensorFlow/Keras, two dense hidden layers (64, 32), 13,057 trainable parameters, no shuffled training batches and scaled calendar inputs. LSTM uses PyTorch, two recurrent layers of 64 units, dropout 0.2, a 32-unit dense head, 53,057 parameters, shuffled training windows and unscaled calendar sine/cosine repeated at every sequence step. Both receive the same underlying information, but training settings and calendar encoding placement differ. Ricardo describes late calendar fusion, whereas this LSTM uses repeated calendar features in the recurrent input. Document this implementation difference.

The timestamp gap on leap day comes from the prepared nominal calendar and does not prove a physical measurement outage. Excluding windows across that gap is shared by both models. Forecasts use newly observed past consumption at each test step. These results concern rolling one-hour-ahead evaluation. The chosen 168-hour lookback follows the shared setup. The delivered runs do not establish that it is optimal over 24 or 48 hours.

Reported training time is about 10.37 seconds for MLP and 343.83 seconds for LSTM. Hardware and framework differ, so this is not a controlled speed comparison. No repeated-seed uncertainty estimate was produced.

## Prototype handoff

MLP includes the .keras model, fitted input/target scalers and ordered feature names. LSTM includes a PyTorch state_dict and architecture code, but the submitted results folder has no fitted scaler artifacts. Vasco should export scaler_lags and scaler_y from the training run with joblib.dump, and save the exact split manifest and dependency versions. The LSTM config mentions data_splits_3.csv while executable code reads data_splits.csv. Correct this metadata label.

The MLP notebook has interactive Colab upload/download cells. The LSTM notebook expects electrical_demand.csv and data_splits.csv in the current directory. These paths need adapting for a repository-based prototype. Saved weights were not executed as part of this comparison.

## Reproduce

Place this folder anywhere within a local checkout, open a terminal at the repository root and run python PATH_TO_THIS_FOLDER/compare_models.py. Required packages are pandas, numpy and matplotlib. It reads the saved model predictions and regenerates comparison outputs without training.

## Additional source checks

All saved test targets match the ABR consumo series in the supplied repository. All three baseline predictions match consumption at exactly 1, 24 and 168 hours before each target timestamp. MLP training, validation and test counts are 12,028, 2,578 and 2,578. LSTM notebook reads the same split boundaries and asserts each count. Peak MAE is 8.1040 for MLP and 10.4348 for LSTM, versus 9.7548 for the previous-hour baseline. Thus MLP is the strongest of these models on high-consumption hours under this definition.
