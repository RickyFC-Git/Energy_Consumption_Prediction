"""Run from the repository root with Python, pandas, numpy and matplotlib."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path.cwd()
mlp_dir = root / 'trabalho/elif/abr_mlp_168h_results'
lstm_dir = root / 'notebooks/resultados_lstm'
out = Path(__file__).resolve().parent
mlp = pd.read_csv(mlp_dir / 'test_predictions.csv', parse_dates=['data_hora']).set_index('data_hora').sort_index()
lstm = pd.read_csv(lstm_dir / 'lstm_abr_168h_test_predictions.csv', parse_dates=['timestamp']).set_index('timestamp').sort_index()
assert mlp.index.is_unique and lstm.index.is_unique
assert mlp.index.equals(lstm.index), 'Test timestamps differ'
assert np.allclose(mlp.actual, lstm.y_true, atol=1e-8, rtol=0), 'Targets differ'
combined = mlp[['actual','Previous-hour baseline','Previous-day baseline','Previous-week baseline','MLP']].copy()
combined['LSTM'] = lstm.y_pred_lstm
assert np.isfinite(combined.to_numpy()).all()
config = json.loads((mlp_dir / 'experiment_config.json').read_text())
threshold = config['peak_threshold']
peak = combined.actual >= threshold
rows=[]
for model in combined.columns.drop('actual'):
    error = combined[model] - combined.actual
    rows.append({'Model':model,'MAE':error.abs().mean(),'RMSE':np.sqrt((error**2).mean()),'R2':1-(error**2).sum()/((combined.actual-combined.actual.mean())**2).sum(),'Bias':error.mean(),'Peak_MAE':error[peak].abs().mean(),'Peak_RMSE':np.sqrt((error[peak]**2).mean()),'Peak_Bias':error[peak].mean()})
metrics=pd.DataFrame(rows)
metrics.to_csv(out/'test_comparison.csv',index=False)
combined.to_csv(out/'aligned_test_predictions.csv')
errors = combined[['MLP','LSTM']].sub(combined.actual,axis=0)
hourly=errors.abs().groupby(errors.index.hour).mean()
hourly.to_csv(out/'hourly_mae.csv')
monthly=errors.abs().groupby(errors.index.to_period('M')).mean()
monthly.to_csv(out/'monthly_mae.csv')
for model in ['MLP','LSTM']:
    detail=pd.DataFrame({'actual':combined.actual,'predicted':combined[model],'error':errors[model],'absolute_error':errors[model].abs()})
    detail.nlargest(10,'absolute_error').to_csv(out/f'{model.lower()}_largest_errors.csv')
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
combined[['actual','MLP','LSTM']].iloc[:168].plot(ax=axes[0,0],title='First seven test days')
axes[0,0].set_ylabel('Hourly electricity consumption (kWh)')
metrics.set_index('Model')[['MAE','RMSE']].plot.bar(ax=axes[0,1],rot=25,title='Same-test comparison')
axes[0,1].set_ylabel('Error (kWh)')
hourly.plot(ax=axes[1,0],title='MAE by nominal hour of day')
axes[1,0].set_ylabel('MAE (kWh)')
metrics.set_index('Model').Peak_MAE.plot.bar(ax=axes[1,1],rot=25,title=f'High consumption ({peak.sum()} hours)')
axes[1,1].set_ylabel('MAE (kWh)')
fig.savefig(out/'comparison.png',dpi=150)
plt.close(fig)
checks={'test_rows':len(combined),'start':str(combined.index.min()),'end':str(combined.index.max()),'identical_test_timestamps':True,'identical_test_targets':True,'peak_threshold_training_p90':threshold,'peak_hours':int(peak.sum())}
(out/'alignment_checks.json').write_text(json.dumps(checks,indent=2))
lines=['# ABR MLP and LSTM comparison','', '## Verified evaluation alignment','',f'Both prediction files contain the same {len(combined):,} unique target timestamps, from {combined.index.min()} to {combined.index.max()}, with identical observed consumption. Metrics below were recomputed from saved predictions. Both notebooks use ABR, a one-hour horizon, 168 historical consumption values and target-hour sine/cosine. Both fit scalers on training data only and select weights using validation loss. The LSTM uses the MLP split file with row-count assertions.','', '## Test results','',metrics.round(4).to_string(index=False),'',f'High consumption is defined using the training P90 threshold of {threshold:.3f} kWh. There are {peak.sum()} such test hours.','', '## Interpretation','', 'The previous-hour baseline has the lowest test MAE. LSTM has lower MAE than MLP, while MLP has lower RMSE and higher R2 than LSTM and all baselines. Thus the preferred model depends on the error criterion. MLP reduces the contribution of large errors but has a positive mean bias. All conclusions refer to these saved single-run experiments.','', 'Hourly MAE (largest values first for each model):','',hourly.round(4).to_string(),'','Monthly MAE:','',monthly.round(4).to_string(),'','## Experimental differences and limitations','','MLP uses TensorFlow/Keras, two dense hidden layers (64, 32), 13,057 trainable parameters, no shuffled training batches and scaled calendar inputs. LSTM uses PyTorch, two recurrent layers of 64 units, dropout 0.2, a 32-unit dense head, 53,057 parameters, shuffled training windows and unscaled calendar sine/cosine repeated at every sequence step. Both receive the same underlying information, but training settings and calendar encoding placement differ. Ricardo describes late calendar fusion, whereas this LSTM uses repeated calendar features in the recurrent input. Document this implementation difference.','','The timestamp gap on leap day comes from the prepared nominal calendar and does not prove a physical measurement outage. Excluding windows across that gap is shared by both models. Forecasts use newly observed past consumption at each test step. These results concern rolling one-hour-ahead evaluation. The chosen 168-hour lookback follows the shared setup. The delivered runs do not establish that it is optimal over 24 or 48 hours.','','Reported training time is about 10.37 seconds for MLP and 343.83 seconds for LSTM. Hardware and framework differ, so this is not a controlled speed comparison. No repeated-seed uncertainty estimate was produced.','','## Prototype handoff','','MLP includes the .keras model, fitted input/target scalers and ordered feature names. LSTM includes a PyTorch state_dict and architecture code, but the submitted results folder has no fitted scaler artifacts. Vasco should export scaler_lags and scaler_y from the training run with joblib.dump, and save the exact split manifest and dependency versions. The LSTM config mentions data_splits_3.csv while executable code reads data_splits.csv. Correct this metadata label.','','The MLP notebook has interactive Colab upload/download cells. The LSTM notebook expects electrical_demand.csv and data_splits.csv in the current directory. These paths need adapting for a repository-based prototype. Saved weights were not executed as part of this comparison.','','## Reproduce','','Place this folder anywhere within a local checkout, open a terminal at the repository root and run python PATH_TO_THIS_FOLDER/compare_models.py. Required packages are pandas, numpy and matplotlib. It reads the saved model predictions and regenerates comparison outputs without training.']
(out/'comparison_report_EN.md').write_text('\n'.join(lines))
print(metrics.round(4).to_string(index=False))
