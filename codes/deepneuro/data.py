import os

import mat73
import numpy as np
import pandas as pd
import scipy

DISCARD_FIRST = 12
MAX_LENGTH = 400

def fix_nan(ts):
	nan_rows = np.where(np.isnan(ts).any(axis=1))[0]
	if nan_rows.size == 0:
		return ts
	col_means = np.nanmean(ts, axis=0)
	col_stds = np.nanstd(ts, axis=0)
	ts[nan_rows] = np.random.normal(col_means, col_stds, size=(nan_rows.size, ts.shape[1]))
	return ts





def read_raw_data_hcp(data_root):
	# Read files
	time_series = {cohort: mat73.loadmat(data_root + f'hcp1003_{cohort.upper()}_LR_dbs80.mat') for cohort in ['gambling', 'motor', 'language', 'social', 'relational', 'emotion']}
	time_series['rest'] = mat73.loadmat(data_root + 'hcp1003_REST1_LR_dbs80.mat')
	time_series['memory'] = mat73.loadmat(data_root + 'hcp1003_WM_LR_dbs80.mat')

	# Get only useful data
	for k in time_series:
		time_series[k] = [i['dbs80ts'] if isinstance(i, dict) else None for i in time_series[k]['subject']]

	# Capitalize keys
	time_series = {k.capitalize(): v for k, v in time_series.items()}

	# Read and normalize control SC
	control_sc = scipy.io.loadmat(data_root + 'SC_dbs80HARDIFULL.mat')['SC_dbs80FULL']
	control_sc = 0.2 * control_sc / control_sc.max()

	return time_series, control_sc.astype(np.float32)

def preprocess_bold_hcp(data):
	# Keep subjects with no missing scans
	subjects_to_keep = np.array(
		[[i is not None for i in data[c]] for c in data],
		dtype=bool
	).all(axis=0)
	# Delete subject 40, who has a shorter scan lenght
	subjects_to_keep[40] = False

	# Process each cohort
	for c in data:
		# Filter subjects
		cohort = [s for s, keep in zip(data[c], subjects_to_keep) if keep]
		# Compute cohort lenght
		t = min(round(np.mean([s.shape[1] for s in cohort])) - DISCARD_FIRST, MAX_LENGTH)
		# Delete transient time points and fix NaNs, and convert to numpy array of float32
		data[c] = np.array([fix_nan(np.array(s)[:, -t:]) for s in cohort], dtype=np.float32)
		if c=='Rest':
			rest_extra = np.array([fix_nan(np.array(s)[:, -2*t:-t]) for s in cohort], dtype=np.float32)

	return data, rest_extra

def read_processed_hcp_data(data_root):
	data, control_sc = read_raw_data_hcp(data_root)
	empirical_bold, rest_extra = preprocess_bold_hcp(data)
	return empirical_bold, rest_extra, control_sc





def read_raw_data_adni(data_root):
	# Read files
	timeseries, ids = [], []
	ids = []
	for i in sorted(os.listdir(data_root + 'tseries\\')):
		timeseries.append(scipy.io.loadmat(data_root + 'tseries\\' + i)['ts'])
		ids.append(int(i.split('_')[0].split('-')[1][-4:]))
	t = round(np.mean([s.shape[1] for s in timeseries])) - DISCARD_FIRST
	timeseries, ids = np.array([s[:,-t:] for s in timeseries], dtype=np.float32), np.array(ids)

	# Read and normalize control SC
	control_sc = scipy.io.loadmat(data_root + 'HCn_connectome_dbs80.mat')['SC']
	control_sc = 0.2 * control_sc / control_sc.max()

	# Read and process metadata
	raw_metadata = pd.read_csv(data_root + 'adni_metadata.csv')
	metadata, is_from_adni3 = [], []
	for i in ids:
		subject_mask = raw_metadata['subject_id'].apply(lambda x: int(x.split('_')[-1])) == i
		bl_mask = raw_metadata['visit'] == 'bl'
		sc_mask = raw_metadata['visit'] == 'sc'
		subject_meta = raw_metadata[subject_mask & (bl_mask | sc_mask)]
		if len(subject_meta) >= 2:
			subject_meta = subject_meta.groupby('subject_id', as_index=False).agg('first')
		subject_id = subject_meta['subject_id'].values[0].split('_')[-1]
		metadata.append(subject_meta.drop(columns=['visit']))
		is_from_adni3.append((int(subject_id)>=6000) and (int(subject_id)<=7500))
	metadata = pd.concat(metadata, axis=0, ignore_index=True)
	metadata['APOE4'] = metadata['GENOTYPE'].apply(lambda x: x.count('4') if isinstance(x, str) else x)
	metadata['SITE'] = metadata['subject_id'].apply(lambda x: x.split('_')[0])

	# Remove non ADNI3 subjects
	timeseries = timeseries[np.array(is_from_adni3) ]
	metadata = metadata[np.array(is_from_adni3)]

	# Convert to the dict format
	cohorts = metadata['DIAGNOSIS'].apply(lambda x: ['', 'HC', 'MCI', 'AD'][int(x)]).values
	timeseries_dict, metadata_dict = {}, {}
	for c in np.unique(cohorts):
		timeseries_dict[c] = timeseries[cohorts == c]
		metadata_dict[c] = metadata[cohorts == c].drop(columns=['GENOTYPE']).reset_index(drop=True)

	return timeseries_dict, control_sc.astype(np.float32), metadata_dict

def read_processed_adni_data(data_root):
	empirical_bold, control_sc, metadata = read_raw_data_adni(data_root)
	return empirical_bold, control_sc, metadata