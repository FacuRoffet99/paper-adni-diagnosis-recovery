from collections.abc import Callable
from itertools import combinations

import matplotlib.pyplot as plt
import numpy
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LogNorm
from sklearn.metrics import confusion_matrix
from statannotations.Annotator import Annotator


def plot_comparisons_across_labels(df: pd.DataFrame,
								 value_column: str,
								 figsize: tuple | None = None,
								 plot_kind: str = 'violin',
								 add_points: bool = True,
								 label_column: str = 'cohort',
								 label_order: list | None = None,
								 test: str = 'Wilcoxon',
								 title: str = '',
								 x_label: str = 'Cohorts',
								 y_label: str = '',
								 y_range: tuple | None = None,
								 palette: str = 'deep',
								 point_size: int = 4,
								 save_path: str | None = None):
	"""
	Generates and saves a comparison plot for a single metric across different cohorts.

	This function creates a violin or box plot
	to visualize the distribution of the metric for each cohort. It performs
	statistical tests for all pairs of cohorts and displays
	the results in a summary table above the plot.

	Args:
		df (pd.DataFrame): The input DataFrame.
		value_column (str): The single column name to be plotted on the y-axis.
		plot_kind (str, optional): The type of main plot ('violin' or 'box').
		add_points (bool, optional): Whether to add or not a strip plot. Defaults to True.
		label_column (str, optional): The column for the x-axis categories (e.g., 'cohort').
		label_order (list, optional): The desired order of x-axis labels.
		test (str, optional): The statistical test to perform. Defaults to 'Wilcoxon'.
		title (str, optional): The plot title.
		x_label (str, optional): The x-axis label.
		y_label (str, optional): The y-axis label.
		y_range (tuple, optional): The y-axis limits, e.g., (0, 1).
		palette (str, optional): The color palette for the plot.
		point_size (int, optional): The size of the points in the stripplot.
		save_path (str, optional): The file path to save the figure.

	"""
	# Setup figure and axes
	order = label_order if label_order is not None else sorted(df[label_column].unique())
	fig, (ax_table, ax_plot) = plt.subplots(
		2, 1, figsize=figsize if figsize is not None else (1.7 * len(order), 7 + 0.3 * len (order)),
		gridspec_kw={'height_ratios': [1.2, 3]}
	)
	sns.set_context("talk")

	# Perform statistical comparisons between labels
	plotting_params = {
		'data': df,
		'x': label_column,
		'y': value_column,
		'order': order
	}
	pairs = list(combinations(order, 2))
	annotator = Annotator(ax_plot, pairs, **plotting_params)
	annotator.configure(
		test=test, 
		comparisons_correction='BH', 
		correction_format='replace',
		text_format='star', 
		loc='inside', 
		verbose=0
	)
	results = annotator.apply_test()

	# Create the main plot
	if plot_kind == 'violin':
		sns.violinplot(**plotting_params, hue=label_column, palette=palette,
					   inner='box', ax=ax_plot, linewidth=1.2)
	elif plot_kind == 'box':
		sns.boxplot(**plotting_params, hue=label_column, palette=palette,
					ax=ax_plot, linewidth=1.2)
	else:
		raise ValueError(f"plot_kind must be 'violin' or 'box', not {plot_kind}")
	if add_points:
		sns.stripplot(**plotting_params, color='k', jitter=True,
					size=point_size, alpha=0.3, ax=ax_plot)

	# Create and display the significance table
	stars_matrix = pd.DataFrame(" ", index=order[1:], columns=order[:-1])
	for result in results.annotations:
		c1, c2 = [str(struct["label"]) for struct in result.structs]
		stars_matrix.loc[c2, c1] = result.text
	pd.plotting.table(ax_table, stars_matrix, loc='center', cellLoc='center',
					  fontsize=15, bbox=[0.2, 0, 0.7, 1])
	ax_table.axis('off')

	# Final customizations
	sns.despine(ax=ax_plot)
	ax_plot.set_title(title, fontsize=22)
	ax_plot.set_xlabel(x_label, fontsize=17)
	ax_plot.set_ylabel(y_label or value_column, fontsize=17)
	ax_plot.tick_params(axis='x', labelsize=12)
	ax_plot.tick_params(axis='y', labelsize=12)
	if y_range:
		ax_plot.set_ylim(y_range)
	fig.tight_layout()

	if save_path:
		plt.savefig(save_path, dpi=300)


def plot_grouped_comparisons_across_labels(df: pd.DataFrame,
										 value_columns: list,
										 group_mapper_func: Callable | None = None,
										 plot_kind: str = 'violin',
										 add_points: bool = True,
										 label_column: str = 'cohort',
										 label_order: list | None = None,
										 title: str = '',
										 x_label: str = 'Cohort',
										 y_label: str = '',
										 y_range: tuple | None = None,
										 palette: str = 'deep',
										 point_size: int = 4,
										 save_path: str | None = None):
	"""
	Generates a grouped comparison plot for multiple metrics within different cohorts.

	This function melts data into a long format, and creates dodged
	violin or box plots. It performs statistical tests between the value_columns
	for each cohort and annotates the significance directly on the plot.

	Args:
		df (pd.DataFrame): The input DataFrame.
		value_columns (list): List of column names to be plotted and compared.
		group_mapper_func (callable, optional): A function to rename groups for the legend.
		plot_kind (str, optional): The type of main plot ('violin' or 'box').
		add_points (bool, optional): Whether to add or not a strip plot. Defaults to True.
		label_column (str, optional): The column for the x-axis categories (e.g., 'cohort').
		label_order (list, optional): The desired order of x-axis labels.
		title (str, optional): The plot title.
		x_label (str, optional): The x-axis label.
		y_label (str, optional): The y-axis label.
		y_range (tuple, optional): The y-axis limits, e.g., (0, 1). If None, auto-scales.
		palette (str, optional): The color palette for the plot.
		point_size (int, optional): The size of the points in the stripplot.
		save_path (str, optional): The file path to save the figure.
	"""
	# 1. Melt Data
	subj_melted = pd.melt(df,
						  id_vars=[label_column],
						  value_vars=value_columns,
						  var_name='Group',
						  value_name='value')
	if group_mapper_func:
		subj_melted['Group'] = subj_melted['Group'].apply(group_mapper_func)

	# 2. Setup figure and axes
	order = label_order if label_order is not None else sorted(df[label_column].unique())
	group_order = sorted(subj_melted['Group'].unique())
	fig, ax_plot = plt.subplots(figsize=(2 + len(order) * len(group_order), 6.5))
	sns.set_context("talk")

	# 3. Perform statistical comparisons between groups
	pairs = [
		((cohort, group1), (cohort, group2))
		for cohort in order
		for group1, group2 in combinations(group_order, 2)
	]
	plotting_params = {
		'data': subj_melted, 'x': label_column, 'y': 'value',
		'order': order, 'hue': 'Group', 'hue_order': group_order,
		'dodge': True
	}
	annotator = Annotator(ax_plot, pairs, **plotting_params)
	annotator.configure(test='Mann-Whitney', text_format='star', loc='outside', verbose=0)
	
	# 4. Create and annotate the main plot
	plot_params = {**plotting_params, 'palette': palette, 'ax': ax_plot, 'linewidth': 1.2}
	if plot_kind == 'violin':
		sns.violinplot(**plot_params, inner='box')
	elif plot_kind == 'box':
		sns.boxplot(**plot_params)
	else:
		raise ValueError(f"plot_kind must be 'violin' or 'box', not {plot_kind}")
	annotator.apply_and_annotate()
	if add_points:
		sns.stripplot(x=label_column, y='value', data=subj_melted, order=order,
					hue='Group', jitter=True, dodge=True,
					palette='dark:k', size=point_size, alpha=0.4, legend=False, ax=ax_plot)

	# 5. Final customizations
	sns.despine(ax=ax_plot)
	ax_plot.legend(loc='best', fontsize=14)
	ax_plot.set_title(title, fontsize=18)
	ax_plot.set_xlabel(x_label, fontsize=14)
	ax_plot.set_ylabel(y_label or value_columns[0], fontsize=14)
	ax_plot.tick_params(axis='x', labelsize=12)
	ax_plot.tick_params(axis='y', labelsize=12)
	if y_range:
		ax_plot.set_ylim(y_range)
	fig.tight_layout()

	if save_path:
		plt.savefig(save_path, dpi=300)


def plot_heatmap(data, axis_values, figsize=None, cmap=None, norm=None, vmin=None, vmax=None, save_path=None):
	plt.figure(figsize=figsize)
	ax = sns.heatmap(
		np.flip(data, axis=0),
		annot=False,
		fmt='.0f' if data.dtype == np.int64 else '.3f',
		cmap=cmap,
		vmin=vmin,
		vmax=vmax,
		linewidths=0,
		linecolor='white',
		annot_kws={'fontsize': 10, 'fontweight': 'bold'},
		norm=LogNorm() if norm is True else None,
		xticklabels=2, yticklabels=2,
		cbar_kws={'format': '%.0f' if data.dtype == np.int64 else '%.3f',
				'pad': 0.03}
	)
	ax.set_xlabel('A', fontsize=25)
	ax.set_ylabel('G', fontsize=25)
	ax.set_xticklabels(axis_values[1][::2], rotation=90, fontsize=20)
	ax.set_yticklabels(np.flip(axis_values[0][::2]), rotation=0, fontsize=20)
	if save_path is not None:
		plt.savefig(save_path, dpi=300, bbox_inches='tight')


def plot_confusion_matrix(
	ground_truths: list | torch.Tensor | numpy.ndarray,
	predictions: list | torch.Tensor | numpy.ndarray,
	classes: list[str],
	path: str | None = None,
	figsize: tuple[int, int] = (16, 16),
	num_size: int = 12) -> plt.Figure:
	"""
	Plots a confusion matrix given the ground truths and the predictions of a classification model.
	It automatically detects whether the inputs are encoded (integers) or decoded (strings).

	Args:
		ground_truths (list | torch.Tensor | numpy.ndarray,): Ground truth (correct) target values.
		predictions (list | torch.Tensor | numpy.ndarray,): Predicted target values from the model.
		classes (list[str]): List of class labels, used for axis and ordering.
		path (str | None, optional): Path to save the confusion matrix image. If None, the plot is not saved. Defaults to None.
		figsize (tuple[int, int], optional): Size of the figure in inches (width, height). Defaults to (16, 16).
		num_size (int, optional): Font size for the annotation numbers in the heatmap. Defaults to 12.

	Returns:
		fig (matplotlib.figure.Figure): The matplotlib Figure object containing the confusion matrix plot.
	"""

	if len(ground_truths)==0 or len(predictions)==0 or len(classes)==0:
		raise ValueError('Inputs are empty.')

	if isinstance(ground_truths[0], str):
		labels = classes
	else:
		labels = np.arange(len(classes))

	cm = confusion_matrix(ground_truths, predictions, labels=labels)
	cm_norm = confusion_matrix(ground_truths, predictions, labels=labels, normalize='true')

	df = pd.DataFrame(cm, index=classes, columns=classes)
	df_norm = pd.DataFrame(cm_norm, index=classes, columns=classes)

	plt.figure(figsize = figsize)
	ax = sns.heatmap(df_norm, annot=df, fmt='d', linewidths=0.5, linecolor='black', cmap='YlGn', vmin=0, vmax=1, annot_kws={"color": "black", "size": num_size})

	for _, spine in ax.spines.items():
		spine.set_visible(True)
		spine.set_color('black')
		spine.set_linewidth(2)

	cbar = ax.collections[0].colorbar
	cbar.outline.set_edgecolor('black')
	cbar.outline.set_linewidth(1.5)

	ax.set_xlabel('Predicted class', fontsize=15)
	ax.set_ylabel('True class', fontsize=15)
	ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='center', fontsize=12)
	ax.set_yticklabels(ax.get_yticklabels(), rotation=0, ha='right', fontsize=12)
	fig = ax.get_figure()
	fig.tight_layout()

	if path is not None:
		plt.savefig(path, dpi=300)

	return fig