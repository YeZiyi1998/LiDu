import numpy as np
import pandas as pd
import os
import sys
import zipfile
import subprocess

from matplotlib import pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from tqdm import tqdm
from copy import deepcopy
import torch
import json
from collections import Counter
import gc
from scipy.stats import norm
import argparse
plt.rcParams['font.family'] = 'DejaVu Sans'

def calculate_acc(graph, calculate_weight=False):
	batch_size, item_size, _ = graph.shape
	acc_values = []

	for i in range(batch_size):
		adj_matrix = graph[i]
		# Calculate the number of neighbors for each node
		degrees = np.sum(adj_matrix, axis=1)
		acc = 0.0
		for j in range(item_size):
			# The index of the neighbor nodes of node j
			neighbor_indices = np.where(adj_matrix[j]>0)[0]
			neighbor_count = len(neighbor_indices)
			if neighbor_count < 2:
				continue
			# The number of edges between neighbor nodes
			inner_edges = 0
			for k in range(neighbor_count):
				for l in range(k + 1, neighbor_count):
					if adj_matrix[neighbor_indices[k], neighbor_indices[l]] >0:
						inner_edges += 1 if not calculate_weight else adj_matrix[neighbor_indices[k], neighbor_indices[l]]
			# Calculate the clustering coefficient of node j and add it to acc
			acc += (2 * abs(inner_edges)) / (neighbor_count * (neighbor_count - 1))

		# Calculate the average clustering coefficient of the current graph
		if item_size > 0:
			acc /= item_size
		acc_values.append(acc)

	return np.array(acc_values)

def calculate_adc(graph, calculate_weight=False):
	batch_size, item_size, _ = graph.shape
	adc_values = []

	for i in range(batch_size):
		adj_matrix = graph[i]
		degrees = np.sum(adj_matrix>0 if calculate_weight==False else adj_matrix, axis=1)
		adc = 0.0

		for j in range(item_size):
			node_degree = degrees[j]
			if node_degree == 0:
				continue
			neighbor_indices = np.where(adj_matrix[j]>0)[0]
			neighbor_weights = adj_matrix[j, neighbor_indices]
			neighbor_degrees = degrees[neighbor_indices]
			adc += np.abs(np.sum(neighbor_weights * neighbor_degrees) / node_degree)

		if item_size > 0:
			adc /= item_size
		adc_values.append(adc)

	return np.array(adc_values)

def calculate_and(graph, calculate_weight=False):
	batch_size, item_size, _ = graph.shape
	and_values = []

	for i in range(batch_size):
		adj_matrix = graph[i]
		degree_of_nodes = np.abs(np.sum(adj_matrix>0 if calculate_weight==False else adj_matrix, axis=1))
		and_score = 0

		for j in range(item_size):
			neighbor_indices = np.where(adj_matrix[j]>0)[0]
			neighbor_degrees = degree_of_nodes[neighbor_indices]
			if len(neighbor_degrees) > 0:
				avg_neighbor_degree = np.mean(neighbor_degrees) if calculate_weight==False else np.sum(neighbor_degrees)/degree_of_nodes[j]
				and_score += avg_neighbor_degree
		if item_size > 0:
			and_score /= item_size
		and_values.append(and_score)

	return np.array(and_values)

def calculate_density(graph, calculate_weight=False):
	batch_size, item_size, _ = graph.shape
	density_values = []
	for i in range(batch_size):
		adj_matrix = graph[i]
		num_edges = np.count_nonzero(adj_matrix) / 2 if calculate_weight==False else np.abs(adj_matrix.sum()/2)
		num_possible_edges = item_size * (item_size - 1) / 2
		density = num_edges / num_possible_edges if num_possible_edges > 0 else 0
		density_values.append(density)
	return np.array(density_values)

def sigmoid(x):
	return 1/(1+np.exp(-x))

def get_graph_sta(graphs, method):
	if method == 'ACC':
		return calculate_acc(graphs)
	if method == 'WACC':
		return calculate_acc(graphs,calculate_weight=True)
	if method == 'ADC':
		return calculate_adc(graphs)
	if method == 'WADC':
		return calculate_adc(graphs,calculate_weight=True)
	if method == 'AND':
		return calculate_and(graphs,calculate_weight=False)
	if method == 'WAND':
		return calculate_and(graphs,calculate_weight=True)
	if method == 'D':
		return calculate_density(graphs,calculate_weight=False)
	if method == 'WD':
		return calculate_density(graphs,calculate_weight=True)
	
def calculate_cosine_similarity(embeddings):
	"""
	Calculate the cosine similarity between a batch of embedding vectors
	:param embeddings: The embedding matrix of shape (item_num, embedding_size)
	:return: The cosine similarity matrix of shape (item_num, item_num)
	"""
	# Calculate the norm of the vectors
	norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
	# Avoid division by zero error
	norms[norms == 0] = 1e-8
	# Normalize the embedding vectors
	normalized_embeddings = embeddings / norms
	# Calculate the cosine similarity
	similarity = np.dot(normalized_embeddings, normalized_embeddings.T)
	return similarity

def get_item_similarity(top_item_embeddings):
	"""
	Calculate the cosine similarity between items in a batch
	:param top_item_embeddings: The embedding matrix of shape (batch_size, item_num, embedding_size)
	:return: The cosine similarity matrix of shape (batch_size, item_num, item_num)
	"""
	batch_size, item_num, _ = top_item_embeddings.shape
	item_similarity = np.zeros((batch_size, item_num, item_num))
	for i in range(batch_size):
		# Get the embedding matrix of the current batch
		batch_embeddings = top_item_embeddings[i]
		# Calculate the cosine similarity matrix of the current batch
		similarity = calculate_cosine_similarity(batch_embeddings)
		# Store the result
		item_similarity[i] = similarity
	return item_similarity

def construct_graph(graphs, item_embeddings, sort_idx, positive_item, save_path):
	if len(graphs):
		return graphs # batch_size * item num * item num
	top_item_idx = sort_idx
	mask = top_item_idx == 0
	item_num = sort_idx.shape[1]
	pos_expanded = positive_item[:, np.newaxis].repeat(item_num, axis=1)

	top_item_idx[mask] = pos_expanded[mask]
	top_item_embeddings = item_embeddings[top_item_idx] # batch_size * item num * emb size
	
	item_similarities = get_item_similarity(top_item_embeddings)# batch size * item num * item num
	similarity_threshold = item_similarities.mean(-1).mean(-1) # batch_size
	mask = item_similarities < similarity_threshold[:,None,None]
	item_similarities[np.where(mask==1)] = 0
	return item_similarities

def calculate_qpp_batch(predictions, positive_item, item_embeddings, save_path='', uq_topK=10, need_qpp=[], ):
	sort_idx = (-predictions).argsort(axis=1)
	sort_predictions = np.take_along_axis(predictions, sort_idx, axis=1)
	top_predictions = sort_predictions[:,:uq_topK]
	graphs = []
	return_qpp = dict()
	
	for qpp_method in need_qpp:
		return_qpp[qpp_method] = []
		if qpp_method == 'smv':
			sigmoid_predictions = sigmoid(top_predictions)
			return_qpp[qpp_method] = (np.abs(np.log(sigmoid_predictions/sigmoid_predictions.mean(axis=-1,keepdims=True)
											))*sigmoid_predictions).mean(axis=-1)
		elif qpp_method == 'nqc':
			return_qpp[qpp_method] = np.std(top_predictions,axis=-1)
		else:
			graphs = construct_graph(graphs, item_embeddings, sort_idx[:,:uq_topK], positive_item, save_path)
			return_qpp[qpp_method] = get_graph_sta(graphs, method=qpp_method)
	return return_qpp

def calculate_qpp(predictions, positive_item, root_dir='', save_path='', uq_topK=10, buffer=True,phase='dev',epoch=0, batch_size=128,
                  qpp_method_list = ['smv','nqc','ACC','ADC','AND','D', 'WACC','WADC','WAND','WD']):
	return_qpp = dict()
	need_qpp = []
	for qpp_method in qpp_method_list:
		qpp_path = os.path.join(save_path, f'{phase}_qpp_{qpp_method}_epoch{epoch}.npy')
		if os.path.exists(qpp_path) and buffer:
			print("Exist %s!"%(qpp_method))
			return_qpp[qpp_method] = np.load(qpp_path)
		else:
			return_qpp[qpp_method] = list()
			need_qpp.append(qpp_method)
	
	if len(set(['ACC','ADC','AND','D', 'WACC','WADC','WAND','WD']) & set(need_qpp))>0:
		# Get item embeddings
		model_path = save_path.split("/")
		try:
			if os.path.exists(os.path.join(root_dir, "model",model_path[-2],model_path[-1]+'.pt')) and 'Yelp' not in model_path[-1]:
				model_dict = torch.load(os.path.join(root_dir, "model",model_path[-2],model_path[-1]+'.pt'))
			else:
				try:
					model_dict = torch.load(os.path.join(root_dir, "model",model_path[-2],model_path[-1].replace('BaseRunner','LargeDataRunner')+'.pt'))
				except:
					model_dict = torch.load(os.path.join(root_dir, "model",model_path[-2],model_path[-1]+'.pt'))
		except:
			print("Load model index=0")
			model_dict = torch.load(os.path.join(root_dir, "model",model_path[-2],model_path[-1]+'_0.pt'))
		if 'BPRMF' in args.model_name or 'SASRec' in args.model_name:
			item_embeddings = model_dict['i_embeddings.weight'].cpu().numpy()
		elif 'LightGCN' in args.model_name:
			item_embeddings = model_dict['encoder.embedding_dict.item_emb'].cpu().numpy()
		elif 'SimpleX' in args.model_name:
			item_embeddings = model_dict['item_embeddings.weight'].cpu().numpy()
		elif 'TiMiRec' in args.model_name:
			item_embeddings = model_dict['interest_extractor.i_embeddings.weight'].cpu().numpy()
	else:
		item_embeddings = []
	
	batch_num = np.ceil(predictions.shape[0]/batch_size).astype(int)
	for batch in tqdm(range(batch_num)):
		batch_predictions = predictions[batch*batch_size:(batch+1)*batch_size]
		batch_pos_items = positive_item[batch*batch_size:(batch+1)*batch_size]
		batch_qpp = calculate_qpp_batch(batch_predictions, batch_pos_items, item_embeddings, 
										save_path=save_path, uq_topK=uq_topK, need_qpp=need_qpp)
		for qpp in need_qpp:
			return_qpp[qpp].extend(batch_qpp[qpp])
	for qpp_method in need_qpp:
		return_qpp[qpp_method] = np.array(return_qpp[qpp_method])
		np.save(os.path.join(save_path, f'{phase}_qpp_{qpp_method}_epoch{epoch}.npy'), return_qpp[qpp_method])
	return return_qpp

# The path of the trained recommendation models
md_path = {
    'BPRMFDropout':{
        'ML1M': ['BPRMFDropout__BaseRunner__ML1M__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'Beauty':['BPRMFDropout__BaseRunner__Beauty__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'Grocery':['BPRMFDropout__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50',
                     'BPRMFDropout__BaseRunner__Grocery__0__lr=0.01__l2=0.0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'XING':['BPRMFDropout__BaseRunner__XING__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'DbBook':['BPRMFDropout__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'Yelp':['BPRMFDropout__BaseRunner__Yelp__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
        'XING':['BPRMFDropout__BaseRunner__XING__0__lr=0.001__l2=0__emb_size=64__uq_dropout=0.2__forward_passes=50'],
    },
    'LightGCNDropout':{
        'Beauty':['LightGCNDropout__BaseRunner__Beauty__0__lr=0.01__l2=0.0__emb_size=64__n_layers=3__uq_dropout=0.2__forward_passes=50',],
        'Grocery':['LightGCNDropout__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__n_layers=3__uq_dropout=0.2__forward_passes=50'],
        'ML1M':['LightGCNDropout__BaseRunner__ML1M__0__lr=0.005__l2=0.0__emb_size=64__n_layers=2__uq_dropout=0.2__forward_passes=50'],
        'DbBook':['LightGCNDropout__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__n_layers=3__uq_dropout=0.2__forward_passes=50'],
		'XING':['LightGCNDropout__BaseRunner__XING__0__lr=0.005__l2=0.0__emb_size=64__n_layers=2__uq_dropout=0.2__forward_passes=50'],
		'Yelp':['LightGCNDropout__BaseRunner__Yelp__0__lr=0.005__l2=0.0__emb_size=64__n_layers=2__uq_dropout=0.2__forward_passes=50']
    },
    'SASRecDropout':{
        'Beauty':['SASRecDropout__BaseRunner__Beauty__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
        'Grocery':['SASRecDropout__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
        'ML1M':['SASRecDropout__BaseRunner__ML1M__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
        'DbBook':['SASRecDropout__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
		'XING':['SASRecDropout__BaseRunner__XING__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
		'Yelp': ['SASRecDropout__BaseRunner__Yelp__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4__uq_dropout=0.2__forward_passes=50'],
    },
    'ComiRecDropout':{
        'ML1M':['ComiRecDropout__BaseRunner__ML1M__0__lr=0.001__l2=0__emb_size=64__attn_size=64__K=3__uq_dropout=0.2__forward_passes=50'],
        'Beauty':['ComiRecDropout__BaseRunner__Beauty__0__lr=0.001__l2=0__emb_size=64__attn_size=64__K=3__uq_dropout=0.2__forward_passes=50'],
        'Grocery':['ComiRecDropout__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__attn_size=64__K=3__uq_dropout=0.2__forward_passes=50'],
        'DbBook':['ComiRecDropout__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__attn_size=64__K=3__uq_dropout=0.2__forward_passes=50'],
    }
}
md_path['SimpleXDropout']={
    'ML1M':['SimpleXDropout__BaseRunner__ML1M__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=50'],
    'Grocery':['SimpleXDropout__BaseRunner__Grocery__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=50'],
    'Beauty':['SimpleXDropout__BaseRunner__Beauty__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=50'],
    'DbBook':['SimpleXDropout__BaseRunner__DbBook__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=50'],
	'XING':['SimpleXDropout__BaseRunner__XING__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=50'],
	'Yelp':['SimpleXDropout__BaseRunner__Yelp__0__lr=0.0002__l2=1e-06__emb_size=64__margin=0.0__gamma=0.8__aggregator=mean__loss_type=CCL__uq_dropout=0.2__forward_passes=40'],
}
md_path['TiMiRecDropout']={
    'DbBook':['TiMiRecDropout__BaseRunner__DbBook__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=50'],
    'Beauty':['TiMiRecDropout__BaseRunner__Beauty__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=50'],
    'Grocery':['TiMiRecDropout__BaseRunner__Grocery__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=50'],
    'ML1M':['TiMiRecDropout__BaseRunner__ML1M__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=50'],
	'XING':['TiMiRecDropout__BaseRunner__XING__0__lr=0.001__l2=1e-06__emb_size=64__K=3__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=40'],
	'Yelp':['TiMiRecDropout__BaseRunner__Yelp__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1__uq_dropout=0.2__forward_passes=50'],
}
md_path['BPRMFEnsemble']={
	'DbBook':['BPRMFEnsemble__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64'],
	'Beauty':['BPRMFEnsemble__BaseRunner__Beauty__0__lr=0.001__l2=0__emb_size=64'],
	'Grocery':['BPRMFEnsemble__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64'],
	'ML1M':['BPRMFEnsemble__BaseRunner__ML1M__0__lr=0.001__l2=0__emb_size=64'],
	'XING':['BPRMFEnsemble__BaseRunner__XING__0__lr=0.001__l2=0__emb_size=64'],
	'Yelp': ['BPRMFEnsemble__BaseRunner__Yelp__0__lr=0.001__l2=0__emb_size=64'],
}
md_path['LightGCNEnsemble']={
	'DbBook':['LightGCNEnsemble__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__n_layers=3'],
	'Beauty':['LightGCNEnsemble__BaseRunner__Beauty__0__lr=0.01__l2=0.0__emb_size=64__n_layers=3'],
	'Grocery':['LightGCNEnsemble__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__n_layers=3'],
	'ML1M':['LightGCNEnsemble__BaseRunner__ML1M__0__lr=0.005__l2=0.0__emb_size=64__n_layers=2'],
}
md_path['SASRecEnsemble']={
	'DbBook':['SASRecEnsemble__BaseRunner__DbBook__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
	'Beauty':['SASRecEnsemble__BaseRunner__Beauty__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
	'Grocery':['SASRecEnsemble__BaseRunner__Grocery__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
	'ML1M':['SASRecEnsemble__BaseRunner__ML1M__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
	'XING':['SASRecEnsemble__BaseRunner__XING__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
	'Yelp':['SASRecEnsemble__BaseRunner__Yelp__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4'],
}
md_path['SimpleXEnsemble']={
	'DbBook':['SimpleXEnsemble__BaseRunner__DbBook__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0__gamma=0.8__aggregator=mean__loss_type=CCL'],
	'Beauty':['SimpleXEnsemble__BaseRunner__Beauty__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0__gamma=0.8__aggregator=mean__loss_type=CCL'],
	'Grocery':['SimpleXEnsemble__BaseRunner__Grocery__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0__gamma=0.8__aggregator=mean__loss_type=CCL'],
	'ML1M':['SimpleXEnsemble__BaseRunner__ML1M__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0__gamma=0.8__aggregator=mean__loss_type=CCL'],
	'XING':['SimpleXEnsemble__BaseRunner__XING__0__lr=0.0001__l2=1e-06__emb_size=64__margin=0__gamma=0.8__aggregator=mean__loss_type=CCL'],
}
md_path['TiMiRecEnsemble']={
	'DbBook':['TiMiRecEnsemble__BaseRunner__DbBook__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1'],
	'Beauty':['TiMiRecEnsemble__BaseRunner__Beauty__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1'],
	'Grocery':['TiMiRecEnsemble__BaseRunner__Grocery__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1'],
	'ML1M':['TiMiRecEnsemble__BaseRunner__ML1M__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1'],
	'XING':['TiMiRecEnsemble__BaseRunner__XING__0__lr=0.001__l2=1e-06__emb_size=64__K=5__temp=0.5__add_pos=1'],
}

def parse_global_args(parser):
	parser.add_argument('--model_name', type=str, default='BPRMF', help='Choose a model.')
	parser.add_argument('--dataset', type=str, default='ML1M', help='Choose a dataset.')
	parser.add_argument('--path_idx',type=int, default=0)
	parser.add_argument('--phase',type=str,default='dev')
	parser.add_argument('--uq_topK',type=int,default=100)
	parser.add_argument('--qpp_method_list',type=str,default='smv,nqc,ACC,ADC,AND,D,WACC,WADC,WAND,WD')
	parser.add_argument('--buffer',type=int,default=1)
	parser.add_argument('--root_dir',type=str,default='../Recommender_training')
	return parser
	
if __name__ == "__main__":
	parser = argparse.ArgumentParser(description='')
	parser = parse_global_args(parser)
	args, extras = parser.parse_known_args()
	model,data = args.model_name, args.dataset
	uq_topK = args.uq_topK
	
	path = md_path[args.model_name][args.dataset][args.path_idx]
	best_epoch = 2025
	key  = f'{data}_{model}{args.path_idx}'
	with open(os.path.join(args.model_name,path+'.txt')) as F:
		for line in F:
			if 'Best Iter' in line:
				best_epoch = int(line.split("\t")[0].split("=")[-1])
				print(line.strip())
	if not os.path.exists(os.path.join(model,path,f'train_uids_epoch{best_epoch}.npy')):
		best_epoch = 2025
		print("Save best results only!")
	print("Best epoch = %d"%(best_epoch))
	
	# load data
	phase= args.phase
	try:
		try:
			predictions = np.load(os.path.join(model,path,f'{phase}_predictions_epoch{best_epoch}.npy'))
		except:
			predictions = np.load(os.path.join(model,path,f'{phase}_predictions_epoch{best_epoch+9}.npy'))
	except:
		F_pred = open(os.path.join(model,path,f'{phase}_predictions_epoch{best_epoch}.txt'))
		predictions = []
		for line in F_pred:
			pred = [float(x) for x in line.split(",")]
			predictions.append(pred)
		predictions = np.array(predictions)
		F_pred.close()
	pos_rankings = pd.read_csv(os.path.join(model, path, f'pos_rank-{model}-{phase}.csv'),sep="\t")
	phase_uids = pos_rankings.user_id.to_numpy()
	if len(phase_uids) != len(predictions):
		raise ValueError(f"{phase} ranking uids not matched!")
	phase_pos_items = pos_rankings.true_positive.to_numpy()
	if len(phase_pos_items) != len(predictions):
		raise ValueError(f"{phase} pos items not matched!")
	qpp_method_list = args.qpp_method_list.split(",")
	calculate_qpp(predictions, phase_pos_items, root_dir = args.root_dir, save_path=os.path.join(model,path), uq_topK=uq_topK, 
               buffer=args.buffer,phase=phase,epoch=best_epoch, batch_size=128,
               qpp_method_list=qpp_method_list)