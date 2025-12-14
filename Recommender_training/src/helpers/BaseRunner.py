import os
import gc
import torch
import torch.nn as nn
import logging
import numpy as np
from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List

from utils import utils
from models.BaseModel import BaseModel


class BaseRunner(object):
	@staticmethod
	def parse_runner_args(parser):
		parser.add_argument('--save_predictions', type=int, default=1)
		parser.add_argument('--save_best_pred_only', type=int, default=0)
		parser.add_argument('--epoch', type=int, default=200,
							help='Number of epochs.')
		parser.add_argument('--check_epoch', type=int, default=1,
							help='Check some tensors every check_epoch.')
		parser.add_argument('--test_epoch', type=int, default=-1,
							help='Print test results every test_epoch (-1 means no print).')
		parser.add_argument('--early_stop', type=int, default=10,
							help='The number of epochs when dev results drop continuously.')
		parser.add_argument('--lr', type=float, default=1e-3,
							help='Learning rate.')
		parser.add_argument('--l2', type=float, default=0,
							help='Weight decay in optimizer.')
		parser.add_argument('--clip_val', type=float, default=1.0,
							help='Clip value in optimizer.')
		parser.add_argument('--batch_size', type=int, default=256,
							help='Batch size during training.')
		parser.add_argument('--eval_batch_size', type=int, default=256,
							help='Batch size during testing.')
		parser.add_argument('--optimizer', type=str, default='Adam',
							help='optimizer: SGD, Adam, Adagrad, Adadelta')
		parser.add_argument('--num_workers', type=int, default=5,
							help='Number of processors when prepare batches in DataLoader')
		parser.add_argument('--pin_memory', type=int, default=0,
							help='pin_memory in DataLoader')
		parser.add_argument('--topk', type=str, default='5,10,20,50',
							help='The number of items recommended to each user.')
		parser.add_argument('--metric', type=str, default='NDCG,HR',
							help='metrics: NDCG, HR')
		parser.add_argument('--save_metrics',type=str, default='NDCG@10,NDCG@50', help='save metrics')
		return parser

	@staticmethod
	def evaluate_method(predictions, topk, metrics, return_list=False) -> Dict[str, float]:
		"""
		:param predictions: (-1, n_candidates) shape, the first column is the score for ground-truth item
		:param topk: top-K value list
		:param metrics: metric string list
		:return: a result dict, the keys are metric@topk, values are metric value if return_list is False, else a list of metric value
		"""
		evaluations = dict()
		gt_rank = (predictions >= predictions[:,0].reshape(-1,1)).sum(axis=-1)
		for k in topk:
			hit = (gt_rank <= k)
			for metric in metrics:
				key = '{}@{}'.format(metric, k)
				evaluations[key] = []
				if metric == 'HR':
					evaluations[key] = hit
				elif metric == 'NDCG':
					evaluations[key] = hit / np.log2(gt_rank + 1)
				else:
					raise ValueError('Undefined evaluation metric: {}.'.format(metric))
		return evaluations if return_list else {k: np.mean(v) for k, v in evaluations.items()}

	def __init__(self, args):
		self.save_predictions = args.save_predictions
		self.save_best_pred_only = args.save_best_pred_only
		self.train_models = args.train
		self.epoch = args.epoch
		self.check_epoch = args.check_epoch
		self.test_epoch = args.test_epoch
		self.early_stop = args.early_stop
		self.learning_rate = args.lr
		self.batch_size = args.batch_size
		self.eval_batch_size = args.eval_batch_size
		self.l2 = args.l2
		self.clip_val = args.clip_val
		self.optimizer_name = args.optimizer
		self.num_workers = args.num_workers
		self.pin_memory = args.pin_memory
		self.topk = [int(x) for x in args.topk.split(',')]
		self.metrics = [m.strip().upper() for m in args.metric.split(',')]
		self.main_metric = '{}@{}'.format(self.metrics[0], self.topk[0])  # early stop based on main_metric
		self.save_metrics = args.save_metrics.split(',')
		self.time = None  # will store [start_time, last_step_time]
		self.current_epoch = 2025
		self.log_path = os.path.dirname(args.log_file) # path to save predictions
		self.save_appendix = args.log_file.split("/")[-1].replace('.txt','') # appendix for prediction saving

	def _check_time(self, start=False):
		if self.time is None or start:
			self.time = [time()] * 2
			return self.time[0]
		tmp_time = self.time[1]
		self.time[1] = time()
		return self.time[1] - tmp_time

	def _build_optimizer(self, model):
		logging.info('Optimizer: ' + self.optimizer_name)
		optimizer = eval('torch.optim.{}'.format(self.optimizer_name))(
			model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
		return optimizer

	def train(self, data_dict: Dict[str, BaseModel.Dataset], model_name: str):
		models = data_dict['train'].models
		main_metric_results, dev_results = list(), list()
		self._check_time(start=True)
		try:
			for epoch in range(self.epoch):
				if self.save_best_pred_only==0:
					self.current_epoch = epoch + 1
				else:
					self.current_epoch = 2025 # to save predictions once
				# Fit
				self._check_time()
				gc.collect()
				torch.cuda.empty_cache()
				loss_all, loss_lst, train_uid_lst = self.fit(data_dict['train'], epoch=epoch + 1, return_loss_lst=True)
				if np.isnan(loss_all).any():
					logging.info("Loss is Nan. Stop training at %d."%(epoch+1))
					break
				training_time = self._check_time()
				# Record dev results
				dev_result = self.evaluate(data_dict['dev'], self.topk, self.metrics, main_metric_results)
				dev_results.append(dev_result)
				main_metric_results.append(dev_result[self.main_metric])
				loss_str = ['%.4f'%(loss) for loss in loss_all]
				logging_str = 'Epoch {:<5} loss={} [{:<3.1f} s]	dev=({})'.format(
					epoch + 1, ",".join(loss_str), training_time, utils.format_metric(dev_result))

				# Test
				if self.test_epoch > 0 and epoch % self.test_epoch  == 0:
					test_result = self.evaluate(data_dict['test'], self.topk, self.metrics)
					logging_str += ' test=({})'.format(utils.format_metric(test_result))
				testing_time = self._check_time()
				logging_str += ' [{:<.1f} s]'.format(testing_time)

				# Save model, training results and early stop
				if self.save_predictions>0: 
					if self.save_best_pred_only==0 or main_metric_results[-1] == max(main_metric_results):
						save_path = models[0].log_dir
						np.save(os.path.join(save_path,f"train_losses_epoch{self.current_epoch}.npy"), loss_lst)
						np.save(os.path.join(save_path,f"train_uids_epoch{self.current_epoch}.npy"), train_uid_lst)
				if max(main_metric_results) == main_metric_results[-1]:
					for model in models:
						model.save_model()
					logging_str += ' *'
				logging.info(logging_str)

				if self.early_stop > 0 and self.eval_termination(main_metric_results):
					logging.info("Early stop at %d based on dev result." % (epoch + 1))
					break
		except KeyboardInterrupt:
			logging.info("Early stop manually")
			exit_here = input("Exit completely without evaluation? (y/n) (default n):")
			if exit_here.lower().startswith('y'):
				logging.info(os.linesep + '-' * 45 + ' END: ' + utils.get_time() + ' ' + '-' * 45)
				exit(1)

		# Find the best dev result across iterations
		best_epoch = main_metric_results.index(max(main_metric_results))
		logging.info(os.linesep + "Best Iter(dev)={:>5}\t dev=({}) [{:<.1f} s] ".format(
			best_epoch + 1, utils.format_metric(dev_results[best_epoch]), self.time[1] - self.time[0]))
		for model in models:
			model.load_model()

	def fit(self, dataset: BaseModel.Dataset, epoch=-1, return_loss_lst=False) -> float:
		models = dataset.models
		if models[0].optimizer is None:
			for model in models:
				model.optimizer = self._build_optimizer(model)
		dataset.actions_before_epoch()  # must sample before multi thread start

		loss_lst_all, user_id_all = list(), list()
		for model in models:
			model.train()
			model.disable_uncertainty_calculation()
			loss_lst = list()
			dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
							collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
			user_ids= list()
			for batch in tqdm(dl, leave=False, desc='Epoch {:<3}'.format(epoch), ncols=100, mininterval=1):
				batch = utils.batch_to_gpu(batch, model.device)
				model.optimizer.zero_grad()
				out_dict = model(batch)
				loss, sample_losses = model.loss(out_dict, return_lst=True)
				if 'VBLL' in model.model_mode:
					loss.backward()
					torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_val)						
					model.optimizer.step()
					loss_lst.append(loss.item())
				else:
					loss.backward()
					model.optimizer.step()
					loss_lst.extend(sample_losses.detach().cpu().data.numpy())
				batch_user_ids = batch['user_id'].cpu().data.numpy()
				user_ids.extend(batch_user_ids)
				del batch
				gc.collect()
				torch.cuda.empty_cache()
			loss_lst_all.append(np.array(loss_lst))
			user_id_all.append(np.array(user_ids))

		if return_loss_lst:
			return np.array(loss_lst_all).mean(axis=-1), np.array(loss_lst_all), np.array(user_id_all)
		return np.array(loss_lst_all).mean(axis=-1)

	def eval_termination(self, criterion: List[float]) -> bool:
		if len(criterion) > self.early_stop and utils.non_increasing(criterion[-self.early_stop:]):
			return True
		elif len(criterion) - criterion.index(max(criterion)) > self.early_stop:
			return True
		return False

	def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list, main_metric_results: list) -> Dict[str, float]:
		"""
		Evaluate the results for an input dataset.
		:return: result dict (key: metric@k)
		"""
		predictions, uncertainties, user_ids = self.predict(dataset)
		evaluations = self.evaluate_method(predictions, topks, metrics, return_list=True)
		if self.save_predictions>0:
			if self.save_best_pred_only==0 or len(main_metric_results)==0 or max(main_metric_results) <= np.mean(evaluations[self.main_metric]):
				save_path = dataset.models[0].log_dir
				np.save(os.path.join(save_path,f"{dataset.phase}_predictions_epoch{self.current_epoch}.npy") ,predictions)
				np.save(os.path.join(save_path,f"{dataset.phase}_uncertainties_epoch{self.current_epoch}.npy"), uncertainties)
				for save_metric in self.save_metrics:
					np.save(os.path.join(save_path,f"{dataset.phase}_evaluations_{save_metric}_epoch{self.current_epoch}.npy"), evaluations[save_metric])
				if self.current_epoch <= 1 or self.current_epoch == 2025:
					np.save(os.path.join(save_path,f"{dataset.phase}_user_ids_epoch{self.current_epoch}.npy"), user_ids)
		return {k:np.mean(v) for k, v in evaluations.items()}

	def predict(self, dataset):
		"""
		Predict the results for an input dataset. Return predictions, uncertainties, and evaluations
		# uq_calculate: list of uncertainty calculation methods, set to [] if no uncertainty calculation is needed
		"""
		for model in dataset.models:
			model.eval()
			model.enable_uncertainty_calculation()	
		predictions, point_uncertainties, user_ids = list(), list(), list()
		dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
						collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
			if self.current_epoch in [1,2025]:
				user_ids.extend(batch['user_id'].cpu().data.numpy())
			if len(dataset.models) > 1: # Ensemble calculated separately for each model
				batch_predictions = list()
				for model in dataset.models:
					if hasattr(model,'inference'):
						prediction_dict = model.inference(utils.batch_to_gpu(batch, model.device),) 
					else:
						prediction_dict = model(utils.batch_to_gpu(batch, model.device),)
					batch_predictions.append(prediction_dict['prediction'])
				batch_predictions = torch.stack(batch_predictions, dim=0)
				predictions.extend(batch_predictions.mean(dim=0).cpu().data.numpy())
				point_uncertainties.extend(batch_predictions.var(dim=0).cpu().data.numpy())
			else:
				model = dataset.models[0]
				if hasattr(model,'inference'):
					prediction_dict = model.inference(utils.batch_to_gpu(batch, model.device),) 
				else:
					prediction_dict = model(utils.batch_to_gpu(batch, model.device),)
				predictions.extend(prediction_dict['predictions'].cpu().data.numpy())
				point_uncertainties.extend(prediction_dict['uncertainties'].cpu().data.numpy()) # point uncertainty
			del batch
			del prediction_dict
			gc.collect()
			torch.cuda.empty_cache()

		predictions, point_uncertainties = np.array(predictions), np.array(point_uncertainties)
		if dataset.models[0].test_all:
			rows, cols = list(), list()
			for i, u in enumerate(dataset.data['user_id']):
				clicked_items = list(dataset.corpus.train_clicked_set[u] | dataset.corpus.residual_clicked_set[u])
				idx = list(np.ones_like(clicked_items) * i)
				rows.extend(idx)
				cols.extend(clicked_items)
			predictions[rows, cols] = -np.inf
			point_uncertainties[rows, cols] = -np.inf
		for model in dataset.models:
			model.disable_uncertainty_calculation()
		return predictions, point_uncertainties, user_ids

	def ranking_save(self, dataset, result_path, sep_str, neg_items=None, sample_times=10):
		for model in dataset.models:
			model.eval()
			model.enable_uncertainty_calculation()	
		dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False, num_workers=self.num_workers,
						collate_fn=dataset.collate_batch, pin_memory=self.pin_memory)
		with open(result_path, 'a') as F:
			for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
				if len(dataset.models) > 1: # Ensemble calculated separately for each model
					batch_predictions = list()
					for model in dataset.models:
						if hasattr(model,'inference'):
							prediction_dict = model.inference(utils.batch_to_gpu(batch, model.device),) 
						else:
							prediction_dict = model(utils.batch_to_gpu(batch, model.device),)
						batch_predictions.append(prediction_dict['prediction'])
					prediction = torch.stack(batch_predictions, dim=0).mean(dim=0).cpu().data.numpy()
				else:
					model = dataset.models[0]
					if hasattr(model,'inference'):
						prediction_dict = model.inference(utils.batch_to_gpu(batch, model.device),) 
					else:
						prediction_dict = model(utils.batch_to_gpu(batch, model.device),)
					prediction = prediction_dict['predictions'].cpu().data.numpy()
				rows, cols = list(), list()
				for i, u in enumerate(batch['user_id'].cpu().data.numpy()):
					clicked_items = list(dataset.corpus.train_clicked_set[u] | dataset.corpus.residual_clicked_set[u])
					idx = list(np.ones_like(clicked_items) * i)
					rows.extend(idx)
					cols.extend(clicked_items)
				prediction[rows, cols] = -np.inf
				gt_rank = (prediction >= prediction[:,0].reshape(-1,1)).sum(axis=-1)
				users, items = batch['user_id'].cpu().data.numpy(), batch['item_id'].cpu().data.numpy()
				for i in range(len(users)):
					if neg_items == None:
						user, true_positive, positive_rank  = str(users[i]), str(items[i,0]), str(gt_rank[i])
						line = sep_str.join([user, true_positive, positive_rank])+"\n"
					else:
						positive_ranks = []
						for _ in range(sample_times):
							select_idxs = [0]+np.random.choice(np.arange(1,len(items[i])), neg_items, replace=False).tolist()
							u = users[i]
							clicked_items = set(dataset.corpus.train_clicked_set[u] | dataset.corpus.residual_clicked_set[u])
							for idx in range(1,len(select_idxs)):
								while select_idxs[idx] in (clicked_items | set(select_idxs[:idx])):
									select_idxs[idx] = np.random.choice(np.arange(1,len(items[i])))
							item_scores = prediction[i][select_idxs]
							user, true_positive, positive_rank = str(users[i]), str(items[i][0]), str((item_scores>=item_scores[0]).sum())
							positive_ranks.append(positive_rank)
						line = sep_str.join([user, true_positive, " ".join(positive_ranks)])+"\n"
					F.write(line)
				del prediction_dict
				del batch
				gc.collect()
				torch.cuda.empty_cache()


	def print_res(self, dataset: BaseModel.Dataset) -> str:
		"""
		Construct the final result string before/after training
		:return: test result string
		"""
		result_dict = self.evaluate(dataset, self.topk, self.metrics, [])
		res_str = '(' + utils.format_metric(result_dict) + ')'
		return res_str
