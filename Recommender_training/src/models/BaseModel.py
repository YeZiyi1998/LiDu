import torch
import logging
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset as BaseDataset
from torch.nn.utils.rnn import pad_sequence
from typing import List
try:
	import vbll
except:
	pass

from utils import utils
from helpers.BaseReader import BaseReader

class BaseModel(nn.Module):
	reader, runner = None, None  # choose helpers in specific model classes
	extra_log_args = []

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--model_path', type=str, default='',
							help='Model save path.')
		parser.add_argument('--buffer', type=int, default=1,
							help='Whether to buffer feed dicts for dev/test')
		parser.add_argument('--ensemble_num', type=int, default=5,)
		return parser

	@staticmethod
	def init_weights(m):
		if 'Linear' in str(type(m)):
			nn.init.normal_(m.weight, mean=0.0, std=0.01)
			if m.bias is not None:
				nn.init.normal_(m.bias, mean=0.0, std=0.01)
		elif 'Embedding' in str(type(m)):
			nn.init.normal_(m.weight, mean=0.0, std=0.01)

	def __init__(self, args, corpus: BaseReader):
		super(BaseModel, self).__init__()
		self.device = args.device
		self.model_path = args.model_path
		self.buffer = args.buffer
		self.optimizer = None

	"""
	Key Methods
	"""
	def _define_params(self):
		pass

	def forward(self, feed_dict: dict) -> dict:
		"""
		:param feed_dict: batch prepared in Dataset
		:return: out_dict, including prediction with shape [batch_size, n_candidates]
		"""
		pass

	def loss(self, out_dict: dict) -> torch.Tensor:
		pass

	"""
	Auxiliary Methods
	"""
	def customize_parameters(self) -> list:
		# customize optimizer settings for different parameters
		weight_p, bias_p = [], []
		for name, p in filter(lambda x: x[1].requires_grad, self.named_parameters()):
			if 'bias' in name:
				bias_p.append(p)
			else:
				weight_p.append(p)
		optimize_dict = [{'params': weight_p}, {'params': bias_p, 'weight_decay': 0}]
		return optimize_dict

	def save_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		utils.check_dir(model_path)
		torch.save(self.state_dict(), model_path)
		# logging.info('Save model to ' + model_path[:50] + '...')

	def load_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		self.load_state_dict(torch.load(model_path))
		logging.info('Load model from ' + model_path)

	def count_variables(self) -> int:
		total_parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
		return total_parameters

	def actions_after_train(self):  # e.g., save selected parameters
		pass

	"""
	Define Dataset Class
	"""
	class Dataset(BaseDataset):
		def __init__(self, models, corpus, phase: str):
			self.models = models  # model object reference
			self.corpus = corpus  # reader object reference
			self.phase = phase  # train / dev / test

			self.buffer_dict = dict()
			if phase in corpus.data_df:
				self.data = corpus.data_df[phase].to_dict('list')
			# ↑ DataFrame is not compatible with multi-thread operations

		def __len__(self):
			if type(self.data) == dict:
				for key in self.data:
					return len(self.data[key])
			return len(self.data)

		def __getitem__(self, index: int) -> dict:
			if self.models[0].buffer and self.phase != 'train':
				return self.buffer_dict[index]
			return self._get_feed_dict(index)

		# ! Key method to construct input data for a single instance
		def _get_feed_dict(self, index: int) -> dict:
			pass

		# Called after initialization
		def prepare(self):
			if self.models[0].buffer and self.phase != 'train':
				for i in tqdm(range(len(self)), leave=False, desc=('Prepare ' + self.phase)):
					self.buffer_dict[i] = self._get_feed_dict(i)

		# Called before each training epoch (only for the training dataset)
		def actions_before_epoch(self):
			pass

		# Collate a batch according to the list of feed dicts
		def collate_batch(self, feed_dicts: List[dict]) -> dict:
			feed_dict = dict()
			for key in feed_dicts[0]:
				if isinstance(feed_dicts[0][key], np.ndarray):
					tmp_list = [len(d[key]) for d in feed_dicts]
					if any([tmp_list[0] != l for l in tmp_list]):
						stack_val = np.array([d[key] for d in feed_dicts], dtype=np.object)
					else:
						stack_val = np.array([d[key] for d in feed_dicts])
				else:
					stack_val = np.array([d[key] for d in feed_dicts])
				if stack_val.dtype == np.object:  # inconsistent length (e.g., history)
					feed_dict[key] = pad_sequence([torch.from_numpy(x) for x in stack_val], batch_first=True)
				else:
					feed_dict[key] = torch.from_numpy(stack_val)
			feed_dict['batch_size'] = len(feed_dicts)
			feed_dict['phase'] = self.phase
			return feed_dict

class GeneralModel(BaseModel):
	reader, runner = 'BaseReader', 'BaseRunner'

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--num_neg', type=int, default=1,
							help='The number of negative items during training.')
		parser.add_argument('--test_all', type=int, default=0,
							help='Whether testing on all the items.')
		return BaseModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.user_num = corpus.n_users
		self.item_num = corpus.n_items
		self.num_neg = args.num_neg
		self.test_all = args.test_all

	def loss(self, out_dict, return_lst=False):
		"""
		BPR ranking loss with optimization on multiple negative samples (a little different now to follow the paper ↓)
		"Recurrent neural networks with top-k gains for session-based recommendations"
		:param out_dict: contain prediction with [batch_size, -1], the first column for positive, the rest for negative
		:return:
		"""
		predictions = out_dict['prediction']
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
		neg_softmax = (neg_pred - neg_pred.max()).softmax(dim=1)
		loss_lst = -((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1).log()
		if return_lst:
			return loss_lst.mean(), loss_lst
		return loss_lst.mean() 

	class Dataset(BaseModel.Dataset):
		def _get_feed_dict(self, index):
			user_id, target_item = self.data['user_id'][index], self.data['item_id'][index]
			if self.phase != 'train' and self.models[0].test_all:
				neg_items = np.arange(1, self.corpus.n_items)
			else:
				neg_items = self.data['neg_items'][index]
			item_ids = np.concatenate([[target_item], neg_items]).astype(int)
			feed_dict = {
				'user_id': user_id,
				'item_id': item_ids
			}
			return feed_dict

		# Sample negative items for all the instances
		def actions_before_epoch(self):
			neg_items = np.random.randint(1, self.corpus.n_items, size=(len(self), self.models[0].num_neg))
			for i, u in enumerate(self.data['user_id']):
				clicked_set = self.corpus.train_clicked_set[u]  # neg items are possible to appear in dev/test set
				# clicked_set = self.corpus.clicked_set[u]  # neg items will not include dev/test set
				for j in range(self.models[0].num_neg):
					while neg_items[i][j] in clicked_set:
						neg_items[i][j] = np.random.randint(1, self.corpus.n_items)
			self.data['neg_items'] = neg_items
   
	def enable_uncertainty_calculation(self):
		pass

	def disable_uncertainty_calculation(self):
		pass

class DropoutModel(GeneralModel):

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--uq_dropout', type=float, default=0.2,
							help='Dropout rate for uncertainty (1 - keep probability).')
		parser.add_argument('--forward_passes', type=int, default=50,
							help='Number of forward passes to estimate uncertainty.')
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.forward_passes = args.forward_passes
		self.uq_dropout = args.uq_dropout
		self.u_dropout = nn.Dropout(p=self.uq_dropout)

	def inference(self, feed_dict):
		predictions_pass = list()
		for _ in range(self.forward_passes):
			prediction = self.forward(feed_dict)['prediction']
			predictions_pass.append(prediction)
		predictions_pass = torch.stack(predictions_pass, dim=0)
		predictions = torch.mean(predictions_pass, dim=0)
		uncertainty = torch.var(predictions_pass, dim=0)
		return {'predictions': predictions, 'uncertainties': uncertainty}

	def enable_uncertainty_calculation(self):
		self.u_dropout.train()

	def disable_uncertainty_calculation(self):
		self.u_dropout.eval()

class SequentialModel(GeneralModel):
	reader = 'SeqReader'

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=20,
							help='Maximum length of history.')
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.history_max = args.history_max

	class Dataset(GeneralModel.Dataset):
		def __init__(self, models, corpus, phase):
			super().__init__(models, corpus, phase)
			idx_select = np.argwhere(np.array(self.data['position']) == 0).reshape(-1)  # history length must be non-zero
			print(idx_select)
			print(type(idx_select))
			if len(idx_select) > 0:
				for key in self.data:
					[self.data[key].pop(i) for i in sorted(idx_select, reverse=True)]

		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			pos = self.data['position'][index]
			user_seq = self.corpus.user_his[feed_dict['user_id']][:pos]
			if self.models[0].history_max > 0:
				user_seq = user_seq[-self.models[0].history_max:]
			feed_dict['history_items'] = np.array([x[0] for x in user_seq])
			feed_dict['history_times'] = np.array([x[1] for x in user_seq])
			feed_dict['lengths'] = len(feed_dict['history_items'])
			return feed_dict

class SeqDropoutModel(SequentialModel, DropoutModel):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=20,
							help='Maximum length of history.')
		return DropoutModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self.forward_passes = args.forward_passes
		self.uq_dropout = args.uq_dropout
		self.u_dropout = nn.Dropout(p=self.uq_dropout)

class VBLLModel(GeneralModel):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--reg_weight', type=float, default=1e-6)
		parser.add_argument('--prior_scale', type=float, default=1.)
		parser.add_argument('--wishart_scale', type=float, default=0.1)
		parser.add_argument('--bpr_weight', type=float, default=0)
		parser.add_argument('--elbo_weight', type=float, default=1)
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		self.bpr_weight = args.bpr_weight
		self.elbo_weight = args.elbo_weight
		super().__init__(args, corpus)
    
	def inference(self, feed_dict):
		out_dict = self.forward(feed_dict)
		if 'output' in out_dict:
			predictions, output = out_dict['prediction'], out_dict['output']
			uncertainty = output.predictive.covariance.squeeze().view(feed_dict['batch_size'], -1) 
		else:
			predictions = out_dict['prediction']
			uncertainty = torch.zeros(predictions.shape).to(self.device)
		return {'predictions': predictions, 'uncertainties': uncertainty}

	def customize_parameters(self) -> list:
		# customize optimizer settings for different parameters
		weight_p, bias_p, output_layers = [], [], []
		for name, p in filter(lambda x: x[1].requires_grad, self.named_parameters()):
			if 'bias' in name:
				bias_p.append(p)
			elif 'out_layer' in name:
				output_layers.append(p)
			else:
				weight_p.append(p)
		optimize_dict = [{'params': weight_p}, {'params': bias_p, 'weight_decay': 0},
                   {'params':output_layers, 'weight_decay': 0}]
		return optimize_dict

	def loss(self, out_dict, return_lst=False):
		output = out_dict['output']
		y = torch.zeros(out_dict['batch_size'], out_dict['item_num']).to(self.device)
		y[:, 0] = 1
		loss = output.train_loss_fn(y.view(-1,1))
		bpr_loss = super().loss(out_dict)
		if return_lst:
			return self.elbo_weight*loss+self.bpr_weight*bpr_loss, None 
		else:
			return self.elbo_weight*loss+self.bpr_weight*bpr_loss

class SeqVBLLModel(SequentialModel, VBLLModel):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=20,
							help='Maximum length of history.')
		return VBLLModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self.bpr_weight = args.bpr_weight
		self.elbo_weight = args.elbo_weight

	def customize_parameters(self) -> list:
		# customize optimizer settings for different parameters
		weight_p, bias_p, output_layers = [], [], []
		for name, p in filter(lambda x: x[1].requires_grad, self.named_parameters()):
			if 'bias' in name:
				bias_p.append(p)
			elif 'out_layer' in name:
				output_layers.append(p)
			else:
				weight_p.append(p)
		optimize_dict = [{'params': weight_p}, {'params': bias_p, 'weight_decay': 0},
                   {'params':output_layers, 'weight_decay': 0}]
		return optimize_dict
	
	def cal_bpr_loss(self, out_dict, return_lst=False):
		predictions = out_dict['prediction']
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
		neg_softmax = (neg_pred - neg_pred.max()).softmax(dim=1)
		loss_lst = -((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1).log()
		if return_lst:
			return loss_lst.mean(), loss_lst
		return loss_lst.mean() 

	def loss(self, out_dict, return_lst=False):
		output = out_dict['output']
		y = torch.zeros(out_dict['batch_size'], out_dict['item_num']).to(self.device)
		y[:, 0] = 1
		loss = output.train_loss_fn(y.view(-1,1))
		bpr_loss = self.cal_bpr_loss(out_dict)
		if return_lst:
			return self.elbo_weight*loss+self.bpr_weight*bpr_loss, None 
		else:
			return self.elbo_weight*loss+self.bpr_weight*bpr_loss
