import os
import logging
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from models.BaseModel import SequentialModel,SeqDropoutModel,SeqVBLLModel
from utils import layers
try:
	import vbll
except:
	pass

class TiMiRecBase(object):
	@staticmethod
	def parse_timirec_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--attn_size', type=int, default=8,
							help='Size of attention vectors.')
		parser.add_argument('--K', type=int, default=5,
							help='Number of hidden interests.')
		parser.add_argument('--add_pos', type=int, default=1,
							help='Whether add position embedding in extractor.')
		parser.add_argument('--add_trm', type=int, default=1,
							help='Whether add the transformer layer in extractor.')
		parser.add_argument('--temp', type=float, default=1,
							help='Temperature in knowledge distillation loss.')
		parser.add_argument('--n_layers', type=int, default=1,
							help='Number of the projection layer.')
		parser.add_argument('--stage', type=str, default='finetune',
							help='Training stage: pretrain / finetune.')
		return parser

	def _timirec_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.attn_size = args.attn_size
		self.K = args.K
		self.add_pos = args.add_pos
		self.add_trm = args.add_trm
		self.temp = args.temp
		self.n_layers = args.n_layers
		self.stage = args.stage
		self.max_his = args.history_max
		self._timirec_define_params()
		self.extractor_path = '../model/TiMiRec/Extractor__{}__{}__emb_size={}__lr={}__K={}__add_pos={}__add_trm={}.pt' \
			.format(corpus.dataset, args.random_seed, self.emb_size, args.lr, self.K, self.add_pos, self.add_trm)
		logging.info(f"Extractor path: {self.extractor_path}")
		if self.stage == 'pretrain':
			self.model_path = self.extractor_path
		elif self.stage == 'finetune':
			if os.path.exists(self.extractor_path):
				self.load_model(self.extractor_path)
			else:
				logging.info('Train from scratch!')
		else:
			raise ValueError('Invalid stage: ' + self.stage)

	def _timirec_define_params(self):
		self.interest_extractor = MultiInterestExtractor(
			self.K, self.item_num, self.emb_size, self.attn_size, self.max_his, self.add_pos, self.add_trm)
		if self.stage == 'finetune':
			self.interest_predictor = InterestPredictor(self.item_num, self.emb_size)
			self.proj = nn.Sequential()
			for i, _ in enumerate(range(self.n_layers - 1)):
				self.proj.add_module('proj_' + str(i), nn.Linear(self.emb_size, self.emb_size))
				self.proj.add_module('dropout_' + str(i), nn.Dropout(p=0.5))
				self.proj.add_module('relu_' + str(i), nn.ReLU(inplace=True))
			self.proj.add_module('proj_final', nn.Linear(self.emb_size, self.K))
	
	@staticmethod
	def similarity(a, b):  # cosine similarity
		a = F.normalize(a, dim=-1)
		b = F.normalize(b, dim=-1)
		return (a * b).sum(dim=-1)

	def _timirec_forward(self, feed_dict):
		i_ids = feed_dict['item_id']  # bsz, -1
		history = feed_dict['history_items']  # bsz, max_his
		lengths = feed_dict['lengths']  # bsz
		batch_size, seq_len = history.shape
		out_dict = dict()
		if self.stage == 'pretrain':  # pretrain extractor
			interest_vectors = self.interest_extractor(history, lengths)  # bsz, K, emb
			i_vectors = self.interest_extractor.i_embeddings(i_ids)
			if feed_dict['phase'] == 'train':
				target_vector = i_vectors[:, 0]  # bsz, emb
				target_intent = (interest_vectors * target_vector[:, None, :]).sum(-1)  # bsz, K
				idx_select = target_intent.max(-1)[1]  # bsz
				user_vector = interest_vectors[torch.arange(batch_size), idx_select, :]  # bsz, emb
				prediction = (user_vector[:, None, :] * i_vectors).sum(-1)
			else:
				prediction = (interest_vectors[:, None, :, :] * i_vectors[:, :, None, :]).sum(-1)  # bsz, -1, K
				prediction = prediction.max(-1)[0]  # bsz, -1
			out_dict['prediction'] = prediction.view(batch_size, -1)
		else:  # finetune
			interest_vectors = self.interest_extractor(history, lengths)  # bsz, K, emb
			i_vectors = self.interest_extractor.i_embeddings(i_ids)
			his_vector = self.interest_predictor(history, lengths)
			pred_intent = self.proj(his_vector)  # bsz, K
			if feed_dict['phase'] == 'train':
				target_vector = i_vectors[:, 0]  # bsz, emb
				target_intent = self.similarity(interest_vectors, target_vector.unsqueeze(1))  # bsz, K
				out_dict['pred_intent'] = pred_intent
				out_dict['target_intent'] = target_intent
			user_vector = (interest_vectors * pred_intent.softmax(-1)[:, :, None]).sum(-2)  # bsz, emb
			prediction = (user_vector[:, None, :] * i_vectors).sum(-1)
			out_dict['user_vector'] = user_vector
			out_dict['i_vectors'] = i_vectors
		return out_dict

class TiMiRecDropout(SeqDropoutModel, TiMiRecBase):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'K', 'temp', 'add_pos', 'uq_dropout', 'forward_passes']

	@staticmethod
	def parse_model_args(parser):
		parser = TiMiRecBase.parse_timirec_args(parser)
		return SeqDropoutModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SeqDropoutModel.__init__(self, args, corpus)
		self._timirec_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		out_dict = self._timirec_forward(feed_dict)
		if self.stage == 'pretrain':
			return out_dict
		else:
			batch_size = feed_dict['item_id'].shape[0]
			user_vector = self.u_dropout(out_dict['user_vector'])
			prediction = (user_vector[:, None, :] * out_dict['i_vectors']).sum(-1)
			out_dict['prediction'] = prediction.view(batch_size, -1)
			return out_dict

	def load_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		model_dict = self.state_dict()
		state_dict = torch.load(model_path)
		exist_state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
		model_dict.update(exist_state_dict)
		self.load_state_dict(model_dict)
		logging.info('Load model from ' + model_path)

	def loss(self, out_dict: dict, return_lst=False):
		if self.stage == 'pretrain':  # pretrain
			return super().loss(out_dict, return_lst)
		else:  # finetune
			pred_intent = out_dict['pred_intent'] / self.temp
			target_intent = out_dict['target_intent'].detach() / self.temp
			kl_criterion = nn.KLDivLoss(reduction='none')
			loss_kl = kl_criterion(F.log_softmax(pred_intent, dim=1), F.softmax(target_intent, dim=1))
			super_loss = super().loss(out_dict, return_lst)
			if return_lst:
				super_loss_sum, super_loss_lst = super_loss
				loss_sum = super_loss_sum + self.temp * self.temp * loss_kl.sum() / loss_kl.size(0)
				loss_lst = super_loss_lst + self.temp * self.temp * loss_kl.sum(dim=1)
				return loss_sum, loss_lst
			else:
				loss = super().loss(out_dict, return_lst) + self.temp * self.temp * loss_kl.sum() / loss_kl.size(0)
				return loss



class TiMiRecVBLL(SeqVBLLModel, TiMiRecBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'bpr_weight', 'elbo_weight', 'reg_weight']

	@staticmethod
	def parse_model_args(parser):
		parser = TiMiRecBase.parse_timirec_args(parser)
		return SeqVBLLModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SeqVBLLModel.__init__(self, args, corpus)
		self._timirec_init(args, corpus)
		self.out_layer = vbll.Regression(self.emb_size, 1, 
            	args.reg_weight, prior_scale=args.prior_scale, wishart_scale=args.wishart_scale)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		out_dict = self._timirec_forward(feed_dict)
		if self.stage == 'pretrain':
			return out_dict
		else:
			batch_size = feed_dict['item_id'].shape[0]
			user_vector = out_dict['user_vector']
			i_vectors = out_dict['i_vectors']
			ui_mul = user_vector[:, None, :] * i_vectors
			concat_batch = ui_mul.view(batch_size*i_vectors.shape[1], -1)
			output = self.out_layer(concat_batch)
			prediction = output.predictive.mean
			out_dict['prediction'] = prediction.view(batch_size, -1)
			out_dict['output'] = output
			out_dict['batch_size'] = batch_size
			out_dict['item_num'] = i_vectors.shape[1]
			return out_dict

	def cal_bpr_loss(self, out_dict: dict, return_lst=False):
		predictions = out_dict['prediction']
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
		neg_softmax = (neg_pred - neg_pred.max()).softmax(dim=1)
		loss_lst = -((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1).log()
		if return_lst:
			return loss_lst.mean(), loss_lst
		return loss_lst.mean() 
     

	def loss(self, out_dict: dict, return_lst=False):
		if self.stage == 'pretrain':  # pretrain
			return self.cal_bpr_loss(out_dict, return_lst)
		else:  # finetune
			pred_intent = out_dict['pred_intent'] / self.temp
			target_intent = out_dict['target_intent'].detach() / self.temp
			kl_criterion = nn.KLDivLoss(reduction='none')
			loss_kl = kl_criterion(F.log_softmax(pred_intent, dim=1), F.softmax(target_intent, dim=1))
			super_loss = self.cal_bpr_loss(out_dict, return_lst=False)
			output = out_dict['output']
			y = torch.zeros(out_dict['batch_size'], out_dict['item_num']).to(self.device)
			y[:, 0] = 1
			vbll_loss = output.train_loss_fn(y.view(-1,1))
			# print(self.elbo_weight, self.bpr_weight)
			# print(vbll_loss, super_loss, self.temp * self.temp * loss_kl.sum() / loss_kl.size(0))
			loss = self.elbo_weight*vbll_loss + self.bpr_weight*(super_loss + self.temp * self.temp * loss_kl.sum() / loss_kl.size(0))
			if return_lst:
				return loss, None
			return loss

	def load_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		model_dict = self.state_dict()
		state_dict = torch.load(model_path)
		exist_state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
		model_dict.update(exist_state_dict)
		self.load_state_dict(model_dict)
		logging.info('Load model from ' + model_path)


class TiMiRecEnsemble(SequentialModel, TiMiRecBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'K', 'temp', 'add_pos']
	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._timirec_init(args, corpus)
		self.apply(self.init_weights)
	
	def load_model(self, model_path=None):
		if model_path is None:
			model_path = self.model_path
		model_dict = self.state_dict()
		state_dict = torch.load(model_path)
		exist_state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
		model_dict.update(exist_state_dict)
		self.load_state_dict(model_dict)
		logging.info('Load model from ' + model_path)

	def loss(self, out_dict: dict, return_lst=False):
		if self.stage == 'pretrain':  # pretrain
			return super().loss(out_dict, return_lst)
		else:  # finetune
			pred_intent = out_dict['pred_intent'] / self.temp
			target_intent = out_dict['target_intent'].detach() / self.temp
			kl_criterion = nn.KLDivLoss(reduction='none')
			loss_kl = kl_criterion(F.log_softmax(pred_intent, dim=1), F.softmax(target_intent, dim=1))
			super_loss = super().loss(out_dict, return_lst)
			if return_lst:
				super_loss_sum, super_loss_lst = super_loss
				loss_sum = super_loss_sum + self.temp * self.temp * loss_kl.sum() / loss_kl.size(0)
				loss_lst = super_loss_lst + self.temp * self.temp * loss_kl.sum(dim=1)
				return loss_sum, loss_lst
			else:
				loss = super().loss(out_dict, return_lst) + self.temp * self.temp * loss_kl.sum() / loss_kl.size(0)
				return loss

	def forward(self, feed_dict):
		out_dict = self._timirec_forward(feed_dict)
		return out_dict

	@staticmethod
	def parse_model_args(parser):
		parser = TiMiRecBase.parse_timirec_args(parser)
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._timirec_init(args, corpus)
		self.apply(self.init_weights)

class MultiInterestExtractor(nn.Module):
	def __init__(self, k, item_num, emb_size, attn_size, max_his, add_pos, add_trm):
		super(MultiInterestExtractor, self).__init__()
		self.max_his = max_his
		self.add_pos = add_pos
		self.add_trm = add_trm

		self.i_embeddings = nn.Embedding(item_num, emb_size)
		if self.add_pos:
			self.p_embeddings = nn.Embedding(max_his + 1, emb_size)
		self.W1 = nn.Linear(emb_size, attn_size)
		self.W2 = nn.Linear(attn_size, k)
		if self.add_trm:
			self.transformer = layers.TransformerLayer(d_model=emb_size, d_ff=emb_size, n_heads=1, kq_same=False)

	def forward(self, history, lengths):
		batch_size, seq_len = history.shape
		valid_his = (history > 0).long()

		his_vectors = self.i_embeddings(history)

		if self.add_pos:
			len_range = torch.from_numpy(np.arange(self.max_his)).to(history.device)
			position = (lengths[:, None] - len_range[None, :seq_len]) * valid_his
			pos_vectors = self.p_embeddings(position)
			his_vectors = his_vectors + pos_vectors

		if self.add_trm:
			attn_mask = valid_his.view(batch_size, 1, 1, seq_len)
			his_vectors = self.transformer(his_vectors, attn_mask)
			his_vectors = his_vectors * valid_his[:, :, None].float()

		# Multi-Interest Extraction
		attn_score = self.W2(self.W1(his_vectors).tanh())  # bsz, his_max, K
		attn_score = attn_score.masked_fill(valid_his.unsqueeze(-1) == 0, -np.inf)
		attn_score = attn_score.transpose(-1, -2)  # bsz, K, his_max
		attn_score = (attn_score - attn_score.max()).softmax(dim=-1)
		attn_score = attn_score.masked_fill(torch.isnan(attn_score), 0)
		interest_vectors = (his_vectors[:, None, :, :] * attn_score[:, :, :, None]).sum(-2)  # bsz, K, emb

		return interest_vectors


class InterestPredictor(nn.Module):
	def __init__(self, item_num, emb_size):
		super(InterestPredictor, self).__init__()
		self.i_embeddings = nn.Embedding(item_num + 1, emb_size)
		self.rnn = nn.GRU(input_size=emb_size, hidden_size=emb_size, batch_first=True)

	def forward(self, history, lengths):
		his_vectors = self.i_embeddings(history)
		sort_lengths, sort_idx = torch.topk(lengths, k=len(lengths))
		sort_seq = his_vectors.index_select(dim=0, index=sort_idx)
		seq_packed = torch.nn.utils.rnn.pack_padded_sequence(sort_seq, sort_lengths.cpu(), batch_first=True)
		output, hidden = self.rnn(seq_packed, None)
		unsort_idx = torch.topk(sort_idx, k=len(lengths), largest=False)[1]
		his_vector = hidden[-1].index_select(dim=0, index=unsort_idx)
		return his_vector
