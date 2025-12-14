import torch.nn as nn
import torch
import numpy as np
from models.BaseModel import SequentialModel, SeqDropoutModel, SeqVBLLModel
from torch.nn import functional as F
try:
	import vbll
except:
	pass

class SimpleXBase(object):
	@staticmethod
	def parse_simplex_args(parser):
		parser.add_argument('--emb_size', type=int, default=64, help='Size of embedding vectors')
		parser.add_argument('--margin', type=float, default=0, help='Margin in loss function')
		parser.add_argument('--negative_weight', type=float, default=10, help='Weight of negative samples')
		parser.add_argument('--gamma', type=float, default=0.8, help='Weight of user embedding')
		parser.add_argument('--aggregator', type=str, default='mean', 
						  help='Aggregator type: mean, user_attention, self_attention')
		parser.add_argument('--reg_weight_simplex', type=float, default=1e-4, help='Weight of regularization loss')
		parser.add_argument('--loss_type',type=str, default='CCL')
		parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
		return parser

	def _simplex_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.margin = args.margin
		self.negative_weight = args.negative_weight
		self.gamma = args.gamma
		self.aggregator = args.aggregator
		self.reg_weight_simplex = args.reg_weight_simplex
		self.dropout_layer = nn.Dropout(args.dropout)
		self.loss_type = args.loss_type

		if self.aggregator not in ["mean", "user_attention", "self_attention"]:
			raise ValueError("aggregator must be mean, user_attention or self_attention")
		self._simplex_define_params()

	def _simplex_define_params(self):
		# User and item embeddings
		self.user_embeddings = nn.Embedding(self.user_num, self.emb_size)
		self.item_embeddings = nn.Embedding(self.item_num, self.emb_size)
		
		# Additional components for attention mechanisms
		if self.aggregator in ["user_attention", "self_attention"]:
			self.W_k = nn.Linear(self.emb_size, self.emb_size)
			if self.aggregator == "self_attention":
				self.W_q = nn.Linear(self.emb_size, 1)
		# UI mapping layer
		self.UI_map = nn.Linear(self.emb_size, self.emb_size)

	def get_UI_aggregation(self, user_e, history_item_e, history_len):
		"""Get the combined vector of user and historically interacted items
		Args:
			user_e: User's feature vector [batch_size, emb_size]
			history_item_e: History item's feature vector [batch_size, history_max, emb_size]
			history_len: User's history length [batch_size]
		"""
		if self.aggregator == "mean":
			# Mean aggregation
			pos_item_sum = history_item_e.sum(dim=1)
			out = pos_item_sum / (history_len.unsqueeze(1) + 1e-10)
		
		elif self.aggregator in ["user_attention", "self_attention"]:
			# Get key vectors
			key = self.W_k(history_item_e)
			
			if self.aggregator == "user_attention":
				# User attention
				attention = torch.matmul(key, user_e.unsqueeze(2)).squeeze(2)
			else:
				# Self attention
				attention = self.W_q(key).squeeze(2)
			
			# Apply mask and softmax
			e_attention = torch.exp(attention)
			mask = (history_item_e.sum(dim=-1) != 0).float()
			e_attention = e_attention * mask
			
			attention_weight = e_attention / (e_attention.sum(dim=1, keepdim=True) + 1e-10)
			out = torch.matmul(attention_weight.unsqueeze(1), history_item_e).squeeze(1)
		
		# Map the output
		out = self.UI_map(out)
		
		# Combine with user embedding
		UI_aggregation_e = self.gamma * user_e + (1 - self.gamma) * out
		return UI_aggregation_e

	def get_cos(self, user_e, item_e):
		"""Get cosine similarity between user and item embeddings"""
		user_e = F.normalize(user_e, dim=1)
		if len(user_e.shape) != len(item_e.shape):
			user_e = user_e.unsqueeze(1)
		item_e = F.normalize(item_e, dim=-1)
		return torch.sum(user_e * item_e, dim=-1)

	def _simplex_forward(self, feed_dict):
		self.check_list = []
		user_ids = feed_dict['user_id']  # [batch_size]
		item_ids = feed_dict['item_id']  # [batch_size, -1]
		history_items = feed_dict['history_items']  # [batch_size, history_max]
		history_len = feed_dict['lengths']  # [batch_size]
		user_e = self.user_embeddings(user_ids)
		item_e = self.item_embeddings(item_ids)
		history_item_e = self.item_embeddings(history_items)

		# Get aggregated user representation
		UI_aggregation_e = self.get_UI_aggregation(user_e, history_item_e, history_len)
		out_dict = {
			'user_e': user_e,
			'item_e': item_e,
			'history_e': history_item_e,
			'UI_agg': UI_aggregation_e
		}
		return out_dict

class SimpleXDropout(SeqDropoutModel, SimpleXBase):	
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'margin', 'gamma', 'aggregator', 'loss_type', 'uq_dropout', 'forward_passes']

	@staticmethod
	def parse_model_args(parser):
		parser = SimpleXBase.parse_simplex_args(parser)
		return SeqDropoutModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SeqDropoutModel.__init__(self,args, corpus)
		self._simplex_init(args,corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		out_dict = self._simplex_forward(feed_dict)
		UI_aggregation_e = out_dict['UI_agg']
		UI_aggregation_e = self.dropout_layer(UI_aggregation_e)
		# Calculate similarity scores
		prediction = self.get_cos(UI_aggregation_e, out_dict["item_e"])
		out_dict['prediction'] = prediction
		out_dict['UI_agg'] = UI_aggregation_e
		return out_dict

	def batch_inference(self, feed_dict):
		out_dict = self._simplex_forward(feed_dict)
		UI_aggregation_e = out_dict['UI_agg']
		UI_aggregation_e = self.u_dropout(UI_aggregation_e)
		# Calculate similarity scores
		prediction = self.get_cos(UI_aggregation_e, out_dict["item_e"])
		out_dict['prediction'] = prediction
		out_dict['UI_agg'] = UI_aggregation_e

		return out_dict

	def inference(self, feed_dict):
		predictions_pass = list()
		for _ in range(self.forward_passes):
			prediction = self.batch_inference(feed_dict)['prediction']
			predictions_pass.append(prediction)
		predictions_pass = torch.stack(predictions_pass, dim=0)
		predictions = torch.mean(predictions_pass, dim=0)
		uncertainty = torch.var(predictions_pass, dim=0)
		return {'predictions': predictions, 'uncertainties': uncertainty}


	def loss(self, out_dict, return_lst=False):
		if self.loss_type=='CCL':
			predictions = out_dict['prediction']
			pos_score, neg_score = predictions[:, 0], predictions[:, 1:]

			# CCL loss
			pos_loss = torch.relu(1 - pos_score)
			neg_loss = torch.relu(neg_score - self.margin)
			neg_loss = neg_loss.mean(1, keepdim=False) * self.negative_weight
			
			CCL_loss = (pos_loss + neg_loss)#.mean()

			# L2 regularization loss
			reg_loss = 0
			for name, param in self.named_parameters():
				if 'embedding' in name:
					reg_loss += torch.norm(param, p=2)

			loss = CCL_loss.mean() + self.reg_weight_simplex * reg_loss
			if return_lst:
				return loss, CCL_loss
			return loss
		else:
			return super().loss(out_dict, return_lst)

	class Dataset(SeqDropoutModel.Dataset):
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			user_seq = self.corpus.user_his[feed_dict['user_id']]
			user_seq = list(self.corpus.train_clicked_set[feed_dict['user_id']])
			if self.models[0].history_max > 0:
				user_seq = user_seq[-self.models[0].history_max:]
			feed_dict['history_items'] = np.array(user_seq).astype('int64')
			feed_dict['lengths'] = len(feed_dict['history_items'])
			return feed_dict

class SimpleXVBLL(SeqVBLLModel, SimpleXBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'bpr_weight', 'elbo_weight', 'reg_weight']

	@staticmethod
	def parse_model_args(parser):
		parser = SimpleXBase.parse_simplex_args(parser)
		return SeqVBLLModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SeqVBLLModel.__init__(self, args, corpus)
		self._simplex_init(args, corpus)
		self.out_layer = vbll.Regression(self.emb_size, 1, 
            	args.reg_weight, prior_scale=args.prior_scale, wishart_scale=args.wishart_scale)
		self.apply(self.init_weights)
  
	def forward(self, feed_dict):
		out_dict = self._simplex_forward(feed_dict)
		UI_aggregation_e = out_dict['UI_agg']
		UI_aggregation_e = self.dropout_layer(UI_aggregation_e)
		item_e = out_dict["item_e"]
		# Calculate similarity scores
		prediction = self.get_cos(UI_aggregation_e, out_dict["item_e"])
		user_e = F.normalize(UI_aggregation_e, dim=1)
		item_e = F.normalize(item_e, dim=-1)
		ui_mul = user_e[:, None, :] * item_e
		concat_batch = ui_mul.view(feed_dict['batch_size']*item_e.shape[1], -1)
		output = self.out_layer(concat_batch)
		prediction = output.predictive.mean
		out_dict['prediction'] = prediction.view(feed_dict['batch_size'], -1)
		out_dict['UI_agg'] = UI_aggregation_e
		out_dict['output'] = output
		out_dict['batch_size'] = feed_dict['batch_size']
		out_dict['item_num'] = item_e.shape[1]
		return out_dict

	def loss(self, out_dict, return_lst=False):
		output = out_dict['output']
		y = torch.zeros(out_dict['batch_size'], out_dict['item_num']).to(self.device)
		y[:, 0] = 1
		loss = output.train_loss_fn(y.view(-1,1))
		predictions = out_dict['prediction']
		pos_score, neg_score = predictions[:, 0], predictions[:, 1:]
		# CCL loss
		pos_loss = torch.relu(1 - pos_score)
		neg_loss = torch.relu(neg_score - self.margin)
		neg_loss = neg_loss.mean(1, keepdim=False) * self.negative_weight
		CCL_loss = (pos_loss + neg_loss)#.mean()
		# L2 regularization loss
		reg_loss = 0
		for name, param in self.named_parameters():
			if 'embedding' in name:
				reg_loss += torch.norm(param, p=2)
		simplex_loss = CCL_loss.mean() + self.reg_weight_simplex * reg_loss
		if return_lst:
			return self.elbo_weight*loss+self.bpr_weight*simplex_loss, None 
		else:
			return self.elbo_weight*loss+self.bpr_weight*simplex_loss


	class Dataset(SeqVBLLModel.Dataset):
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			user_seq = self.corpus.user_his[feed_dict['user_id']]
			user_seq = list(self.corpus.train_clicked_set[feed_dict['user_id']])
			if self.models[0].history_max > 0:
				user_seq = user_seq[-self.models[0].history_max:]
			feed_dict['history_items'] = np.array(user_seq).astype('int64')
			feed_dict['lengths'] = len(feed_dict['history_items'])
			return feed_dict



class SimpleXEnsemble(SequentialModel, SimpleXBase):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'margin', 'gamma', 'aggregator', 'loss_type']
	@staticmethod
	def parse_model_args(parser):
		parser = SimpleXBase.parse_simplex_args(parser)
		return SeqDropoutModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SeqDropoutModel.__init__(self,args, corpus)
		self._simplex_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		out_dict =  self._simplex_forward(feed_dict)
		UI_aggregation_e = out_dict['UI_agg']
		UI_aggregation_e = self.dropout_layer(UI_aggregation_e)
		# Calculate similarity scores
		prediction = self.get_cos(UI_aggregation_e, out_dict["item_e"])
		out_dict['prediction'] = prediction
		out_dict['UI_agg'] = UI_aggregation_e
		return out_dict

	def loss(self, out_dict, return_lst=False):
		if self.loss_type=='CCL':
			predictions = out_dict['prediction']
			pos_score, neg_score = predictions[:, 0], predictions[:, 1:]

			# CCL loss
			pos_loss = torch.relu(1 - pos_score)
			neg_loss = torch.relu(neg_score - self.margin)
			neg_loss = neg_loss.mean(1, keepdim=False) * self.negative_weight
			
			CCL_loss = (pos_loss + neg_loss)#.mean()

			# L2 regularization loss
			reg_loss = 0
			for name, param in self.named_parameters():
				if 'embedding' in name:
					reg_loss += torch.norm(param, p=2)

			loss = CCL_loss.mean() + self.reg_weight_simplex * reg_loss
			if return_lst:
				return loss, CCL_loss
			return loss
		else:
			return super().loss(out_dict, return_lst)

	class Dataset(SequentialModel.Dataset):
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			user_seq = self.corpus.user_his[feed_dict['user_id']]
			user_seq = list(self.corpus.train_clicked_set[feed_dict['user_id']])
			if self.models[0].history_max > 0:
				user_seq = user_seq[-self.models[0].history_max:]
			feed_dict['history_items'] = np.array(user_seq).astype('int64')
			feed_dict['lengths'] = len(feed_dict['history_items'])
			return feed_dict
