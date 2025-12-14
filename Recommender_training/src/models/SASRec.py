import torch.nn as nn
import torch
import numpy as np
from models.BaseModel import SequentialModel,SeqDropoutModel,SeqVBLLModel
# from models.BaseModel import ImpressionModel
from tqdm import tqdm
from utils import layers
try:
	import vbll
except:
	pass

class SASRecBase(object):
	@staticmethod
	def parse_sasrec_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--num_layers', type=int, default=1,
							help='Number of self-attention layers.')
		parser.add_argument('--num_heads', type=int, default=4,
							help='Number of attention heads.')
		parser.add_argument('--dropout', type=float, default=0,
							help='Dropout probability for each deep layer')
		return parser

	def _sasrec_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.max_his = args.history_max
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
		self.dropout = args.dropout
		self._sasrec_define_params()

	def _sasrec_define_params(self):
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)

		self.transformer_block = nn.ModuleList([
			layers.TransformerLayer(d_model=self.emb_size, d_ff=self.emb_size, n_heads=self.num_heads,
									dropout=self.dropout, kq_same=False)
			for _ in range(self.num_layers)
		])

	def sasrec_forward(self, feed_dict):
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		history = feed_dict['history_items']  # [batch_size, history_max]
		lengths = feed_dict['lengths']  # [batch_size]
		batch_size, seq_len = history.shape
		valid_his = (history > 0).long()
		his_vectors = self.i_embeddings(history)

		position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
		pos_vectors = self.p_embeddings(position)
		his_vectors = his_vectors + pos_vectors

		# Self-attention
		causality_mask = np.tril(np.ones((1, 1, seq_len, seq_len), dtype=np.int))
		attn_mask = torch.from_numpy(causality_mask).to(self.device)
		for block in self.transformer_block:
			his_vectors = block(his_vectors, attn_mask)
		his_vectors = his_vectors * valid_his[:, :, None].float()
		his_vector = his_vectors[torch.arange(batch_size), lengths - 1, :]

		i_vectors = self.i_embeddings(i_ids)
		return his_vector, i_vectors


class SASRecDropout(SeqDropoutModel, SASRecBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'uq_dropout', 'forward_passes']

	@staticmethod
	def parse_model_args(parser):
		parser = SASRecBase.parse_sasrec_args(parser)
		return SeqDropoutModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SeqDropoutModel.__init__(self, args, corpus)
		self._sasrec_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		batch_size, seq_len = feed_dict['history_items'].shape
		his_vector, i_vectors = self.sasrec_forward(feed_dict)
		his_vector = self.u_dropout(his_vector)
		prediction = (his_vector[:, None, :] * i_vectors).sum(-1)
		return {'prediction': prediction.view(batch_size, -1)}


class SASRecEnsemble(SequentialModel, SASRecBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'num_layers', 'num_heads']

	@staticmethod
	def parse_model_args(parser):
		parser = SASRecBase.parse_sasrec_args(parser)
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._sasrec_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		batch_size, seq_len = feed_dict['history_items'].shape
		his_vector, i_vectors = self.sasrec_forward(feed_dict)
		prediction = (his_vector[:, None, :] * i_vectors).sum(-1)
		return {'prediction': prediction.view(batch_size, -1)}


class SASRecVBLL(SeqVBLLModel, SASRecBase):
	reader, runner = 'SeqReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'bpr_weight', 'elbo_weight', 'reg_weight']

	@staticmethod
	def parse_model_args(parser):
		parser = SASRecBase.parse_sasrec_args(parser)
		return SeqVBLLModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SeqVBLLModel.__init__(self, args, corpus)
		self._sasrec_init(args, corpus)
		self.out_layer = vbll.Regression(self.emb_size, 1, 
            	args.reg_weight, prior_scale=args.prior_scale, wishart_scale=args.wishart_scale)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		batch_size, seq_len = feed_dict['history_items'].shape
		his_vector, i_vectors = self.sasrec_forward(feed_dict)

		ui_mul = his_vector[:, None, :] * i_vectors
		concat_batch = ui_mul.view(batch_size*i_vectors.shape[1], -1)
		output = self.out_layer(concat_batch)
		prediction = output.predictive.mean
		return {'prediction': prediction.view(batch_size, -1), 'output': output,
          'batch_size': batch_size, 'item_num':i_vectors.shape[1]}
