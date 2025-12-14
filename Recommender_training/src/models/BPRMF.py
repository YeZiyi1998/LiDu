import torch.nn as nn
import torch
import numpy as np
from models.BaseModel import GeneralModel,DropoutModel,VBLLModel
# from models.BaseModel import ImpressionModel
from tqdm import tqdm
try:
	import vbll
except:
	pass

class BPRMFBase(object):
	@staticmethod
	def parse_bpr_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--u_norm_alpha',type=float, default=1e-6)
		return parser

	def _bpr_init(self, args, corpus):
		self.emb_size = args.emb_size
		self._bpr_define_params()

	def _bpr_define_params(self):
		self.u_embeddings = nn.Embedding(self.user_num, self.emb_size)
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)


class BPRMFDropout(DropoutModel, BPRMFBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'uq_dropout', 'forward_passes']

	@staticmethod
	def parse_model_args(parser):
		parser = BPRMFBase.parse_bpr_args(parser)
		return DropoutModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		DropoutModel.__init__(self, args, corpus)
		self._bpr_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		u_ids = feed_dict['user_id']  # [batch_size]
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		cf_u_vectors = self.u_dropout(self.u_embeddings(u_ids))
		cf_i_vectors = self.i_embeddings(i_ids)

		prediction = (cf_u_vectors[:, None, :] * cf_i_vectors).sum(dim=-1)  # [batch_size, -1]
		return {'prediction': prediction.view(feed_dict['batch_size'], -1)}

class BPRMFEnsemble(GeneralModel, BPRMFBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size']

	@staticmethod
	def parse_model_args(parser):
		parser = BPRMFBase.parse_bpr_args(parser)
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		GeneralModel.__init__(self, args, corpus)
		self._bpr_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		u_ids = feed_dict['user_id']  # [batch_size]
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		cf_u_vectors = self.u_embeddings(u_ids) # [batch_size, emb_size]
		cf_i_vectors = self.i_embeddings(i_ids) # [batch_size, item_num, emb_size]

		prediction = (cf_u_vectors[:, None, :] * cf_i_vectors).sum(dim=-1)  # [batch_size, -1]
		return {'prediction': prediction.view(feed_dict['batch_size'], -1)}

class BPRMFVBLL(VBLLModel, BPRMFBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'bpr_weight', 'elbo_weight', 'reg_weight']

	@staticmethod
	def parse_model_args(parser):
		parser = BPRMFBase.parse_bpr_args(parser)
		return VBLLModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		VBLLModel.__init__(self, args, corpus)
		self._bpr_init(args, corpus)
		self.out_layer = vbll.Regression(self.emb_size, 1, 
            	args.reg_weight, prior_scale=args.prior_scale, wishart_scale=args.wishart_scale)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		u_ids = feed_dict['user_id']  # [batch_size]
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		cf_u_vectors = self.u_embeddings(u_ids)
		cf_i_vectors = self.i_embeddings(i_ids)

		cf_mul = cf_u_vectors[:, None, :] * cf_i_vectors 
		concat_batch = cf_mul.view(feed_dict['batch_size']*cf_i_vectors.shape[1], -1)
		output = self.out_layer(concat_batch)
		prediction = output.predictive.mean
		return {'prediction': prediction.view(feed_dict['batch_size'], -1), 'output': output,
          'batch_size': feed_dict['batch_size'], 'item_num':cf_i_vectors.shape[1]}
