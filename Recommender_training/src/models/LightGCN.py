import torch.nn as nn
import torch
import numpy as np
from models.BaseModel import GeneralModel,DropoutModel,VBLLModel
# from models.BaseModel import ImpressionModel
from tqdm import tqdm
import scipy.sparse as sp
from torch.utils.checkpoint import checkpoint
try:
	import vbll
except:
	pass

class LightGCNBase(object):
	@staticmethod
	def parse_gcn_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--n_layers', type=int, default=3,
							help='Number of LightGCN layers.')
		parser.add_argument('--u_norm_alpha',type=float, default=1e-6)
		return parser

	def _gcn_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.n_layers = args.n_layers
		self.norm_adj = self.build_adjmat(corpus.n_users, corpus.n_items, corpus.train_clicked_set)
		self._gcn_define_params()

	@staticmethod
	def build_adjmat(user_count, item_count, train_mat, selfloop_flag=False):
		R = sp.dok_matrix((user_count, item_count), dtype=np.float32)
		for user in train_mat:
			for item in train_mat[user]:
				R[user, item] = 1
		R = R.tolil()

		adj_mat = sp.dok_matrix((user_count + item_count, user_count + item_count), dtype=np.float32)
		adj_mat = adj_mat.tolil()

		adj_mat[:user_count, user_count:] = R
		adj_mat[user_count:, :user_count] = R.T
		adj_mat = adj_mat.todok()

		def normalized_adj_single(adj):
			# D^-1/2 * A * D^-1/2
			rowsum = np.array(adj.sum(1)) + 1e-10

			d_inv_sqrt = np.power(rowsum, -0.5).flatten()
			d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
			d_mat_inv_sqrt = sp.diags(d_inv_sqrt)

			bi_lap = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
			return bi_lap.tocoo()

		if selfloop_flag:
			norm_adj_mat = normalized_adj_single(adj_mat + sp.eye(adj_mat.shape[0]))
		else:
			norm_adj_mat = normalized_adj_single(adj_mat)

		return norm_adj_mat.tocsr()

	def _gcn_define_params(self):
		self.encoder = LGCNEncoder(self.user_num, self.item_num, self.emb_size, self.norm_adj, self.n_layers)


class LightGCNDropout(DropoutModel, LightGCNBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'n_layers', 'uq_dropout', 'forward_passes']

	@staticmethod
	def parse_model_args(parser):
		parser = LightGCNBase.parse_gcn_args(parser)
		return DropoutModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		DropoutModel.__init__(self, args, corpus)
		self._gcn_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		user, items = feed_dict['user_id'], feed_dict['item_id']
		u_embed, i_embed = self.encoder(user, items)
		u_embed = self.u_dropout(u_embed)

		prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)
		out_dict = {'prediction': prediction}
		
		# 清理显存缓存
		if hasattr(torch.cuda, 'empty_cache'):
			torch.cuda.empty_cache()
			
		return out_dict

class LightGCNEnsemble(GeneralModel, LightGCNBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size','n_layers']

	@staticmethod
	def parse_model_args(parser):
		parser = LightGCNBase.parse_gcn_args(parser)
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		GeneralModel.__init__(self, args, corpus)
		self._gcn_init(args, corpus)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		user, items = feed_dict['user_id'], feed_dict['item_id']
		u_embed, i_embed = self.encoder(user, items)

		prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)
		out_dict = {'prediction': prediction}
		return out_dict

class LGCNEncoder(nn.Module):
	def __init__(self, user_count, item_count, emb_size, norm_adj, n_layers=3):
		super(LGCNEncoder, self).__init__()
		self.user_count = user_count
		self.item_count = item_count
		self.emb_size = emb_size
		self.layers = [emb_size] * n_layers
		self.norm_adj = norm_adj

		self.embedding_dict = self._init_model()
		self.sparse_norm_adj = self._convert_sp_mat_to_sp_tensor(self.norm_adj).cuda()

	def _init_model(self):
		initializer = nn.init.xavier_uniform_
		embedding_dict = nn.ParameterDict({
			'user_emb': nn.Parameter(initializer(torch.empty(self.user_count, self.emb_size))),
			'item_emb': nn.Parameter(initializer(torch.empty(self.item_count, self.emb_size))),
		})
		return embedding_dict

	@staticmethod
	def _convert_sp_mat_to_sp_tensor(X):
		coo = X.tocoo()
		i = torch.LongTensor([coo.row, coo.col])
		v = torch.from_numpy(coo.data).float()
		return torch.sparse.FloatTensor(i, v, coo.shape)

	def forward(self, users, items):
		ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)
		all_embeddings = [ego_embeddings]

		for k in range(len(self.layers)):
			ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
			all_embeddings += [ego_embeddings]

		all_embeddings = torch.stack(all_embeddings, dim=1)
		all_embeddings = torch.mean(all_embeddings, dim=1)

		user_all_embeddings = all_embeddings[:self.user_count, :]
		item_all_embeddings = all_embeddings[self.user_count:, :]

		user_embeddings = user_all_embeddings[users, :]
		item_embeddings = item_all_embeddings[items, :]

		return user_embeddings, item_embeddings

class LightGCNVBLL(VBLLModel, LightGCNBase):
	reader, runner = 'BaseReader', 'BaseRunner'
	extra_log_args = ['emb_size', 'n_layers', 'bpr_weight', 'elbo_weight', 'reg_weight']

	@staticmethod
	def parse_model_args(parser):
		parser = LightGCNBase.parse_gcn_args(parser)
		return VBLLModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		VBLLModel.__init__(self, args, corpus)
		self._gcn_init(args, corpus)
		self.out_layer = vbll.Regression(self.emb_size, 1, 
            	args.reg_weight, prior_scale=args.prior_scale, wishart_scale=args.wishart_scale)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		user, items = feed_dict['user_id'], feed_dict['item_id']
		u_embed, i_embed = self.encoder(user, items)

		cf_mul = u_embed[:, None, :] * i_embed 
		concat_batch = cf_mul.view(feed_dict['batch_size']*i_embed.shape[1], -1)
		output = self.out_layer(concat_batch)
		prediction = output.predictive.mean
		return {'prediction': prediction.view(feed_dict['batch_size'], -1), 'output': output,
          'batch_size': feed_dict['batch_size'], 'item_num':i_embed.shape[1]}


