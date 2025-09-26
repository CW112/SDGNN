
import torch
from torch_geometric.utils import add_remaining_self_loops
from torch_scatter import scatter_add
from torch_geometric.nn.conv import MessagePassing
from torch.nn import Linear
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn.inits import glorot




def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved = False,
             add_self_loops = False, dtype = None):

    fill_value = 2. if improved else 1.
    num_nodes = int(edge_index.max()) + 1 if num_nodes is None else num_nodes
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                 device=edge_index.device)
    if add_self_loops:
        edge_index, tmp_edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes)
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight
    row, col = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

class Prop(MessagePassing):
    def __init__(self,args, num_classes, **kwargs):
        super(Prop, self).__init__(aggr='add', **kwargs)
        self.K = args.K
        self.alpha = args.alpha
        # self.alpha = Parameter(torch.FloatTensor(1, 1))
        self.dropout = args.dropout
        self.bias = True
        self.PCA_feature = args.PCA_feature
        self.weight_bias = Parameter(torch.Tensor(1,  (self.K + 1)))
        self.weight1_bias = Parameter(torch.Tensor(1, (self.K + 1)))
        self.weight2_bias = Parameter(torch.Tensor(1, (self.K + 1)))
        self.weight1 = Parameter(torch.Tensor(1, (self.K + 1), (self.K + 1)))
        self.weight2 = Parameter(torch.Tensor(1, (self.K + 1), (self.K + 1)))
        # self.proj_weight = Parameter(torch.Tensor(self.PCA_feature,1))
        self.lin1 = Linear(self.PCA_feature, num_classes, bias = True)
        self.proj2 = Linear((self.K + 1), self.K + 1, bias = True)
        self.proj1 = Linear((self.K + 1), self.K + 1, bias = True)
        self.cached = None
        self._cached_x = None
        self.share_weight = None
    def forward(self, x, edge_index, edge_weight=None):
        cache = self._cached_x
        if cache is None:
            preds = []
            preds.append(x)
            edge_index, norm = gcn_norm(edge_index, edge_weight, x.size(0), dtype=x.dtype)
            for k in range(self.K):
                x = self.propagate(edge_index, x = x, norm=norm)
                preds.append(x)
            pps = torch.stack(preds, dim=1)
            self._cached_x = pps
        else:
            pps = cache.detach()


        self_result_w = pps.mean(dim=2).squeeze()

        self_result_w = F.dropout(self_result_w, p = self.dropout, training=self.training)
        self_result_w = torch.matmul(self_result_w, self.weight1).squeeze() + self.weight1_bias
        self_result_w = F.tanh(self_result_w)
        self_result_w = F.dropout(self_result_w, p = self.dropout, training=self.training)
        self_result_w = torch.matmul(self_result_w, self.weight2).squeeze() + self.weight2_bias
        self_result_w = F.tanh(self_result_w).view(-1 , 1, self.K + 1)

        if self.training == True:
            self.share_weight = Parameter(self_result_w.mean(dim=0))
        share_result_w = self.share_weight
        share_result_w = F.dropout(share_result_w, p = self.dropout, training=self.training)
        share_result_w = F.tanh(self.proj1(share_result_w))
        share_result_w = F.dropout(share_result_w, p=self.dropout, training=self.training)
        share_result_w = F.tanh(self.proj2(share_result_w))

        share_result_w = share_result_w.view(-1 , 1, self.K + 1)

        out_result_w = (share_result_w * self.alpha + self_result_w * (1 - self.alpha)) + self.weight_bias

        out_result_w = F.normalize(out_result_w,dim=-1)

        # out_result_w = F.normalize(out_result_w, dim=-1).view(-1 , 1, self.K + 1)
        # pps = F.dropout(pps , p = self.dropout, training = self.training)
        out_result = F.tanh(torch.matmul(out_result_w, pps).squeeze())
        # out_result = F.dropout(out_result, p=self.dropout, training=self.training)
        return F.selu(self.lin1(out_result))


    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={})'.format(self.__class__.__name__, self.K)

    def reset_parameters(self):
        self.proj2.reset_parameters()
        self.proj1.reset_parameters()
        self.lin1.reset_parameters()
        glorot(self.weight_bias)
        glorot(self.weight1_bias)
        glorot(self.weight2_bias)
        glorot(self.weight2)
        glorot(self.weight1)
        # glorot(self.alpha)
        # glorot(self.proj_weight)
        self._cached_x = None


class Net(torch.nn.Module):
    def __init__(self, dataset, args):
        super(Net, self).__init__()
        self.prop1 = Prop(args,dataset.num_classes)


    def reset_parameters(self):
        self.prop1.reset_parameters()

    def forward(self, data, args):
        out_x, edge_index = data.x, data.edge_index
        x = self.prop1(out_x, edge_index)
        return F.log_softmax(x, dim=1)
