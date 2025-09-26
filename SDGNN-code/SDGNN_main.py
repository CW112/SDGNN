import argparse
from dataset import *
from train import *


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default="Cora")
parser.add_argument('--random_splits', type=bool, default=False)
parser.add_argument('--runs', type=int, default = 20)
parser.add_argument('--epochs', type=int, default = 1000)
parser.add_argument('--lr', type = float, default = 0.01)
parser.add_argument('--weight_decay', type=float, default = 0.0005)
parser.add_argument('--early-stopping', type=int, default = 100)
parser.add_argument("--early-stop", action="store_true", default=True)
parser.add_argument('--PCA-feature', type=int, default = 0)
parser.add_argument('--pca-f', type=float, default = 0.5)
parser.add_argument('--pca-flag', type=bool, default = True)
parser.add_argument('--dropout', type=float, default = 0.6)
parser.add_argument('--alpha', type=float, default = 0.5)
parser.add_argument('--normalize_features', type=bool, default=True)
parser.add_argument('--K', type=int, default=4)

args = parser.parse_args()
args.dataset = "CiteSeer"
if args.dataset == "Cora" or args.dataset == "CiteSeer" or args.dataset == "PubMed":
    args.epochs = 1000
    args.early_stopping = 100
    if args.dataset == 'Cora':
        args.lr = 0.05
        args.weight_decay = 0.0001
        args.dropout = 0.55
        args.alpha = 0.1
        args.pca_f = 256
        args.early_stop = True
        args.pca_flag = True

    elif args.dataset == 'CiteSeer':
        args.lr = 0.05
        args.weight_decay = 0.008
        args.dropout = 0.65
        args.alpha = 0.8
        args.pca_f = 256
        args.pca_flag = True
        args.early_stop = True

    elif args.dataset == 'PubMed':
        args.lr = 0.05
        args.weight_decay = 0.0005
        args.dropout = 0.55
        args.alpha = 0.6
        args.pca_f = 64
        args.pca_flag = True
        args.early_stop = True

    dataset = get_planetoid_dataset(args.dataset, args.normalize_features)
    print("Data:", dataset[0])
    data = dataset[0]
    input =  [data.x[data['train_mask']], data.x[data['val_mask']], data.x[data['test_mask']]]
    pca = PCA(args.pca_f)
    x = torch.cat(input, dim=0).cpu().numpy()
    y = data["x"].cpu().numpy()
    pca.fit(x)
    y = pca.transform(y)
    y = torch.from_numpy(y)
    args.PCA_feature = y.size()[1]
    data["x"] = y
    print(args.PCA_feature)
    for k in range(8,9):
        args.K = pow(2,k)
        run(dataset, data, args, permute_masks=None)

elif args.dataset == "cs" or args.dataset == "physics":
    args.epochs = 1000
    args.early_stopping = 200
    if args.dataset == 'cs':
        args.lr = 0.05
        args.weight_decay = 0.005
        args.alpha = 0.3
        args.dropout = 0.8
        args.pca_flag = True
        args.pca_f = 128
        args.early_stop = True


    elif args.dataset == 'physics':
        args.lr = 0.02
        args.weight_decay = 0.005
        args.dropout = 0.8
        args.alpha = 0.5
        args.pca_f = 128
        args.pca_flag = True
        args.early_stop = True

    dataset = get_coauthor_dataset(args.dataset, args.normalize_features)
    permute_masks = random_coauthor_amazon_splits
    data = dataset[0]

    # pca = PCA(args.pca_f)
    # y = data["x"].cpu().numpy()
    # pca.fit(y)
    # y = pca.transform(y)
    # y = torch.from_numpy(y)
    # args.PCA_feature = y.size()[1]
    # data["x"] = y
    # print(args.PCA_feature)
    for k in range(7,10):
        args.K = k
        print("Data:", dataset[0])
        run(dataset, data, args, permute_masks)

