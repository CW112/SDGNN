
import time
from torch.optim import Adam,AdamW,NAdam
from tqdm import tqdm
from torch import tensor
from logger import *
from sklearn.decomposition import PCA
from layers import *


def train(model, optimizer, data,args):
    model.train()
    optimizer.zero_grad()
    out = model(data,args)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

def test_eval(model, data,args):
    model.eval()
    with torch.no_grad():
        logits = model(data,args)
    outs = {}
    for key in ['train', 'val', 'test']:
        mask = data['{}_mask'.format(key)]
        loss = F.nll_loss(logits[mask], data.y[mask]).item()
        pred = logits[mask].max(1)[1]
        acc = pred.eq(data.y[mask]).sum().item() / mask.sum().item()
        outs['{}_loss'.format(key)] = loss
        outs['{}_acc'.format(key)] = acc
    return outs

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def run(dataset,data,args,permute_masks):

    val_losses, accs, durations = [], [], []
    pbar = tqdm(range(args.runs), unit='run')
    loss_list = []
    val_acc_list = []
    test_acc_list = []
    acc_lists_str = []
    str_lists = []
    counters = []
    epoch_time = []
    # data = dataset[0]
    # pca = PCA(args.pca_f)
    # y = data["x"].cpu().numpy()
    # pca.fit(y)
    # y = pca.transform(y)
    # y = torch.from_numpy(y)
    # args.PCA_feature = y.size()[1]
    # data["x"] = y
    # print(args.PCA_feature)
    for run_time in pbar:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        if permute_masks is not None:
            data = dataset[0]
            data = permute_masks(data, dataset.num_classes, None)
        if args.pca_flag == False:
            args.PCA_feature = dataset.num_features
        else:
            if args.dataset == "cs" or args.dataset == "physics":
                input = [data.x[data['train_mask']], data.x[data['val_mask']], data.x[data['pca_mask']]]
                pca = PCA(args.pca_f)
                x = torch.cat(input, dim=0).cpu().numpy()
                y = data["x"].cpu().numpy()
                pca.fit(x)
                y = pca.transform(y)
                y = torch.from_numpy(y)
                args.PCA_feature = y.size()[1]
                data["x"] = y
                print(args.PCA_feature)
        data = data.to(device)
        val_acc_list.append("\n " + str(run_time) + " ")
        test_acc_list.append("\n " + str(run_time) + " ")
        loss_list.append("\n " + str(run_time) + " ")
        torch.cuda.empty_cache()
        model = Net(dataset, args)
        model.to(device).reset_parameters()
        optimizer = NAdam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        t_start = time.perf_counter()
        best_Save = bestSave(patience=args.early_stopping)
        for epoch in range(1, args.epochs + 1):
            train(model, optimizer, data,args)
            eval_info = test_eval(model, data,args)
            loss_list.append(str( eval_info['train_loss']) + " ")
            val_acc_list.append(str(eval_info['val_acc']) + " ")
            test_acc_list.append(str(eval_info['test_acc']) + " ")
            torch.cuda.empty_cache()

            if args.early_stop:
                if best_Save.stop_step(eval_info['val_acc'], model, args):
                    counters.append(float(epoch))
                    break
                elif epoch == args.epochs:
                    counters.append(float(epoch))
            elif args.early_stop == False:
                best_Save.stop_step2(eval_info['val_acc'], model, args)
            torch.cuda.empty_cache()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        checkpoint = torch.load( "bestmodel/SDGNN+"+args.dataset+"+"+str(args.K) + ".pt")
        model.load_state_dict(checkpoint['model_state_dict'])
        eval_info = test_eval(model, data, args)
        val_loss = eval_info['val_loss']
        test_acc = eval_info['test_acc']
        val_losses.append(val_loss)
        accs.append(test_acc)
        epoch_time.append((t_end - t_start)/epoch * 1000)
        print("epoch:{:d},Val Loss: {:.4f},test_acc:{:.4f},time:{:.4f},epoch_time:{:.4f}".format(epoch,val_loss,test_acc,t_end - t_start,(t_end - t_start)/epoch))
    loss, acc, duration,counters,epoch_time = tensor(val_losses), tensor(accs), tensor(durations), tensor(counters), tensor(epoch_time)
    print('Val Loss: {:.4f}, Test Accuracy: {:.3f} ± {:.3f}, Duration: {:.3f}'.
          format(loss.mean().item(),
                 acc.mean().item(),
                 acc.std().item(),
                 duration.mean().item()))
    total = sum([param.nelement() for param in model.parameters()])
    print('Number of parameter: % d' % (total))

    str_lists.append("\n Total acc:")
    str_lists.extend(str(accs))
    str_lists.append("\n acc_mean:{:.4f}".format(acc.mean().item()))
    str_lists.append("\n acc_std:{:.4f}".format(acc.std().item()))

    str_lists.append("\n mean_counters:{:.4f}".format(counters.mean().item()))
    str_lists.append("\n std_counters:{:.4f}".format(counters.std().item()))
    str_lists.append("\n mean_time:{:.4f}".format(epoch_time.mean().item()))
    str_lists.append("\n std_time:{:.4f}".format(epoch_time.std().item()))

    total = sum([param.nelement() for param in model.parameters()])
    print('Number of parameter: % d' % (total))
    str_lists.append("\n Number of parameter: {:d}".format(total))

    log_name = "SDGNN+"+args.dataset +"+"+ str(args.K) + ".txt"
    logging(log_name,args.dataset, str_lists)
    log_loss_name ="SDGNN+"+ args.dataset + "+loss.txt" +"+"+ str(args.K)
    logging(log_loss_name,args.dataset, loss_list)
    log_val_name ="SDGNN+"+ args.dataset + "+val_acc.txt"+"+"+ str(args.K)
    logging(log_val_name,args.dataset, val_acc_list)
    log_test_name ="SDGNN+"+ args.dataset + "+test_acc.txt"+"+"+ str(args.K)
    logging(log_test_name,args.dataset, test_acc_list)
    val_acc_list.clear()
    test_acc_list.clear()
    acc_lists_str.clear()
    str_lists.clear()
    durations.clear()
    loss_list.clear()


