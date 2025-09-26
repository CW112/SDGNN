import torch

def logging(log_name ,args_dataset,str_lists):
    with open("log/"+args_dataset+"/"+log_name, 'w') as f:  # 设置文件对象
        f.writelines(str_lists)


class bestSave:
    def __init__(self, patience=200):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def stop_step(self, acc, model, args,):
        score = acc
        if self.best_score is None:
            self.best_score = score
            torch.save({'model_state_dict': model.state_dict()}, "bestmodel/SDGNN+"+args.dataset+"+"+str(args.K) + ".pt")
        elif score < self.best_score:
            self.counter += 1
            #print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            torch.save({'model_state_dict': model.state_dict()}, "bestmodel/SDGNN+"+args.dataset+"+"+str(args.K) + ".pt")
            self.counter = 0
        return self.early_stop

    def stop_step2(self, acc, model, args):
        score = acc
        if self.best_score is None:
            self.best_score = score
        elif self.best_score < score:
            self.best_score = score
            torch.save({'model_state_dict': model.state_dict()}, "bestmodel/SDGNN+"+args.dataset+"+"+str(args.K) + ".pt")
