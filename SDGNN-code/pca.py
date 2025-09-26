
import torch


class PCA1:
  def __init__(self, output_dim) -> None:
    self.output_dim = output_dim

  def fit(self, X_data):
    N = len(X_data)
    H = torch.eye(n=N) - 1 / N * (torch.matmul(torch.ones(size=(N, 1)), torch.ones(size=(1, N))))
    H = H.cuda()
    X_data = torch.matmul(H, X_data)
    _, _, v = torch.svd(X_data)
    self.base = v[:, :self.output_dim]


  def fit_transform2(self, X_data,Y_data):
    self.fit(X_data)
    return self.transform(Y_data)

  def fit_transform(self, X_data):
    self.fit(X_data)
    return self.transform(X_data)

  def transform(self, X_data):
    return torch.matmul(X_data, self.base)

  def inverse_transform(self, X_data):
    return torch.matmul(X_data, self.base.T)
