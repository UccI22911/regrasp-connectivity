from .worker import metrics
def main():
 for counts,sv,success in [([0]*50,0,0),([1]+[0]*49,2,1),([2]*50,100,1)]:
  x=metrics(counts);assert x['SV50']==sv and x['S50']==success and x['SV50']+x['Zero50']==100
 import torch
 from paper_sequence_objective import energy_loss
 torch.set_num_threads(1);g=torch.Generator().manual_seed(20261121)
 for n in [1,2,3,5]:
  e=torch.randn((3,n+2,20),dtype=torch.float64,generator=g,requires_grad=True)
  q=-torch.log(torch.exp(-(e[:,:-1]+e[:,1:])).mean(dim=-1))
  for lam in [0.,.5]:
   actual=energy_loss(e,lam);expected=q.sum(dim=1)+lam*((q[:,:-1]-q[:,1:])**2).mean(dim=1)
   torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
   torch.testing.assert_close(torch.autograd.grad(actual.sum(),e,retain_graph=True)[0],torch.autograd.grad(expected.sum(),e,retain_graph=True)[0],rtol=1e-12,atol=1e-12)
 print('Metric definitions and 8 actual objective value/gradient checks passed')
if __name__=='__main__':main()
