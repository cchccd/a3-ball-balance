from stride import *
import torch
torch.manual_seed(1405)
z=np.load('roll0.25.npz')
s=np.vstack([s0,z['s'][49:-1:50]])
a=z['a'][::50]-actions(np.arange(len(s))*.1,np.zeros((1,6)))[0]
x=np.c_[inputs(s).reshape(len(s),-1),s[:,7],np.sin(s[:,0]*3.2*np.pi),np.cos(s[:,0]*3.2*np.pi)]
hip=(a[:,:2]+a[:,6:8])/2
ank=(a[:,4:6]+a[:,10:12])/2+hip
c=x[:,-1:]
stride=(a[:,:2]-a[:,6:8])/2*c/(c*c+.04)
y=np.c_[hip,stride,ank]
scale=x.std(0)
X=torch.tensor(x/scale,device='cuda',dtype=torch.float32)
Y=torch.tensor(y/.035,device='cuda',dtype=torch.float32)
net=torch.nn.Sequential(torch.nn.Linear(13,32),torch.nn.Tanh(),torch.nn.Linear(32,6)).cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.007)
for k in range(301):
    pred=net(X);loss=((pred-Y)**2).mean()
    opt.zero_grad();loss.backward();opt.step()
    if k%50==0:print(k,loss.item(),torch.cuda.get_device_name())
np.savez('prior.npz',scale=scale,**{f'p{i}':p.detach().cpu().numpy().astype(float) for i,p in enumerate(net.parameters())})
