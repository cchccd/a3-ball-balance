from net import *
s=s0[None];u=np.zeros((1,6));S=[];A=[]
for i,b in enumerate(np.load('learned.npz')['B'].repeat(5,axis=0)):
    if i==250:s[0,27]+=.005
    s,u,ss,a=step(s,u,i,b)
    S.extend(ss[0]);A.extend(a[0])
    if i>=549:break
np.savez('fall.npz',s=S,a=A)
print(np.array(S)[3500::125,[0,1,2,3,20,21]].round(2))
