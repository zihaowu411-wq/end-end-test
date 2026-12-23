from probe import *
x8=state(path(j,8));x30=state(path(j,30))
f8=encode(x8)[:,:L,:]
f30=encode(x30)[:,:L,:]
difference=(f30-f8)
b=torch.as_tensor(mask.T,device=device)
bias=difference[b].mean(dim=0)
print('global fraction',float((bias**2).sum()/(difference[b]**2).sum(dim=1).mean()))
# Estimate feature offset on the opposite four routes only.
def out(f):
 policy.load_state_dict(x30)
 z=policy.lstm_actor(f.contiguous())[0]
 return scale(policy.action_net(policy.mlp_extractor.forward_actor(z)).clamp(-1,1).permute(1,0,2).cpu().numpy())
centers=[]
for k in range(2):
 g=b.clone()
 g[:,k*4:(k+1)*4]=False
 centers.extend([difference[g].mean(dim=0)]*4)
shift=torch.stack(centers,dim=0)
np.save(d/'shift.npy',shift.cpu().numpy())
