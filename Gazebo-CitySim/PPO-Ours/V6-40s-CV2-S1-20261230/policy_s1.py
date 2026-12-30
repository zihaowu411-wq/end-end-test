"""CV2 stage 1. The policy only accepts image tensors and recurrent state."""
import torch as t
from torch import nn
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticCnnPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

t.backends.cudnn.allow_tf32=False
t.backends.cuda.matmul.allow_tf32=False
MEMORY = 64 * 13 * 13
PI_STATE = 256 + MEMORY
OFFSETS = [[0,0,0,0],[0,1,0,0],[0,-1,0,0],[0,0,0,1],[0,0,0,-1],
           [-1,0,0,0],[1,0,0,0],[0,0,1,0],[0,0,-1,0]]


def grid(size):
    y,x = t.meshgrid(*([t.linspace(-1,1,size)]*2), indexing='ij')
    return t.stack([x,y],0)


class Visual(BaseFeaturesExtractor):
    """Keep the original CNN, 8x8 pool and critic inputs."""
    def __init__(self,observation_space):
        super().__init__(observation_space,256)
        self.stem=nn.Sequential(nn.Conv2d(3,16,5,2),nn.ReLU(),
            nn.Conv2d(16,24,3,2),nn.ReLU(),nn.Conv2d(24,32,3,2),nn.ReLU())
        self.read=nn.Sequential(nn.AdaptiveAvgPool2d((8,8)),nn.Flatten(),
                                nn.Linear(2048,256),nn.ReLU())

    def forward(self,x):
        return self.read(self.stem(x))


class TargetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.ReLU())
        self.heat=nn.Conv2d(32,1,1)
        self.visibility=nn.Linear(64,1)
        self.register_buffer('coords',grid(26).flatten(1).T.contiguous())

    def forward(self,stem):
        f=self.local(stem)
        heat=self.heat(f).flatten(1)
        xy=heat.softmax(-1) @ self.coords
        pooled=t.cat([f.mean((2,3)),f.amax((2,3))],1)
        vis=self.visibility(pooled)
        return xy,vis,heat


class SpatialMemory(nn.Module):
    """Convolutional GRU using the reset-after-recurrent-convolution convention."""
    def __init__(self):
        super().__init__()
        self.down=nn.Sequential(nn.Conv2d(32,64,3,2,1),nn.ReLU())
        self.register_buffer('coords',grid(13)[None])
        self.input_gates=nn.Conv2d(66,192,3,1,1)
        self.state_gates=nn.Conv2d(64,192,3,1,1,bias=False)

    def forward(self,stem,h,starts):
        n=h.size(1)
        f=self.down(stem)
        xy=self.coords.expand(len(f),-1,-1,-1)
        xs=self.input_gates(t.cat([f,xy],1)).reshape(n,-1,192,13,13)
        resets=starts.reshape(n,-1,1,1,1)
        h=h.reshape(n,64,13,13)
        ys=[]
        for i in range(xs.size(1)):
            h=h*(1.-resets[:,i])
            xr,xz,xn=xs[:,i].chunk(3,dim=1)
            hr,hz,hn=self.state_gates(h).chunk(3,dim=1)
            reset=(xr+hr).sigmoid()
            update=(xz+hz).sigmoid()
            cand=(xn+reset*hn).tanh()
            h=update*h+(1.-update)*cand
            ys.append(h)
        return t.stack(ys,1).reshape(-1,64,13,13),h.reshape(1,n,MEMORY)


class CandidateReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.Linear(260,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,64))
        self.key_norm=nn.LayerNorm(64)
        self.attn=nn.MultiheadAttention(64,4,dropout=0.,batch_first=True)
        self.outcome=nn.Sequential(nn.Linear(320,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,4))

    def forward(self,ht,maps,actions,inspect=False):
        # No action identity embedding or direct action-only path to risk logits.
        ctx=ht[:,None,:].expand(-1,actions.size(1),-1)
        queries=self.query(t.cat([ctx,actions],-1))
        tokens=self.key_norm(maps.flatten(2).transpose(1,2))
        read,weights=self.attn(queries,tokens,tokens,need_weights=inspect,average_attn_weights=False)
        logits=self.outcome(t.cat([ctx,read],-1))
        return logits,read,weights


class PolicyS1(RecurrentActorCriticCnnPolicy):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        assert self.share_features_extractor and not self.shared_lstm and self.lstm_critic is not None
        assert self.lstm_actor.num_layers==1 and self.lstm_actor.hidden_size==256
        assert self.observation_space.shape==(3,224,224) and self.action_space.shape==(4,)
        self.lstm_hidden_state_shape=(1,1,PI_STATE)
        self.target=TargetHead()
        self.lstm_actor=nn.LSTM(259,256)
        self.memory=SpatialMemory()
        self.reader=CandidateReader()
        self.env_readout=nn.Sequential(nn.Linear(64,128),nn.ReLU())
        # Preserve C's single diagonal Gaussian and gated residual output in stage 1.
        self.fuse=nn.Sequential(nn.Linear(424,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU())
        self.gate=nn.Linear(128,4)
        self.delta=nn.Linear(128,4)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.register_buffer('offsets',.4*t.tensor(OFFSETS,dtype=t.float32))
        self.optimizer=self.optimizer_class(self.parameters(),
            lr=self.optimizer.param_groups[0]['lr'],**self.optimizer_kwargs)

    @staticmethod
    def _process_sequence(features,states,starts,lstm):
        n=states[0].size(1)
        flags=starts.reshape(n,-1)
        if flags.size(1)>1 and t.any(flags[:,1:]):
            return RecurrentActorCriticCnnPolicy._process_sequence(features,states,starts,lstm)
        init=tuple(h*(1.-flags[:,0]).reshape(1,n,1) for h in states)
        y,st=lstm(features.reshape(n,-1,lstm.input_size).transpose(0,1),init)
        return y.transpose(0,1).reshape(-1,lstm.hidden_size),st

    def branches(self,obs,pi,starts):
        stem=self.features_extractor.stem(obs.float()/255.)
        f=self.features_extractor.read(stem)
        xy,vis,heat=self.target(stem)
        prob=vis.sigmoid()
        actor=t.cat([f,xy*prob,prob],1)
        ht,(h,c)=self._process_sequence(actor,tuple(k[:,:,:256].contiguous() for k in pi),
                                         starts,self.lstm_actor)
        maps,hidden=self.memory(stem,pi[0][:,:,256:],starts)
        state=(t.cat([h,hidden],-1),t.cat([c,t.zeros_like(hidden)],-1))
        base=self.action_net(self.mlp_extractor.forward_actor(ht))
        actions=(base[:,None,:]+self.offsets).clamp(-1,1)
        logits,read,_=self.reader(ht,maps,actions)
        env=self.env_readout(read.mean(1))
        joint=self.fuse(t.cat([ht,env,base,logits.sigmoid().flatten(1)],1))
        gate=self.gate(joint).sigmoid()
        inc=gate*self.delta(joint).tanh()
        dist=self.action_dist.proba_distribution(base+inc,self.log_std)
        context=(ht,maps,xy,vis,heat)
        return dist,state,f,context,actions,gate,inc

    def critic_out(self,f,vf,starts):
        hc,st=self._process_sequence(f,vf,starts,self.lstm_critic)
        return self.value_net(self.mlp_extractor.forward_critic(hc)),st

    def get_distribution(self,obs,lstm_states,episode_starts):
        dist,st,*_=self.branches(obs,lstm_states,episode_starts)
        return dist,st

    def forward(self,obs,lstm_states,episode_starts,deterministic=False):
        d,st,f,_,actions,gate,inc=self.branches(obs,lstm_states.pi,episode_starts)
        self.collected=actions.detach()
        self.diagnostics=t.cat([gate,inc],-1).detach()
        v,sv=self.critic_out(f,lstm_states.vf,episode_starts)
        a=d.get_actions(deterministic=deterministic)
        return a,v,d.log_prob(a),RNNStates(st,sv)

    def evaluate_actions(self,obs,actions,lstm_states,episode_starts):
        d,_,f,self.context,*_=self.branches(obs,lstm_states.pi,episode_starts)
        val,_=self.critic_out(f,lstm_states.vf,episode_starts)
        return val,d.log_prob(actions),d.entropy()
