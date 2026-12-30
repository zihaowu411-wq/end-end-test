"""Recurrent PPO with five masked auxiliary losses; train() adapted from
SB3-Contrib 2.9.0 (see SB3-Contrib-LICENSE). No modification to the installed library."""
import time
import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import explained_variance
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.buffers import RecurrentRolloutBuffer
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from policy_s1 import PolicyS1, Visual, PI_STATE
from geometry_s1 import generate_labels
from auxiliary_s1 import (DEFAULT_WEIGHTS, AUX_WIDTH, legal_holds, ranking_targets,
                          supervised_losses)


class BufferS1(RecurrentRolloutBuffer):
    def reset(self):
        super().reset()
        shape=(*self.hidden_state_shape[:-1],PI_STATE)
        self.hidden_states_pi=np.zeros(shape,np.float32)
        self.cell_states_pi=np.zeros(shape,np.float32)
        self.teacher=np.empty((self.buffer_size,self.n_envs,85),np.float64)
        self.candidates=np.empty((self.buffer_size,self.n_envs,9,4),np.float32)
        self.gates=np.empty((self.buffer_size,self.n_envs,8),np.float32)
        self.uv=np.empty((self.buffer_size,self.n_envs,3),np.float32)
        self.extra=None

    def label(self,boxes):
        begin=time.monotonic()
        y,ok=generate_labels(self.teacher,self.candidates,boxes)
        # Same rollout-time actions across all optimization epochs. Never align
        # old labels with candidates recomputed under the updated policy.
        a=self.candidates.reshape(-1,36)
        legal=legal_holds(self.teacher,self.candidates)
        rank,counts=ranking_targets(y,ok,legal)
        data=np.column_stack((a,y.reshape(-1,36),ok,self.uv.reshape(-1,3),rank.reshape(-1,8)))
        self.extra=data.astype(np.float32).reshape(self.buffer_size,self.n_envs,AUX_WIDTH)
        self.extra=self.swap_and_flatten(self.extra)
        self.summary=dict(visible_samples=int(self.uv[:,:,2].sum()),rank_pairs=int(counts.sum()),
            first_hazard=int(counts[:,:,0].sum()),second_hazard=int(counts[:,:,1].sum()),
            rank_groups=int((counts>0).sum()),label_s=time.monotonic()-begin,gate_mean=float(self.gates[:,:,:4].mean()),
            correction_abs=float(np.abs(self.gates[:,:,4:]).mean()),valid_labels=int(ok.sum()*9),
            positive_labels=int((y[:,:,:2]*ok[:,None,:]).sum()),
            pos_05=int(y[:,:,0].sum()),pos_10=int(y[:,:,1].sum()),
            varied_collision_states=int(np.any(np.ptp(y[:,:,:2],axis=1)>0,axis=1).sum()),
            distinct_fraction=float(np.mean(np.any(np.ptp(y[:,:,2:],axis=1)>.01,axis=-1))))
    def _get_samples(self,batch_inds,env_change,env=None):
        samp=super()._get_samples(batch_inds,env_change,env)
        self.aligned=self.pad(self.extra[batch_inds]).reshape(-1,AUX_WIDTH)
        return samp

class AlgorithmS1(RecurrentPPO):
    def _setup_model(self):
        super()._setup_model()
        self._last_lstm_states=RNNStates(tuple(th.zeros((1,self.n_envs,PI_STATE),device=self.device)
            for _ in range(2)),self._last_lstm_states.vf)
        self.rollout_buffer=BufferS1(self.n_steps,self.observation_space,self.action_space,
            (self.n_steps,1,self.n_envs,256),self.device,gamma=self.gamma,gae_lambda=self.gae_lambda,n_envs=self.n_envs)
        self.aux_weights=DEFAULT_WEIGHTS.copy()
    def _update_info_buffer(self,infos,dones=None):
        b=self.rollout_buffer
        b.uv[b.pos]=np.stack([d.pop('_target_only') for d in infos])
        b.teacher[b.pos]=np.stack([d.pop('_label_only') for d in infos])
        b.candidates[b.pos]=self.policy.collected.cpu().numpy()
        b.gates[b.pos]=self.policy.diagnostics.cpu().numpy()
        return super()._update_info_buffer(infos,dones)
    def collect_rollouts(self,*args,**kwargs):
        t0=time.monotonic()
        ok=super().collect_rollouts(*args,**kwargs)
        t1=time.monotonic()
        if ok:
            from world_s1 import scene_boxes
            self.rollout_buffer.label(scene_boxes())
            self.rollout_buffer.summary['rollout_s']=t1-t0
        return ok

    def losses(self,rollout_data):
        """Differentiable loss only. Optimizer updates are isolated in _train_joint."""
        actions=rollout_data.actions
        mask=rollout_data.mask>1e-8
        values,log_prob,entropy=self.policy.evaluate_actions(
            rollout_data.observations,actions,rollout_data.lstm_states,rollout_data.episode_starts)
        values=values.flatten()
        advantages=rollout_data.advantages
        if self.normalize_advantage:
            advantages=(advantages-advantages[mask].mean())/(advantages[mask].std()+1e-8)
        ratio=th.exp(log_prob-rollout_data.old_log_prob)
        clip=self.clip_range(self._current_progress_remaining)
        actor=-th.minimum(advantages*ratio,advantages*ratio.clamp(1.-clip,1.+clip))[mask].mean()
        if self.clip_range_vf is not None:
            vfclip=self.clip_range_vf(self._current_progress_remaining)
            values=rollout_data.old_values+(values-rollout_data.old_values).clamp(-vfclip,vfclip)
        critic=F.mse_loss(rollout_data.returns[mask],values[mask])
        neg_entropy=-entropy[mask].mean() if entropy is not None else log_prob[mask].mean()
        aux=supervised_losses(self.policy,self.rollout_buffer.aligned,mask)
        total=actor+self.ent_coef*neg_entropy+self.vf_coef*critic
        total=total+sum(self.aux_weights[k]*v for k,v in aux.items())
        return total,actor,critic,neg_entropy,log_prob,mask,ratio,aux

    def train(self):
        t0=time.monotonic()
        self._train_joint()
        if not self.norms:
            raise FloatingPointError('No optimizer steps')
        summary=self.rollout_buffer.summary
        summary.update(update_s=time.monotonic()-t0,optim_steps=len(self.norms),
                       grad_norm=float(np.mean(self.norms)))
        summary.update({'aux_'+k:float(np.mean(v)) for k,v in self.aux_log.items()})
        if not np.isfinite(list(summary.values())).all():
            raise FloatingPointError('Nonfinite training statistics')
        if hasattr(self,'after_update'):
            self.after_update(self)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['after_update','aux_log','norms']

    def _train_joint(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        self.aux_log={k:[] for k in self.aux_weights}
        self.norms=[]
        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True

        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                loss,policy_loss,value_loss,entropy_loss,log_prob,mask,ratio,aux=self.losses(rollout_data)
                pg_losses.append(policy_loss.item())
                clip_fractions.append((th.abs(ratio[mask]-1)>clip_range).float().mean().item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean(((th.exp(log_ratio) - 1) - log_ratio)[mask]).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                norm=th.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm,error_if_nonfinite=True)
                for key,term in aux.items():
                    self.aux_log[key].append(term.detach().item())
                self.norms.append(norm.item())
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

