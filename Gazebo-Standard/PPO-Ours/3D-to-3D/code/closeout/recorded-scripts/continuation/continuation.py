import json
import os
from pathlib import Path
from sb3_contrib import RecurrentPPO as _RecurrentPPO

class RecurrentPPO(_RecurrentPPO):
    def train(self):
        super().train()
        steps_per_round = self.n_steps*self.n_envs
        delta = self.num_timesteps-self._num_timesteps_at_start
        rounds, extra = divmod(delta,steps_per_round)
        if extra or rounds not in (8,16,24,32):
            return
        folder=Path(os.environ["C2_BRANCH_OUTPUT"])
        temp=folder/f".post-round-{rounds:02d}.zip"
        final=folder/f"post-round-{rounds:02d}.zip"
        self.save(temp)
        temp.replace(final)
        values=dict(completed_rounds=rounds,environment_steps_added=delta,model_steps=self.num_timesteps,
                    learning_rates=[g["lr"] for g in self.policy.optimizer.param_groups])
        (folder/f"post-round-{rounds:02d}.json").write_text(json.dumps(values,indent=2)+"\n")
        print("POST_OPTIMIZER_CHECKPOINT",json.dumps(values),flush=True)

