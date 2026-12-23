from cityb import make
from stable_baselines3.common.monitor import Monitor
import train as native
from time import sleep
def factory(args,directory,index):
    sleep(.8*index)
    dest=directory/f"sim-{index}"
    e=make("ppo",dest,rtf=args.rtf)
    return Monitor(e,str(dest/"episodes"))
class LimitedProgress(native.Progress):
    def _on_rollout_end(self):
        step=self.num_timesteps-self.start_step
        if step%174080==0:
            self.model.save(self.directory/f"checkpoint-{self.num_timesteps:07}.zip")
if __name__=="__main__":
    native.make_env=factory
    native.Progress=LimitedProgress
    native.main()
