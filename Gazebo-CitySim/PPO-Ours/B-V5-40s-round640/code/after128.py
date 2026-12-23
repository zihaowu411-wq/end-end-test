"""Only evaluate round 640, after the 128 additional V5 training rounds are committed."""
import fcntl
from select40 import L,S,read,sha,write,log,run
def main():
 with (L/'train.lock').open('r') as lock:
  log('QUEUED: wait for training lock release, then validate round 640')
  fcntl.flock(lock,fcntl.LOCK_SH)
  assert (L/'train.exit').read_text().strip()=='0','Training did not exit cleanly'
  dest=S/'transfer'
  assert (dest/'completed').is_file()
  finished=read(dest/'status.json')
  assert finished['round']==640 and finished['transfer_round']==128 and finished['transfer_steps']==262144
  assert sha(dest/'final.zip')==sha(S/'round-0640.zip')==finished['sha256']
  with (L/'validation.lock').open('a') as guard:
   fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
   log('V5 TRAINING FINISHED. VALIDATING FINAL ON 128 ROUTES.')
   score=run(640)
   write(S/'final-val-0640.json',score)
   log('FINAL_VALIDATION_COMPLETE',score['passed'],score['count'])
if __name__=='__main__':main()
