from pathlib import Path
import csv, json,sys
from collections import Counter,defaultdict
p=Path(__file__).resolve().parent
def read(name):
 with (p/'holdout'/name).open() as fi:return list(csv.DictReader(fi))
a=read("episode_detail.csv")
ev=read("passage_detail.csv")
doc=json.loads((p/"holdout/summary.json").read_text())
assert len(a)==100 and len(ev)==304
perseed=defaultdict(list)
for v in ev:perseed[int(v['seed'])].append(v)
def code(x):
 if x['group']=='line':return 'T'
 d=float(x['deg'])
 return ('S' if x['group']=='s' else '')+('L' if d>0 else 'R')+str(round(abs(d),1)).rstrip('0').rstrip('.')
def label(x):
 s=code(x)
 if s=='T':return '\u76f4\u7ebf'
 return s.replace('S','S\u5f2f\u5148').replace('L','\u5de6\u8f6c').replace('R','\u53f3\u8f6c')+'\u00b0'
def yn(b):return '\u662f' if b else '\u5426'
rows=[]
for x in sorted(a,key=lambda j:int(j['seed'])):
 seed=int(x['seed'])
 e=next(y for y in doc['episodes'] if int(y['seed'])==seed)
 assert (x['passed']=='True')==e['passed']
 t=sorted(perseed[seed],key=lambda y:int(y['order']))
 assert len(t)==len(e['passages'])
 miss=next((v for v in t if v['recovered']=='False' and v['reached']=='True'),None)
 name=' '.join(code(q)+('+' if q['recovered']=='True' else '-' if q['reached']=='True' else '?') for q in t)
 if (not e['passed'] or any(x['group'] in ['90-left','90-right'] for x in t) or len(t)==4) and (not sys.argv[1:] or str(seed) in sys.argv[1:]):
  print(seed, 'OK' if e['passed'] else 'BOUND' if e['out_of_bounds'] else 'FAIL',round(100*e['tracking'],2),e['steps']/20,name,'first',x['first_bad_s'],x['first_miss_tunnel'],x['first_miss_type'],x['first_miss_side'],'miss',code(miss)+'@'+str((int(miss['end'])+1)/20) if miss else '.')
 rows.append([seed,'\u901a\u8fc7' if e['passed'] else '\u672a\u901a\u8fc7',round(e['steps']/20,2),round(100*e['tracking'],4),round(100*e['visibility'],4),
             e['clear'],e['tracked'],e['visible'],e['occluded'],yn(e['out_of_bounds']),yn(e['collision']),yn(e['altitude_fault']),
             len(t),sum(q['reached']=='True' for q in t),sum(q['recovered']=='True' for q in t),
             ' / '.join(label(v) for v in t),x['first_bad_s'],x['off_camera'],x['distance_out']])
def save(file,header,data):
 with file.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f); w.writerow(header);w.writerows(data)
dest=p/'deliver'
dest.mkdir(exist_ok=True)
save(dest/'3C-u008-100-episodes.csv',['\u573a\u666f\u79cd\u5b50','\u6574\u5c40\u5224\u5b9a','\u5b9e\u9645\u65f6\u957f\uff08\u79d2\uff09','\u6709\u6548\u8ddf\u8e2a\u7387\uff08%\uff09','\u89c6\u7ebf\u65e0\u906e\u6321\u65f6\u53ef\u89c1\u7387\uff08%\uff09','\u89c6\u7ebf\u65e0\u906e\u6321\u5e27\u6570','\u6709\u6548\u8ddf\u8e2a\u5e27\u6570','\u53ef\u89c1\u5e27\u6570','\u906e\u6321\u5e27\u6570','\u6c34\u5e73\u8d8a\u754c','\u78b0\u649e','\u9ad8\u5ea6\u8d8a\u754c','\u8ba1\u5212\u7a7f\u8d8a\u6b21\u6570','\u5b9e\u9645\u5230\u8fbe\u51fa\u53e3\u6b21\u6570','2\u79d2\u5185\u7a33\u5b9a\u91cd\u6355\u83b7\u6b21\u6570','\u89c4\u5212\u96a7\u9053\u987a\u5e8f','\u9996\u6b21\u65e0\u906e\u6321\u8ddf\u8e2a\u672a\u8fbe\u6807\u65f6\u523b\uff08\u79d2\uff09','\u65e0\u906e\u6321\u51fa\u753b\u5e27\u6570','\u53ef\u89c1\u4f46\u8ddd\u79bb\u8d85\u5dee\u5e27\u6570'],rows)
events=[]
for v in sorted(ev,key=lambda v:(int(v['seed']),int(v['order']))):
 reached=v['reached']=='True'
 events.append([v['seed'],v['order'],label(v),v['m'],(int(v['start'])+1)/20,(int(v['end'])+1)/20,yn(reached),
 '\u5df2\u6062\u590d' if v['recovered']=='True' else '\u672a\u6062\u590d' if reached else '\u672a\u5230\u8fbe',v['delay'] if reached else '',v['unseen_2s'] if reached else '',v['invalid_2s'] if reached else ''])
save(dest/'3C-u008-passages.csv',['\u573a\u666f\u79cd\u5b50','\u7a7f\u8d8a\u5e8f\u53f7','\u7c7b\u578b\u4e0e\u8f6c\u5411','\u96a7\u9053\u957f\u5ea6\uff08\u7c73\uff09','\u8ba1\u5212\u5165\u6d1e\u65f6\u523b\uff08\u79d2\uff09','\u8ba1\u5212\u51fa\u6d1e\u65f6\u523b\uff08\u79d2\uff09','\u5230\u8fbe\u51fa\u53e3','\u51fa\u6d1e2\u79d2\u5185\u91cd\u6355\u83b7','\u7a33\u5b9a\u6062\u590d\u5ef6\u8fdf\uff08\u79d2\uff09','\u51fa\u6d1e2\u79d2\u5185\u65e0\u906e\u6321\u51fa\u753b\u5e27\u6570','\u51fa\u6d1e2\u79d2\u5185\u672a\u8fbe\u6807\u5e27\u6570\uff08\u6392\u9664\u906e\u6321\uff09'],events)
print('stats',Counter((x['first_miss_tunnel'],x['first_miss_type']) for x in a if x['passed']=='False'))

