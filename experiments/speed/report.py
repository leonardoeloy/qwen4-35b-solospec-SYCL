import json,statistics,sys
def read(name):
 return {(r['case'],r['r']):r for r in map(json.loads,open('speed/'+name+'.jsonl')) if r['r']>=0}
ref=read('mtp')
ref.update(read('steady'))
test=read(sys.argv[1])
for case in dict.fromkeys(k[0] for k in test):
 keys=[k for k in test if k[0]==case]
 def summary(data):
  return statistics.median(data[k]['timings']['predicted_per_second'] for k in keys),statistics.median(data[k]['wall'] for k in keys)
 b,t=summary(ref),summary(test)
 print(case,len(keys),*[round(x,3) for x in (*b,*t,t[0]/b[0],b[1]/t[1])],sum(test[k]['ids']==ref[k]['ids'] for k in keys))
