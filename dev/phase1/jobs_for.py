# DIR OUT < jobs : the same parts for DIR, with a part for all tests that no part names, and more namespaces
import sys,re,os
d,out=sys.argv[1:3]; more=sys.argv[3:]
parts=[l.split() for l in sys.stdin if l.strip()]
f=lambda ns:f'{d}/test/'+ns.replace('.','/').replace('-','_')+'.clj'
tests=lambda ns:re.findall(r'^\(deftest (?:\^\S+ )*(\S+)',open(f(ns)).read(),re.M)
named={}; whole=set(); lines=[]
for _,_,part,ns,*ts in parts:
    if not os.path.exists(f(ns)): print('gone',ns,file=sys.stderr); continue
    have=tests(ns); keep=[t for t in ts if t in have]
    if ts and len(keep)<len(ts): print('no more there',ns,set(ts)-set(have),file=sys.stderr)
    if ts and not keep: continue
    if ts: named.setdefault(ns,set()).update(keep)
    else: whole.add(ns)
    lines.append(' '.join([d,out,part,ns]+keep))
for ns,ts in named.items():
    left=[t for t in tests(ns) if t not in ts] if ns not in whole else []
    if left: print('not named so far',ns,left,file=sys.stderr); lines.append(' '.join([d,out,'rest',ns]+left))
for ns in more:
    if ns not in whole and ns not in named: lines.append(' '.join([d,out,'x',ns]))
print('\n'.join(lines))
