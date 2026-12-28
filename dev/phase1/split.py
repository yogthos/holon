# DIR : splits src/holon/columns/frames.clj of that tree into five namespaces. No definition is changed, only moved, and
# those that another of them needs are no longer private. Tests and tools ask for each where it is now.
import json,re,subprocess,sys,os,glob,collections
d=sys.argv[1]; os.chdir(d); C='src/holon/columns/'; src=C+'frames.clj'
def kondo(f):
    r=subprocess.run(['clj-kondo','--lint',f,'--config','{:output {:format :json} :analysis true}'],capture_output=True,text=True); return json.loads(r.stdout)
a=kondo(src)['analysis']; text=open(src).read(); L=text.split('\n')
defs=sorted([x for x in a['var-definitions'] if not x.get('defined-by','').endswith('declare')],key=lambda x:x['row'])
row={x['name']:x['row'] for x in defs}
assert len(row)==len(defs)
nsend=next(x['row'] for x in defs)-1
# section starts by their comments
sec=lambda s: next(i for i,l in enumerate(L) if l.startswith(';; ---') and l.rstrip().endswith(s))
g,st,nm,vi,fo=map(sec,('- guesses','- steps','what places are called','what signals do, as rules','what is foretold'))
end_of=lambda n: next(x['end-row'] for x in defs if x['name']==n)
start_of=lambda n: row[n]-1
first=start_of(defs[0]['name'])
cb,ce=vi+1,end_of('with-cells')          # what is needed to give names
ca=start_of('carried'); dec=[i for i,l in enumerate(L) if l=='(declare with-cells)']; assert len(dec)==1
part={'memory':L[first:g],'inference':L[g:st]+L[nm:vi],
      'filing':L[st:ca]+[';; ------------------------------------------------------------- names for places','']+L[cb:ce]+['']+[l for i,l in enumerate(L[ca:nm],ca) if i!=dec[0]],
      'generative':[L[vi]]+L[ce:]}
assert sum(len([l for l in p if l.strip()]) for p in part.values())==len([l for l in L[first:] if l.strip()])
order=list(part); ns=lambda m:'holon.columns.frame-'+m
home={}
for m,p in part.items():
    for l in p:
        x=re.match(r'\((defn-?|def|defmacro)\s+(?:\^\S+\s+)*([^\s()\[\]"]+)',l)
        if x: assert x[2] not in home,x[2]; home[x[2]]=m
assert set(home)==set(row),set(home)^set(row)
need=collections.defaultdict(lambda:collections.defaultdict(set)); aliases=collections.defaultdict(set)
for u in a['var-usages']:
    f=u.get('from-var')
    if f not in home: continue
    if u['to']=='holon.columns.frames' and u['name'] in home:
        x,y=home[f],home[u['name']]
        if x!=y: assert order.index(y)<order.index(x),(f,u['name']); need[x][y].add(u['name'])
    elif u.get('alias'): aliases[home[f]].add((u['to'],u['alias']))
for k in a.get('keywords',[]):
    pass
public={n for x in need.values() for y in x.values() for n in y}
def opened(l):
    x=re.match(r'\((defn-|def \^:private)\s+(?:(\^\S+)\s+)*([^\s()\[\]"]+)',l)
    if x and x[3] in public: l=l.replace('(defn- ','(defn ',1).replace('(def ^:private ','(def ',1)
    return l
about={
 'memory':'''What is known of the world as frames (`holon.columns.frame-api`), and what it takes to say so: the frames
  with what is at their places, how they lie, where ways lead, and what is filed as what. Nothing here
  asks where the agent is.''',
 'inference':'''Where the agent is, by many guesses at once, and how likely each is. A guess is a way through frames, and
  what it takes for that. How places are called by a guess is told here as well.''',
 'filing':'''What was gone through becomes what is known: how a visit is filed, what is read again by what
  followed, and which rules, ties and senses of the agent's own explain all that was sensed at the least cost.
  `observe-transition` is all that learns.''',
 'generative':'''What a model of the world tells: the rules it has by now, where the agent may be, and what comes of a
  signal in thought (`generative-step`). Nothing here learns.'''}
def requires(m):
    text='\n'.join(part[m]); out=[f'[{t} :as {al}]' for t,al in aliases[m]]
    for t,al in {('holon.columns.'+x,y) for x,y in (('place-rules','place'),)}:
        if f'::{al}/' in text and (t,al) not in aliases[m]: out.append(f'[{t} :as {al}]')
    for y,names in need[m].items():
        w=[];line=''
        for n in sorted(names):
            if len(line)+len(n)>110: w.append(line); line=''
            line+=(' ' if line else '')+n
        w.append(line); out.append(f'[{ns(y)} :refer [' + ('\n'+' '*22).join(w)+']]')
    return ('\n'+' '*12).join(sorted(out))
for m,p in part.items():
    body=re.sub(r'\n{3,}','\n\n','\n'.join(map(opened,p))).strip('\n')
    open(C+f'frame_{m}.clj','w').write(f'(ns {ns(m)}\n  "{about[m]}"\n  (:require {requires(m)}))\n\n{body}\n')
# the way in: all that was public
api=[x for x in defs if not x.get('private')]
old=re.search(r'\(ns holon\.columns\.frames\n(  ".*?")\n  \(:require',text,re.S)[1]
def short(x):
    s=' '.join((x.get('doc') or '').split()); s=re.split(r'(?<=[a-z`)\]}])\.(?: |$)|:(?= [\[{])',s)[0].rstrip('.:')
    return s.replace('\\','\\\\').replace('"','\\"')+'.'
lines=[]
for x in api:
    n=x['name']; doc=short(x); lines.append(f'(def {n} "{doc}" {home[n]}/{n})' if doc!='.' else f'(def {n} {home[n]}/{n})')
used=sorted({home[x['name']] for x in api})
open(C+'frame_api.clj','w').write(f'(ns holon.columns.frame-api\n{old}\n  (:require '+('\n'+' '*12).join(f'[{ns(m)} :as {m}]' for m in used)+'))\n\n'+'\n'.join(lines)+'\n')
os.remove(src)
# those who ask
api={x['name'] for x in api}
for f in [f for r in ('src','test','dev','bench') for f in glob.glob(r+'/**/*.clj',recursive=True)]:
    t=open(f).read()
    if 'holon.columns.frames' not in t: continue
    al=re.search(r'\[holon\.columns\.frames :as ([a-z]+)\]',t)
    if not al: print('by hand:',f,re.findall(r'.*holon\.columns\.frames.*',t)[:2]); continue
    al=al[1]; extra=set()
    def go(x):
        n=x[2]
        if n not in home: print('no such',f,n); return x[0]
        if n in api: return x[0]
        m=home[n]; extra.add(m); return f"{x[1]}{m}/{n}"
    t2=re.sub(r"(?<![\w.])(#'|)"+al+r"/([a-zA-Z?!>*+<=-]+)",lambda x: go(x),t)
    for m in extra:
        for q in re.findall(r':as '+m+r'\]',t2): print('alias taken',f,m)
    t2=t2.replace(f'[holon.columns.frames :as {al}]',' '.join([f'[holon.columns.frame-api :as {al}]']+[f'[{ns(m)} :as {m}]' for m in sorted(extra)]))
    open(f,'w').write(t2)
def change(f,*ab):
    t=open(f).read()
    for a,b in ab: assert t.count(a)>=1,(f,a); t=t.replace(a,b)
    open(f,'w').write(t)
change('test/holon/layout_test.clj',("'holon.columns.frames)","'holon.columns.frame-api)"))
change('test/holon/columns/cutover_test.clj',('(`holon.columns.frames`)','(`holon.columns.frame-api`)'),('use holon.columns.frames instead','use holon.columns.frame-api instead'),
  ("(dependents-on '[holon.columns.frames]","(dependents-on '[holon.columns.frame-api holon.columns.frame-filing holon.columns.frame-generative holon.columns.frame-inference holon.columns.frame-memory]"))
change('dev/measure/worlds.clj',("(defn core [v] (deref (ns-resolve 'holon.columns.frames v)))","""(defn core-var "Where a name of the core is, whichever of its namespaces has it." [v]
  (or (some #(get (ns-interns (the-ns (symbol (str "holon.columns.frame-" %)))) v) '[memory inference filing generative]) (throw (ex-info "The core has no such name" {:name v}))))
(defn core [v] (deref (core-var v)))"""))
change('dev/measure/searches.clj',("(ns-resolve 'holon.columns.frames 'lived)","(core-var 'lived)"),("(ns-resolve 'holon.columns.frames 'again)","(core-var 'again)"))
change('dev/measure/new_profile.clj',("(ns-resolve 'holon.columns.frames n)","(some #(get (ns-interns (the-ns (symbol (str \"holon.columns.frame-\" %)))) n) '[memory inference filing generative])"))
change('dev/measure/README.md',('`src/holon/columns/frames.clj`','`src/holon/columns/frame_api.clj` and what it requires'))
print({m:len(p) for m,p in part.items()},'public',len(public),'api',len(api))
