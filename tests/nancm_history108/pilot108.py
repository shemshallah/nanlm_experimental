"""Calibrate history-conditioned fusion on TRAIN-only reference and rollout trajectories."""
import sys,pathlib,time
root=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tests/nancm_chat96'))
from pilot96 import *

sys.path.insert(0,str(root/'tests/nancm_decode98'))
sys.path.insert(0,str(root/'tests/nancm_chat97'))
sys.path.insert(0,str(root/'tests/nancm_chat99'))
from pilot98 import generate98
from field97 import Chat97
from field99 import Chat99
from field98 import choose_event,words98
sys.path.insert(0,str(root/'tests/nancm_fusion101'))
sys.path.insert(0,str(root/'tests/nancm_chat100'))
from fusion101 import Router,features,score
from field100 import Chat100
sys.path.insert(0,str(root/'tests/nancm_chat103'))
sys.path.insert(0,str(root/'tests/nancm_chat106'))
from field103 import Chat103
from field106 import Chat106
from history108 import HistoryRouter,history_features,fit
import itertools
from invariance100 import make_groups,paired_views
from train100 import ordered_pairs
@torch.no_grad()
def generate101(base,chat,prompt,limit,seed,temp,gain,attempts,router=None):
    rng=np.random.default_rng(seed);src=prompt.encode();root=b'';p=b'';e=None;t=time.perf_counter()
    for prefix,event in events(src):
        assert prefix==root
        if not re.search(rb'[A-Za-z]+',root):
            root+=event;continue
        e=base.build(root);p=event
        if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
    assert root+p==src
    state,anchor,c=chat.prefill(src)
    out=bytearray();bits=0.;base_bits=0.;chat_bits=0.;stop='byte_limit'
    retries=escapes=fallbacks=proposals=0
    while len(out)<limit:
        if e is None:e=base.build(root)
        def propose(temperature):
            # Recurrent states are returned out of place by advance().
            # No base.observe() call is permitted until selection.
            ss,cc,pp=state,c,p
            raw=bytearray();sums=np.zeros(3,np.float64);ended=False
            for _ in range(limit-len(out)):
                bq=e.next(pp);q=(1-gain)*bq+gain*cc if router is None else (router.mix(bq,cc,bytes(out)+bytes(raw))[0] if isinstance(router,HistoryRouter) else router.mix(bq,cc)[0])
                b=draw(q,rng,temperature,1. if temperature==0 else .95)
                sums-=np.log2(np.maximum([q[b],bq[b],cc[b]],1e-300))
                raw.append(b)
                if b==EOT:ended=True;break
                pp+=bytes([b])
                ss,cc=chat.advance(ss,anchor,b)
                if e.done(pp):break
            return {'raw':bytes(raw),'state':ss,'chat_q':cc,'event':pp,'bits':sums,'ended':ended}
        cand,n,fallback=choose_event(propose,bytes(out),temp,attempts)
        proposals+=1+n;retries+=n;fallbacks+=int(fallback);escapes+=int(n>0 and not fallback)
        out.extend(cand['raw']);bits+=float(cand['bits'][0]);base_bits+=float(cand['bits'][1]);chat_bits+=float(cand['bits'][2])
        state,c,p=cand['state'],cand['chat_q'],cand['event']
        if cand['ended']:stop='learned_eot';break
        if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
        if out.endswith(b'\nUser:') or out.endswith(b'\nAssistant:'):
            stop='role_boundary';break
    visible=bytes(out[:-1] if stop=='learned_eot' else out)
    assert root+p==src+visible
    w=words98(visible);tri=list(zip(w,w[1:],w[2:]))
    return {'prompt':prompt,'continuation':visible.decode('utf-8',errors='replace'),'continuation_hex':bytes(out).hex(),
      'bytes':len(out),'words':len(w),'elapsed_seconds':time.perf_counter()-t,
      'temperature':temp,'chat_gain':gain,'seed':seed,'stop_reason':stop,
      'raw_model_mean_bits':bits/max(1,len(out)),'base_mean_bits':base_bits/max(1,len(out)),
      'chat_mean_bits':chat_bits/max(1,len(out)),
      'repeated_trigram_fraction':1-len(set(tri))/len(tri) if tri else 0.,
      'printable_ascii_fraction':sum(32<=b<127 or b in (9,10,13) for b in visible)/max(1,len(visible)),
      'retry_budget':attempts,'rejected_or_retried_proposals':retries,'successful_escapes':escapes,
      'fallbacks':fallbacks,'event_proposals':proposals,'teacher_forced':False}


@torch.no_grad()
def collect(factory,chat,row):
    prompt,answer,*_=row
    base=factory();root=b'';p=b'';e=None
    for prefix,event in events(prompt):
        assert prefix==root
        if not re.search(rb'[A-Za-z]+',root):
            root+=event;continue
        e=base.build(root);p=event
        if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
    assert root+p==prompt
    state,anchor,c=chat.prefill(prompt)
    f=[];bp=[];cp=[]
    for b in answer:
        if e is None:e=base.build(root)
        q=e.next(p)
        f.append(features(q,c));bp.append(float(q[b]));cp.append(float(c[b]))
        if b==EOT:break
        state,c=chat.advance(state,anchor,b)
        p+=bytes([b])
        if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
    assert len(f)==len(answer)
    return np.asarray(f),np.asarray(bp),np.asarray(cp)

from pilot97 import base_targets,chat_targets
from train99 import paired,flatten

def main():
    ap=argparse.ArgumentParser()
    for k in ('data','out','checkpoint','analogy','contrast','screen','transition','transition-metrics'):ap.add_argument('--'+k,type=pathlib.Path,required=True)
    ap.add_argument('--v71',type=pathlib.Path,required=True)
    ap.add_argument('--v71-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v72',type=pathlib.Path,required=True)
    ap.add_argument('--v72-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v73',type=pathlib.Path,required=True)
    ap.add_argument('--v73-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v74',type=pathlib.Path,required=True)
    ap.add_argument('--v74-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v75',type=pathlib.Path,required=True)
    ap.add_argument('--v75-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v76',type=pathlib.Path,required=True)
    ap.add_argument('--v76-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v77',type=pathlib.Path,required=True)
    ap.add_argument('--v77-metrics',type=pathlib.Path,required=True)
    ap.add_argument('--v78',type=pathlib.Path,required=True)
    ap.add_argument('--v78-metrics',type=pathlib.Path,required=True)
    for k in ('v79','v79-metrics','v81','v81-metrics','v86','v86-metrics','v88','v88-metrics','v94','v94-metrics'):ap.add_argument('--'+k,type=pathlib.Path,required=True)
    ap.add_argument('--native',action='store_true')
    keys=('lib','parent','recurrent','direct','dual','symbiotic','fusion','coordinate','temporal','relational','lexical','byte','subword','resonance','attractor','unified')
    for k in keys:ap.add_argument('--'+k,type=pathlib.Path)
    ap.add_argument('--prompt',type=str);ap.add_argument('--max-bytes',type=int,default=96)
    ap.add_argument('--chat-steps',type=int,default=768);ap.add_argument('--v96',type=pathlib.Path,required=True);ap.add_argument('--v96-metrics',type=pathlib.Path,required=True)
    for k in ('chat-data','v97','v99','v99-metrics','v103','v104','v104-metrics','v106','v106-metrics','v101','v101-metrics'):ap.add_argument('--'+k,type=pathlib.Path,required=True)
    ap.add_argument('--resume-router',type=pathlib.Path)
    ap.add_argument('--resume-report',type=pathlib.Path)
    a=ap.parse_args();torch.set_num_threads(4)
    groups={k:B.bookfiles(a.data/k) for k in ('stories','sentences','paragraphs')};split=lambda i:int(B.digest('NaNCM-structural-v1:'+i)[:8],16)%10
    books=[(i,p) for i,p in groups['stories'] if split(i)<7];tr=books[:96];calbooks=books[96:108];extra=books[108:396];assert len(extra)==288
    primary,secondary,sel,manifest=cohorts(books,tr,calbooks,extra)
    screen=json.loads(a.screen.read_text());assert screen['report_stage']=='final' and screen['parent_artifacts_unchanged']
    selected={}
    for name,records in screen['clean_screen']['manifest'].items():
        lookup=dict(groups['stories' if name=='calibration' else name]);selected[name]=[]
        for record in records:
            i=record['id'];p=lookup[i];assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'];selected[name].append((i,p))
    lex=set()
    for p in (a.data/'lex').rglob('*.txt'):
        if 'google' in p.name.lower() and not p.name.lower().startswith(('license','readme')):lex.update(B.words(p.read_text(errors='replace')))
    assert len(lex)>1000
    docs=[B.load(p,3000) for _,p in tr];expanded=docs+[B.load(p,6000) for _,p in extra]
    index=Index(expanded,lex);outside=Outside(index.words[1:],Spelling(expanded))
    files=[a.checkpoint,a.analogy,a.contrast];hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    assert hashes==[screen[k] for k in ('parent_sha256','analogy_sha256','contrast_sha256')]
    ck,ac,cc=[torch.load(p,map_location='cpu',weights_only=True) for p in files]
    assert ck['words']==index.words and ck['split_integrity']==ac['split_integrity']==cc['split_integrity']==manifest
    model=Field(index.code,index.prior)
    for k in ('code','members','cls','slot','logprior','classprior'):assert torch.equal(model.state_dict()[k],ck['models']['coupled'][k])
    model.load_state_dict(ck['models']['coupled']);model.eval();model.requires_grad_(False);g=float(ck['mixture']['coupled'])
    old=OldCredit().double();old.load_state_dict(ac['gains']['full']);old.requires_grad_(False);os=float(ac['scales']['full'])
    contrast=E.Credit().double();contrast.load_state_dict(cc['gains']['full']);contrast.requires_grad_(False);cs=float(cc['scales']['full'])
    bank=Analogy(index.code,index.seq)
    rawdocs=[p.read_bytes()[:16384] for _,p in tr];backoff=RAW.Backoff(rawdocs);surface=FE.Surface(rawdocs)
    field=None;runtime=None
    if a.native:
        import hybrid38 as P38
        import hybrid18 as U, foundation6 as N, hybrid20 as V, hybrid22 as Z, hybrid23 as P
        assert all(getattr(a,k) is not None for k in keys)
        ref=U.Unified(docs,lex,N.Native(a.lib));ref.head.train(ref.head.data([d[:512] for d in docs]))
        cal=U.fit(ref,[B.load(p,200) for _,p in calbooks]);small=V.Memory(docs);large=V.Memory(expanded);sem=Z.Semantic(expanded,large);data=P.Field(sem).data(expanded,cap=768)
        field=P38.Portable(sem,*[getattr(a,k) for k in keys[1:]],len(data[1]));field.bind(ref,small,large,cal);field.configure('cpu');runtime=(ref,small,large,cal)
        initial=digest_field(field);assert field.step==7998
        def raw(h):
            with torch.no_grad():q=field.predict_token_byte(h,backoff).astype(np.float64)
            return q/q.sum()
    else:raw=backoff.prob
    out={'native':a.native,'parent_artifact_hashes':hashes,'vocabulary':len(outside.words),'outside_spelling_mass':outside.z,'domains':{},'event_scope':'contiguous complete-event windows inside v57 screened prefixes; reset posterior per document','native_folded_marginal_claim':False}
    write_metrics(a.out,out,'index')
    assert not a.native
    tc=torch.load(a.transition,map_location='cpu',weights_only=True);tm=json.loads(a.transition_metrics.read_text())
    assert tm['report_stage']=='final' and tc['parent_artifact_hashes']==hashes and tc['updates']==96
    core=Transition(*tc['initial']);core.load_state_dict(tc['transition']);core.requires_grad_(False);core.eval()
    thash=hashlib.sha256(a.transition.read_bytes()).hexdigest()
    args=(index,bank,model,g,old,os,contrast,cs,outside,field,runtime)
    # Only original TRAIN references, never calibration or screened DEV.
    train_ids={i for i,p in tr+extra};eval_ids={i for group in selected.values() for i,p in group}
    assert not train_ids&eval_ids
    train_sha={hashlib.sha256(p.read_bytes()).hexdigest() for i,p in tr+extra}
    eval_sha={hashlib.sha256(p.read_bytes()).hexdigest() for group in selected.values() for i,p in group}
    assert not train_sha&eval_sha
    trajectory=PathField(index.words,index.code,expanded)
    out['reference']={'books':len(train_ids),'paths':len(trajectory.paths),'dimensions':trajectory.code.shape[1],'train_eval_ids_disjoint':True,'train_eval_sha_disjoint':True}
    write_metrics(a.out,out,'reference')
    fitbooks=(primary+secondary)[:24]
    assert len(fitbooks)>=8 and not {i for i,p in fitbooks}&(train_ids|eval_ids)
    assert not {hashlib.sha256(p.read_bytes()).hexdigest() for i,p in fitbooks}&(train_sha|eval_sha)
    # Restore the actual v71 trained weights and optimizer state; never refit
    # them on DEV. Only the new generative field is optimized here.
    ck71=torch.load(a.v71,map_location='cpu',weights_only=True);m71=json.loads(a.v71_metrics.read_text())
    assert ck71['updates']==256 and ck71['parent_artifact_hashes']==hashes and ck71['transition_sha256']==thash
    assert m71['report_stage']=='final' and m71['calibration']['selected_gain']==.5
    net=Discriminator(trajectory.code.shape[1]);net.load_state_dict(ck71['discriminator']);net.eval();net.requires_grad_(False)
    v71sha=hashlib.sha256(a.v71.read_bytes()).hexdigest()
    ck72=torch.load(a.v72,map_location='cpu',weights_only=True);m72=json.loads(a.v72_metrics.read_text())
    assert ck72['updates']==512 and ck72['parent_artifact_hashes']==hashes and ck72['transition_sha256']==thash
    assert ck72['v71_sha256']==v71sha and m72['report_stage']=='final'
    v72sha=hashlib.sha256(a.v72.read_bytes()).hexdigest()
    ck73=torch.load(a.v73,map_location='cpu',weights_only=True);m73=json.loads(a.v73_metrics.read_text())
    assert ck73['updates']==896 and ck73['parent_artifact_hashes']==hashes and ck73['transition_sha256']==thash
    assert ck73['v72_sha256']==v72sha and ck73['v71_sha256']==v71sha
    assert m73['report_stage']=='replay_failed' and m73['fit']['generator_optimizer_step']==896
    v73sha=hashlib.sha256(a.v73.read_bytes()).hexdigest()
    ck74=torch.load(a.v74,map_location='cpu',weights_only=True);m74=json.loads(a.v74_metrics.read_text())
    assert ck74['updates']==1152 and ck74['parent_artifact_hashes']==hashes and ck74['transition_sha256']==thash
    assert ck74['v73_sha256']==v73sha and ck74['v71_sha256']==v71sha
    assert m74['report_stage']=='final'
    v74sha=hashlib.sha256(a.v74.read_bytes()).hexdigest()
    ck75=torch.load(a.v75,map_location='cpu',weights_only=True);m75=json.loads(a.v75_metrics.read_text())
    assert ck75['updates']==1536 and ck75['parent_artifact_hashes']==hashes and ck75['transition_sha256']==thash
    assert ck75['v74_sha256']==v74sha and ck75['v71_sha256']==v71sha
    assert m75['report_stage']=='final' and m75['calibration']['selected_gain']==.0625
    v75sha=hashlib.sha256(a.v75.read_bytes()).hexdigest()
    ancestry=restore75(index,ck75)
    contexts=ContextField(index.words,index.seq,model.cls.cpu().numpy())
    out['context_index']={'exact_positions':len(contexts.exact.pos),'semantic_positions':len(contexts.semantic.pos),'exact_order':8,'semantic_order':6,'books':len(train_ids),'collision_free':True}
    write_metrics(a.out,out,'context_index')
    ck76=torch.load(a.v76,map_location='cpu',weights_only=True);m76=json.loads(a.v76_metrics.read_text())
    assert ck76['v75_sha256']==v75sha and ck76['updates']==256 and m76['report_stage']=='final'
    assert m76['calibration']['selected_gain']==.5 and ck76['parent_artifact_hashes']==hashes
    v76sha=hashlib.sha256(a.v76.read_bytes()).hexdigest()
    gate=Gate();gate.load_state_dict(ck76['gate']);gate.eval();gate.requires_grad_(False)
    ck77=torch.load(a.v77,map_location='cpu',weights_only=True);m77=json.loads(a.v77_metrics.read_text())
    assert ck77['v76_sha256']==v76sha and ck77['updates']==384 and m77['report_stage']=='final'
    assert ck77['parent_artifact_hashes']==hashes and ck77['transition_sha256']==thash
    oldgain=float(m77['calibration']['selected_gain'])
    v77sha=hashlib.sha256(a.v77.read_bytes()).hexdigest()
    competition=Competition();competition.load_state_dict(ck77['competition']);competition.eval();competition.requires_grad_(False)
    ck78=torch.load(a.v78,map_location='cpu',weights_only=True);m78=json.loads(a.v78_metrics.read_text())
    assert ck78['v77_sha256']==v77sha and ck78['updates']==4096 and m78['report_stage']=='final'
    assert ck78['parent_artifact_hashes']==hashes and ck78['transition_sha256']==thash
    assert m78['calibration']['selected_gain']==.25
    v78sha=hashlib.sha256(a.v78.read_bytes()).hexdigest()
    address=Address(index.code,index.prior,model.members,model.cls,model.slot,ancestry[0].lex.weight.detach())
    address.load_state_dict(ck78['address']);address.eval();address.requires_grad_(False)
    ck79=torch.load(a.v79,map_location='cpu',weights_only=True);m79=json.loads(a.v79_metrics.read_text())
    ck81=torch.load(a.v81,map_location='cpu',weights_only=True);m81=json.loads(a.v81_metrics.read_text())
    assert ck79['v78_sha256']==ck81['v78_sha256']==v78sha and ck79['updates']==512 and ck81['updates']==256
    assert m79['report_stage']==m81['report_stage']=='final'
    for child in (ck79,ck81):
        assert child['parent_artifact_hashes']==hashes and child['transition_sha256']==thash
    v79sha=hashlib.sha256(a.v79.read_bytes()).hexdigest();v81sha=hashlib.sha256(a.v81.read_bytes()).hexdigest()
    escape=Escape();escape.load_state_dict(ck79['escape']);escape.eval();escape.requires_grad_(False)
    gate81=Gate81();gate81.load_state_dict(ck81['gate81']);gate81.eval();gate81.requires_grad_(False)
    field76.Suffix=FastSuffix;field79.Suffix=FastSuffix
    contexts=ContextField(index.words,index.seq,model.cls.cpu().numpy())
    seqs=[np.array(index.encode(B.load(p,20000)),np.int32) for _,p in tr+extra]
    evidence86=Evidence(index,seqs,model.cls.cpu().numpy())
    frozen=FrozenAddress(address)
    out['integration']={'v79_sha256':v79sha,'v81_sha256':v81sha,'reference_words':sum(map(len,seqs)),'reference_books':len(seqs),'v79_historical_replay':m79['historical_replay_verified'],'v81_historical_replay':m81['historical_replay_verified'],'no_retraining':True}
    write_metrics(a.out,out,'integration')
    ck86=torch.load(a.v86,map_location='cpu',weights_only=True);m86=json.loads(a.v86_metrics.read_text())
    assert m86['report_stage']=='final' and ck86['v78_sha256']==v78sha and ck86['v79_sha256']==v79sha and ck86['v81_sha256']==v81sha
    inherited=tuple(ck86['selected_arm']);v86sha=hashlib.sha256(a.v86.read_bytes()).hexdigest()
    assert inherited==('exact',1.,1.)
    escape.load_state_dict(ck86['v79_escape']);gate81.load_state_dict(ck86['v81_gate'])
    ck88=torch.load(a.v88,map_location='cpu',weights_only=True);m88=json.loads(a.v88_metrics.read_text())
    assert m88['report_stage']=='final' and ck88['v86_sha256']==v86sha and ck88['updates']==512 and ck88['selected_gain']==.125
    v88sha=hashlib.sha256(a.v88.read_bytes()).hexdigest()
    old=Field88();old.load_state_dict(ck88['field88']);old.eval().requires_grad_(False)
    ck94=torch.load(a.v94,map_location='cpu',weights_only=True);m94=json.loads(a.v94_metrics.read_text())
    assert m94['report_stage']=='final' and ck94['updates']==384 and ck94['v88_sha256']==v88sha
    trust=Trust94(Field88());trust.load_state_dict(ck94['trust94']);trust.eval().requires_grad_(False)
    gain=float(ck94['selected_gain']);assert gain==float(m94['calibration']['selected_gain'])
    ck96=torch.load(a.v96,map_location='cpu',weights_only=True);m96=json.loads(a.v96_metrics.read_text())
    assert m96['report_stage']=='final' and ck96['chat_steps']==768 and ck96['v94_sha256']==hashlib.sha256(a.v94.read_bytes()).hexdigest()
    v96sha=hashlib.sha256(a.v96.read_bytes()).hexdigest()
    chat=Chat96();chat.load_state_dict(ck96['chat96']);chat.eval().requires_grad_(False)
    chatgain=float(ck96['selected_chat_gain']);assert chatgain==float(m96['chat_calibration']['selected_chat_gain'])
    def factory():
        return Generator95(args,raw,surface,core,float(tc['scale']),trajectory,net,ancestry,contexts,gate,competition,oldgain,frozen,evidence86,escape,gate81,inherited,trust,gain)
    p97sha=hashlib.sha256(a.v97.read_bytes()).hexdigest()
    p99sha=hashlib.sha256(a.v99.read_bytes()).hexdigest()
    p97=torch.load(a.v97,map_location='cpu',weights_only=True)
    p99=torch.load(a.v99,map_location='cpu',weights_only=True)
    m99=json.loads(a.v99_metrics.read_text())
    assert m99['report_stage']=='final' and p99['parent_sha256']==p97sha==m99['parent_sha256']
    assert p97['v96_sha256']==v96sha and p97['selected_chat_gain']==p99['selected_chat_gain']
    parent=Chat97();parent.load_state_dict(p97['chat97']);parent.eval().requires_grad_(False)
    child=Chat99();child.load_state_dict(p99['chat99']);child.eval().requires_grad_(False)
    g=float(p97['selected_chat_gain'])
    train,dev,manifest=load_data(a.chat_data)
    assert manifest['sha256']==p99['data_sha256']
    fixed={hashlib.sha256(' '.join(i.lower().split()).encode()).hexdigest() for _,p in PROMPTS for i in re.findall(r'(?:^|\n)User: (.*?)\nAssistant:',p)}
    dev=[r for r in dev if r[2] not in fixed]
    def recover(path):
        return hashlib.sha256(path.read_bytes()).hexdigest(),torch.load(path,map_location='cpu',weights_only=True)
    s103=hashlib.sha256(a.v103.read_bytes()).hexdigest()
    s104,p104=recover(a.v104);s106,p106=recover(a.v106);s101,p101=recover(a.v101)
    m104=json.loads(a.v104_metrics.read_text());m106=json.loads(a.v106_metrics.read_text());m101=json.loads(a.v101_metrics.read_text())
    assert m104['report_stage']==m106['report_stage']==m101['report_stage']=='final'
    assert p104['parent_sha256']==m104['parent_sha256']==s103
    assert p106['parent_sha256']==m106['parent_sha256']==s104
    assert p101['v99_sha256']==m101['comparison']['v99_sha256']==p99sha
    assert p104['data_sha256']==p106['data_sha256']==p99['data_sha256']==manifest['sha256']
    assert float(p104['selected_chat_gain'])==float(p106['selected_chat_gain'])==float(p101['fixed_gain'])==g
    old=Chat103();old.load_state_dict(p104['chat103']);old.eval().requires_grad_(False)
    new=Chat106();new.load_state_dict(p106['chat106']);new.eval().requires_grad_(False)
    ab=Chat106();ab.load_state_dict(p106['chat106']);ab.eval().requires_grad_(False);ab.scale106=0.
    router=Router(g);router.load_state_dict(p101['router']);router.eval().requires_grad_(False)
    assert p101['calibration_ids']==m101['split']['calibration_ids']
    exclude=set(p101['calibration_ids'])|set(m101['split']['holdout_ids'])
    for seed in (9903,10003,9908):
        exclude.update(dev[i][2] for i in np.random.default_rng(seed).permutation(len(dev))[:128 if seed!=9908 else 12])
    exclude.update(dev[i][2] for i in np.random.default_rng(9703).choice(len(dev),128,replace=False))
    test=[dev[i] for i in np.random.default_rng(10203).permutation(len(dev)) if dev[i][2] not in exclude][:24]
    assert len(test)==24 and len({r[2] for r in test})==24
    out['comparison']={'v99_sha256':p99sha,'v103_sha256':s103,'v104_sha256':s104,'v106_sha256':s106,'v101_sha256':s101,'fixed_chat_gain':g}
    out['split']={'holdout_ids':[r[2] for r in test],'router_calibration_ids':p101['calibration_ids'],'scope':'matched v102 panel; reused for longitudinal comparison'}
    # Select calibration from training instructions only. Regression panel
    # stays exactly the v102/v106 matched holdout; no benchmark-derived fitting.
    train=[r for r in train if r[2] not in fixed]
    assert not {r[2] for r in train}&{r[2] for r in test}
    order=np.random.default_rng(10801).permutation(len(train))
    cal=[train[i] for i in order[:24]]
    onpolicy=[train[i] for i in order[24:36]]
    assert not {r[2] for r in cal}&{r[2] for r in onpolicy}
    @torch.no_grad()
    def calibration_trajectory(row,roll=False):
        prompt,answer,*_=row
        base=factory();root=b'';p=b'';e=None
        for prefix,event in events(prompt):
            assert prefix==root
            if not re.search(rb'[A-Za-z]+',root):
                root+=event;continue
            e=base.build(root);p=event
            if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
        assert root+p==prompt
        state,anchor,c=new.prefill(prompt)
        history=bytearray();rec=[[] for _ in range(6)]
        for i in range(64 if roll else len(answer)):
            if e is None:e=base.build(root)
            bq=e.next(p)
            q,g0=router.mix(bq,c)
            b=int(q.argmax()) if roll else answer[i]
            x,rb,rc=history_features(bq,c,bytes(history))
            for arr,v in zip(rec,(x,g0,bq[b],c[b],rb,rc)):arr.append(v)
            if b==EOT:break
            state,c=new.advance(state,anchor,b)
            history.append(b);p+=bytes([b])
            if e.done(p):base.observe(e,p);root+=p;p=b'';e=None
        assert root+p==prompt+bytes(history)
        return tuple(np.asarray(v,dtype=np.float64) for v in rec)
    assert (a.resume_router is None)==(a.resume_report is None)
    if a.resume_router is not None:
        recovered_sha,recovered=recover(a.resume_router)
        previous=json.loads(a.resume_report.read_text())
        assert previous['report_stage']=='matched_holdout'
        assert previous['comparison']==out['comparison']
        assert previous['split']['holdout_ids']==out['split']['holdout_ids']
        assert recovered['v106_sha256']==s106 and recovered['v101_sha256']==s101
        assert previous['calibration']['reference_ids']==[r[2] for r in cal]
        assert previous['calibration']['rollout_ids']==[r[2] for r in onpolicy]
        history_router=HistoryRouter(router)
        history_router.load_state_dict(recovered['history_router'])
        history_router.eval().requires_grad_(False)
        assert all(torch.equal(v,router.state_dict()[n]) for n,v in p101['router'].items())
        out['calibration']=previous['calibration']
        out['matched_holdout']=previous['matched_holdout']
        out['recovery']={'router_sha256':recovered_sha,'report_sha256':hashlib.sha256(a.resume_report.read_bytes()).hexdigest(),'calibration_replayed':False,'holdout_replayed':False}
        a.out.parent.mkdir(parents=True,exist_ok=True)
        import shutil
        shutil.copyfile(a.resume_router,a.out.with_suffix('.pt'))
        assert hashlib.sha256(a.out.with_suffix('.pt').read_bytes()).hexdigest()==recovered_sha
        print('HISTORY108_RECOVERED '+json.dumps(out['recovery']),flush=True)
    else:
        refs=[calibration_trajectory(r) for r in cal]
        rolls=[calibration_trajectory(r,True) for r in onpolicy]
        history_router=HistoryRouter(router)
        trace=fit(history_router,refs,rolls)
        out['calibration']={'reference_ids':[r[2] for r in cal],'rollout_ids':[r[2] for r in onpolicy],'trace':trace,
                            'reference_bytes':sum(len(r[1]) for r in refs),'rollout_bytes':sum(len(r[1]) for r in rolls)}
        print('HISTORY108_TRAIN '+json.dumps(out['calibration']),flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'history_router':history_router.state_dict(),'v106_sha256':s106,'v101_sha256':s101},a.out.with_suffix('.pt'))
        rec=[calibration_trajectory(r) for r in test]
        bits={'parent':0.,'history':0.};n=0
        with torch.no_grad():
            for x,g0,b,c,_,_ in rec:
                newg=history_router(torch.from_numpy(x),torch.from_numpy(g0)).numpy()
                for label,mix_gain in [('parent',g0),('history',newg)]:
                    bits[label]-=float(np.log2(np.maximum((1-mix_gain)*b+mix_gain*c,1e-30)).sum())
                n+=len(b)
        out['matched_holdout']={'records':len(test),'bytes':n,'bpb':{k:v/n for k,v in bits.items()}}
    print('HISTORY108_HOLDOUT '+json.dumps(out['matched_holdout']),flush=True)
    write_metrics(a.out,out,'matched_holdout')
    arms=[('parent',router),('history',history_router)]
    out['generation']={'results':[]}
    prompts=PROMPTS+[(f'heldout_{i}',r[0].decode()) for i,r in enumerate(test[:2])]
    def collapse(x):
        raw=bytes.fromhex(x['continuation_hex'])
        if x['stop_reason']=='learned_eot':raw=raw[:-1]
        def rep(n):
            chunks=[raw[i:i+n] for i in range(len(raw)-n+1)]
            return 1-len(set(chunks))/len(chunks) if chunks else 0.
        return {'byte4_repeat':rep(4),'byte8_repeat':rep(8),'byte12_repeat':rep(12),
                'max_byte_run':max((sum(1 for _ in z) for _,z in itertools.groupby(raw)),default=0),
                'nonblank':bool(raw.strip())}
    for label,prompt in prompts:
        for name,route in arms:
            for temp in (0.,.8):
                x=generate101(factory(),new,prompt,a.max_bytes,10209,temp,g,0,route)
                x.update(arm=name,prompt_id=label,**collapse(x))
                out['generation']['results'].append(x)
                print('GENERATION108 '+json.dumps(x,ensure_ascii=True),flush=True)
                write_metrics(a.out,out,'generation:'+label)
    from train99 import paired,flatten
    groups,_=make_groups(4,10221,True)
    suites={'binding':flatten(paired(4,10210,True)),
            'ordered':flatten(ordered_pairs(4,10211,True)),
            'unseen_wording':flatten(paired_views(groups))}
    ground=[]
    for suite,rows in suites.items():
        for i,row in enumerate(rows):
            for name,route in arms:
                x=generate101(factory(),new,row[0].decode(),40,10212,0.,g,0,route)
                x.update(arm=name,suite=suite,prompt_id=f'{suite}_{i}',expected_hex=row[1].hex(),exact=x['continuation_hex']==row[1].hex(),**collapse(x))
                ground.append(x)
                print('GROUNDING108 '+json.dumps(x,ensure_ascii=True),flush=True)
            out['grounding_generation']={'results':ground}
            write_metrics(a.out,out,'grounding:'+suite)
    exact={suite:{name:sum(x['exact'] for x in ground if x['arm']==name and x['suite']==suite) for name,_ in arms} for suite in suites}
    out['grounding_generation']['exact']=exact
    out['grounding_generation']['totals']={k:len(v) for k,v in suites.items()}
    summary={}
    for name,_ in arms:
        rows=[x for x in out['generation']['results'] if x['arm']==name]
        greedy=[x for x in rows if x['temperature']==0.]
        summary[name]={'generations':len(rows),'learned_eot':sum(x['stop_reason']=='learned_eot' for x in rows),
                       'greedy_repetition':float(np.mean([x['repeated_trigram_fraction'] for x in greedy])),
                       **{'greedy_byte'+str(k)+'_repeat':float(np.mean([x['byte'+str(k)+'_repeat'] for x in greedy])) for k in (4,8,12)},
                       'long_byte_runs':sum(x['max_byte_run']>=8 for x in rows),
                       'max_byte_run':max(x['max_byte_run'] for x in rows),'blank':sum(not x['nonblank'] for x in rows)}
    out['generation']['summary']=summary
    b,n=summary['parent'],summary['history']
    checks={'human_bpb':out['matched_holdout']['bpb']['history']<=out['matched_holdout']['bpb']['parent']+.01,
            'grounding_retention':all(v['history']>=v['parent'] for v in exact.values()),
            'word_repetition':n['greedy_repetition']<=b['greedy_repetition'],
            'byte_repetition':all(n[k]<=b[k] for k in ('greedy_byte4_repeat','greedy_byte8_repeat','greedy_byte12_repeat')),
            'no_long_run_regression':n['long_byte_runs']<=b['long_byte_runs'] and n['max_byte_run']<=max(7,b['max_byte_run']),
            'blank_reduction':n['blank']<b['blank'],
            'termination':n['learned_eot']>=b['learned_eot']}
    out['acceptance']={'checks':checks,'eligible_for_review':all(checks.values()),'promotion':False}
    for path,sha in [(a.v97,p97sha),(a.v99,p99sha),(a.v103,s103),(a.v104,s104),(a.v106,s106),(a.v101,s101),(a.v96,v96sha)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    out['parent_artifacts_unchanged']=True
    write_metrics(a.out,out)
if __name__=='__main__':main()
