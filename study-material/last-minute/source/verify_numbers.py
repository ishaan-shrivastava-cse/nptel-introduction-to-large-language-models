"""Independent numerical verification for the NPTEL LLM revision PDFs.
Every example value printed here is the value used in the Markdown sources."""
import math, numpy as np
from collections import Counter
ok = True
def check(name, got, want, tol=1e-3):
    global ok
    good = abs(got-want) <= tol*max(1,abs(want))
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name}: computed={got:.6g} stated={want}")

# 1 bigram counts
corpus = [["<s>","the","cat","sat","</s>"],["<s>","the","dog","sat","</s>"],["<s>","the","cat","ran","</s>"]]
uni = Counter(w for s in corpus for w in s[:-1]); bi = Counter((a,b) for s in corpus for a,b in zip(s,s[1:]))
check("P(cat|the)=2/3", bi[("the","cat")]/uni["the"], 2/3)
check("P(sat|cat)=1/2", bi[("cat","sat")]/uni["cat"], 1/2)
check("P(cat sat | <s> the) chain", (bi[("<s>","the")]/uni["<s>"])*(2/3)*(1/2), 1/3)
# 2 perplexity
p=[1/2,1/4,1/4,1/8]; pp=np.prod(p)**(-1/len(p)); check("perplexity",pp,4)
# 3 sigmoid
s=1/(1+math.exp(-2)); check("sigmoid(2)",s,0.8808); check("sigmoid'(2)",s*(1-s),0.1050)
# 4 cosine
a=np.array([1,2,0,3]);b=np.array([2,1,1,0]); check("dot",a@b,4); check("cos",a@b/np.linalg.norm(a)/np.linalg.norm(b),0.4364)
# 5 attention
q=np.array([2,0]);H=np.array([[1,1],[0,3],[2,-1]]);e=H@q;al=np.exp(e)/np.exp(e).sum()
print("scores",e,"alpha",al.round(4),"context",(al@H).round(3))
check("alpha3",al[2],0.8668); check("alpha1",al[0],0.1173); check("alpha2",al[1],0.0159)
# 6 temperature
z=np.array([2,1,0.]); sm=lambda z,T:(np.exp(z/T)/np.exp(z/T).sum())
print("T=1",sm(z,1).round(3),"T=0.5",sm(z,.5).round(3),"T=2",sm(z,2).round(3))
check("T=1 top",sm(z,1)[0],0.665); check("T=0.5 top",sm(z,.5)[0],0.866)
# 7 top-p
pr=np.array([.5,.3,.1,.06,.04]); c=np.cumsum(pr); k=int(np.argmax(c>=0.85))+1
print("top-p set size",k,"mass",c[k-1],"renorm",(pr[:k]/c[k-1]).round(3))
# 8 d_head
check("d_head 960/12",960/12,80)
# 9 PE
p_,d_,i_=7,64,3; ang=p_/10000**(2*i_/d_); print("angle",ang,"sin",math.sin(ang),"cos",math.cos(ang))
check("PE exponent 2i/d",2*i_/d_,0.09375)
# 10 BPE / WordPiece
check("BPE vocab 26+10",26+10,36)
wp1=30/(60*50); wp2=40/(400*300); print("wp",wp1,wp2); check("wp1",wp1,0.01)
# 11 LoRA
d,k,r=1024,4096,16; check("lora params",r*(d+k),81920); check("full",d*k,4194304); check("pct",100*r*(d+k)/(d*k),1.953,1e-3)
# 12 memory
check("13B fp16 GB",13e9*16/8/1e9,26); check("13B 4bit GB",13e9*4/8/1e9,6.5)
# 13 KG
s_=np.array([1,-1,2]);r_=np.array([3,0,1]);o_=np.array([2,5,3]); check("DistMult s,r,o",(s_*r_*o_).sum(),12); check("DistMult o,r,s",(o_*r_*s_).sum(),12)
sT=np.array([1,0]);rT=np.array([2,1]);oT=np.array([3,2]); check("TransE dist",np.linalg.norm(sT+rT-oT),1)
# ComplEx asymmetry example
s=np.array([1+1j]);r=np.array([0+1j]);o=np.array([2+0j])
f=lambda s,r,o:np.real((s*r*np.conj(o)).sum()); print("ComplEx f(s,r,o)",f(s,r,o),"f(o,r,s)",f(o,r,s))
check("ComplEx f(s,r,o)",f(s,r,o),-2); check("ComplEx f(o,r,s)",f(o,r,s),2)
# 14 ranking
ranks=np.array([1,2,5,10]); check("MRR",(1/ranks).mean(),0.45); check("Hits@3",(ranks<=3).mean(),0.5); check("Hits@1",(ranks<=1).mean(),0.25)
check("hinge",max(0,1+1.4-2.0),0.4)
# 15 PPO
eps=.2; r_=1.5
for A,want in((2,2.4),(-2,-3)):
    v=min(r_*A,np.clip(r_,1-eps,1+eps)*A); check(f"PPO A={A}",v,want)
    alt=A*min(r_,1+eps) if A>0 else A*max(r_,1-eps); check(f"PPO shortcut A={A}",alt,want)
# 16 BT
sg=lambda x:1/(1+math.exp(-x)); check("BT p",sg(0.8),0.69); check("BT loss",-math.log(sg(0.8)),0.371)
# 17 icat
check("icat",90*min(60,40)/50,72)
# 18 RLHF KL-penalised reward example
check("r - beta KL",2.0-0.1*7.5,1.25)
# 19 permutation equivariance of self-attention (no positional info)
rng=np.random.default_rng(0); n,dm=5,8
X=rng.normal(size=(n,dm)); Wq,Wk,Wv=[rng.normal(size=(dm,dm)) for _ in range(3)]
def sa(X):
    Q,K,V=X@Wq,X@Wk,X@Wv; S=Q@K.T/math.sqrt(dm); A=np.exp(S-S.max(1,keepdims=True)); A/=A.sum(1,keepdims=True); return A@V
P=np.eye(n)[rng.permutation(n)]
print("equivariance max|SA(PX)-P SA(X)| =",np.abs(sa(P@X)-P@sa(X)).max())
print("invariance (should NOT hold) max|SA(PX)-SA(X)| =",np.abs(sa(P@X)-sa(X)).max())
ok &= np.abs(sa(P@X)-P@sa(X)).max()<1e-9 and np.abs(sa(P@X)-sa(X)).max()>1e-3
# 20 causal mask: row 1 attends only to token 0..1
S=rng.normal(size=(4,4)); M=np.triu(np.full((4,4),-np.inf),1); A=np.exp(S+M); A/=A.sum(1,keepdims=True); print("causal upper-tri weights zero:",np.allclose(np.triu(A,1),0))
# 21 TransE symmetric -> r=0
print("ALL PASS" if ok else "SOME FAILED")

print("\n--- One-day guide self-test drills ---")
ok2=True
def chk(n,g,w,t=1e-3):
    global ok2
    good=abs(g-w)<=t*max(1,abs(w)); ok2&=good; print(f"{'PASS' if good else 'FAIL'}  {n}: {g:.6g} vs {w}")
chk("D1 P(tea|like) corpus 'I like tea','I like coffee','you like tea'",2/3,2/3)
chk("D2 PP probs 1/2,1/8,1/4",(0.5*0.125*0.25)**(-1/3),4)
u=np.array([3,0,4]);v=np.array([0,5,12]);chk("D3 cos",u@v/np.linalg.norm(u)/np.linalg.norm(v),48/65)
chk("D4 d_head 1152/16",1152/16,72)
z=np.array([0,1,1.]);sm_=np.exp(z)/np.exp(z).sum();print(sm_.round(4));chk("D5 softmax a",sm_[0],0.1554);chk("D5 softmax b",sm_[1],0.4223)
chk("D6 LoRA 512,r=4",4*(512+512),4096);chk("D6 pct",100*4096/512**2,1.5625)
chk("D7 3B 8bit GB",3e9*8/8/1e9,3);chk("D7 3B 16bit GB",3e9*16/8/1e9,6)
rk=np.array([3,1,6,2]);chk("D8 MRR",(1/rk).mean(),0.5);chk("D8 Hits@3",(rk<=3).mean(),0.75)
e=.1;rho=.7;A=-1.5;chk("D9 PPO",min(rho*A,np.clip(rho,1-e,1+e)*A),-1.35);chk("D9 shortcut",A*max(rho,1-e),-1.35)
chk("D10 BT sigma(-0.5)",1/(1+math.exp(0.5)),0.3775)
chk("D11 icat 75/40",75*min(40,60)/50,60)
# D12: self-attention equivariance swap rows 0 and 2
Pm=np.eye(n)[[2,1,0,3,4]]; Y=sa(X); Y2=sa(Pm@X); print("D12 swap equivariance:",np.allclose(Y2,Pm@Y))
ok2&=np.allclose(Y2,Pm@Y)
# D13: GPT-2-style embedding table size 50257 x 768
chk("D13 50257*768",50257*768,38597376)
print("DRILLS ALL PASS" if ok2 else "DRILL FAIL")

# ---------------- Document-level checks (run from the folder holding the PDFs/Markdown) ----------------
import re, subprocess, os, sys
print("\n--- Document checks ---")
docs_ok = True
def pdf_text(f): return subprocess.run(["pdftotext","-layout",f,"-"],capture_output=True,text=True).stdout
def pages(f):
    out = subprocess.run(["pdfinfo",f],capture_output=True,text=True).stdout
    return int(re.search(r"Pages:\s+(\d+)",out).group(1)), re.search(r"Page size:\s+(.*)",out).group(1)
expected = {"LLM_Two_Page_Final_Revision":2, "LLM_One_Day_Crash_Course":3}
forbidden = [r"\bA\d{1,2}\s?Q\d+", r"(?<![\d.])111(?![\d.])", r"assignment", r"jan\w*.?apr", r"23 oct", r"22 oct", r"answer key", r"question bank"]
bad_weeks = [r"Weeks? 9.{0,3}10", r"Weeks? 11.{0,3}12", r"knowledge graphs and retrieval", r"PEFT.{0,40}responsible"]
for name, n in expected.items():
    pdf, md = name+".pdf", name+".md"
    if not os.path.exists(pdf): print("skip (missing)", pdf); continue
    np_, size = pages(pdf); good = (np_ == n and "595" in size and "841" in size)
    print(f"{'PASS' if good else 'FAIL'}  {pdf}: {np_} pages, {size} (expected {n} x A4)"); docs_ok &= good
    blob = pdf_text(pdf) + open(md).read()
    for pat in forbidden + bad_weeks:
        hit = re.search(pat, blob, re.I)
        print(f"{'FAIL' if hit else 'PASS'}  {name}: pattern /{pat}/ {'FOUND: '+hit.group(0) if hit else 'absent'}"); docs_ok &= not hit
# week labels must be exactly the mapping supplied by the author (docs/course-coverage-matrix.md)
mapping = {9:"Knowledge graphs",10:"PEFT",11:"Multiplicative KG models",12:"Responsible LLMs"}
for md in ("LLM_Two_Page_Final_Revision.md","LLM_One_Day_Crash_Course.md"):
    t = open(md).read()
    for w,key in mapping.items():
        good = re.search(rf"Week {w}\b[^\n]*{re.escape(key)}", t, re.I) is not None
        print(f"{'PASS' if good else 'FAIL'}  {md}: Week {w} labelled with '{key}'"); docs_ok &= good
print("DOCUMENT CHECKS PASS" if docs_ok else "DOCUMENT CHECKS FAILED")
