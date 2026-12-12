"""Offline full-book RAG index. Figures are cropped from the user's PDF on demand."""
import collections
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pymupdf as fitz

NUMBER=re.compile(r'^\s*(map|figure|plate|fig\.?|table)\s+(\d+\.\d+)\b[.:\s]*',re.I)
REFERENCE=re.compile(r'\b(map|figure|plate|fig\.?)\s+(\d+\.\d+)\b',re.I)
VISUAL=re.compile(r'\b(map|maps|figure|figures|diagram|plan|photo|photograph|illustration|picture|image|depict|pictured|labelled|labeled|legend|scale bar|shown|visually|looks? like)\b',re.I)
WORDS=re.compile(r'[^\W_]+',re.UNICODE)
STOP=set('a an the me you can could please tell show find a about how what where which when is are was were do does does it this that these those they on in to with for or of from by and map maps figure figures plate fig photo photograph illustration picture image diagram plan labelled labeled indicate depicts depicted show shown pictured book page looks look like give see according visually source sources explain identify display available'.split())
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s).replace('\u00ad','')).strip()
def terms(s):return list(dict.fromkeys(x for x in WORDS.findall(norm(s).casefold()) if x not in STOP and len(x)>1))[:32]
def alias(kind,number):return ('figure' if kind.lower().startswith('fig') else kind.lower())+' '+number
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Embedder:
 def __init__(self,folder,threads=5):
  import onnxruntime as ort
  from tokenizers import Tokenizer
  folder=Path(folder);self.digest=sha(folder/'model.onnx')+':'+sha(folder/'tokenizer.json')
  self.t=Tokenizer.from_file(str(folder/'tokenizer.json'));self.t.enable_truncation(max_length=192)
  self.t.enable_padding(pad_id=0,pad_token='[PAD]')
  opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
  self.m=ort.InferenceSession(str(folder/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 def encode(self,ss,query=False):
  if query:ss=['Represent this sentence for searching relevant passages: '+s for s in ss]
  x=self.t.encode_batch(ss)
  feed={k:np.array([getattr(t,v) for t in x],dtype=np.int64) for k,v in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
  z=self.m.run(None,feed)[0][:,0,:]
  return (z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)).astype('<f4')
def expand_visual(q):
 # Normalize common historical wording before both lexical and query embeddings.
 q=re.sub(r'\bindus (?:valley )?(?:civilization|civilisation|culture)\b','Harappan',q,flags=re.I)
 q=re.sub(r'\b(?:spread|locations?) of\b','distribution of',q,flags=re.I)
 q=re.sub(r'\b(?:before|preceding) (?:the )?mature Harappan(?: period)?\b','early Harappan',q,flags=re.I)
 q=re.sub(r'\b(?:pre[- ]mature Harappan)\b','early Harappan',q,flags=re.I)
 q=re.sub(r'\b(?:towns|settlements)\b',lambda m:m[0]+' sites',q,flags=re.I)
 return q
def getlines(p):
 for b in p.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
  for l in b.get('lines',[]):
   ss=l['spans']; txt=norm(''.join(s['text'] for s in ss))
   chars=sum(len(s['text'].strip()) for s in ss)
   bold=sum(len(s['text'].strip()) for s in ss if 'Bold' in s['font'])
   if chars and txt:
    yield fitz.Rect(l['bbox']),txt,bold/chars,max(s['size'] for s in ss)
def figures(p):
 # Use actual rendered image geometry, not captions found in prose or in the contents.
 boxes=[]
 for item in p.get_image_info():
  r=fitz.Rect(item['bbox']) & p.rect
  if r.get_area()<2100 or min(r.width,r.height)<32 or min(item['width'],item['height'])<48:continue
  if not any((r & other).get_area()/max(r.get_area(),other.get_area())>.96 for other in boxes):boxes.append(r)
 lines=sorted(getlines(p),key=lambda x:(x[0].y0,x[0].x0))
 candidates=[]
 for i,im in enumerate(boxes):
  for j,(b,t,bold,sz) in enumerate(lines):
   gap=b.y0-im.y1
   if -2<=gap<=48 and abs((b.x0+b.x1-im.x0-im.x1)/2)<max(45,im.width*.25):
    num=NUMBER.match(t)
    if num and num[1].lower()=='table':continue
    if num or (bold>=.82 and sz<=13.25 and len(t)>=7 and t==t.upper()):
     candidates.append((gap+(0 if num else 9),i,j))
 used_i=set();used_j=set();output=[]
 for _,i,j in sorted(candidates):
  if i in used_i or j in used_j:continue
  im=boxes[i];b,t,_,_=lines[j];cap=t; last=b
  num=NUMBER.match(t); label=alias(num[1],num[2]) if num else ''
  for k in range(j+1,min(j+4,len(lines))):
   bb,tt,bbold,bsz=lines[k]
   if not(-1<=bb.y0-last.y1<=10 and bbold>=.82 and bsz<=13.25 and tt==tt.upper() and not NUMBER.match(tt)):break
   cap+=' '+tt;last=bb;used_j.add(k)
  used_i.add(i);used_j.add(j)
  coords=[round(x,2) for x in im]
  output.append((i,cap,label,coords))
 return output,len(boxes)
def ocr_task(item):
 pdf,page,box=item
 try:
  with fitz.open(pdf) as d:
   p=d[page-1];r=fitz.Rect(*box);z=min(3.0,1800/max(r.width,r.height))
   png=p.get_pixmap(matrix=fitz.Matrix(z,z),clip=r,alpha=False).tobytes('png')
  r=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','11'],input=png,capture_output=True,timeout=18)
  if r.returncode:return 'error',''
  txt=norm(r.stdout.decode('utf-8','replace'))[:1800]
  return ('ok' if txt else 'empty'),txt
 except (OSError,subprocess.TimeoutExpired):return 'error',''
SCHEMA="""
create table meta(k text primary key,v text not null);
create table visual(id text primary key,page integer not null,chapter text not null,caption text not null,label text not null,box text not null,ocr text not null,ocr_status text not null,vector blob);
create index alias_idx on visual(label);
create virtual table text_search using fts5(id UNINDEXED, page UNINDEXED, chapter UNINDEXED, body, tokenize='unicode61 remove_diacritics 2');
"""
def build(pdf,output,model=None,ocr=True):
 pdf=Path(pdf).resolve();output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(prefix='.build-',dir=output.parent);os.close(fd)
 tmp=Path(name);sourcehash=sha(pdf)
 try:
  with fitz.open(pdf) as d, sqlite3.connect(tmp) as c:
   c.executescript(SCHEMA)
   marks=sorted((p,t) for depth,t,p in d.get_toc() if depth==1 and p>0)
   j=0;chapter='Front matter';v=[];tot=0;pages=0;textrows=0
   for p in d:
    n=p.number+1
    while j<len(marks) and marks[j][0]<=n:chapter=marks[j][1];j+=1
    # Keep captions and inline text available for the plain RAG path.
    words=norm(p.get_text(sort=True)).split()
    if words:
     pages+=1
     for start in range(0,len(words),155):
      c.execute('insert into text_search values(?,?,?,?)',(f'T{n}-{start}',n,chapter,' '.join(words[start:start+180])));textrows+=1
      if start+180>=len(words):break
    caps,count=figures(p);tot+=count
    for i,cap,a,box in caps:v.append([f'V{n}-{i+1}',n,chapter,cap,a,box,'','not_run',None])
   print('Extraction:',len(d),'pages;',len(v),'caption-paired crops of',tot,'eligible regions',flush=True)
   if ocr:
    tasks=[i for i,x in enumerate(v) if x[4].startswith('map ') or re.search(r'\b(plan|map|section|diagram|distribution)\b',x[3],re.I)]
    with ProcessPoolExecutor(max_workers=5) as pool:
     jobs=[(str(pdf),v[i][1],v[i][5]) for i in tasks]
     for i,(status,txt) in zip(tasks,pool.map(ocr_task,jobs),strict=True):v[i][6:8]=[txt,status]
    print('Selective OCR:',len(tasks),'regions',flush=True)
   emb=Embedder(model) if model else None
   if emb:
    for off in range(0,len(v),16):
     rows=v[off:off+16]; ss=[x[3]+'\n'+x[6][:1000] for x in rows]
     for x,vec in zip(rows,emb.encode(ss),strict=True):x[8]=vec.tobytes()
     if off%96==0:print('Visual proxy vectors:',min(off+16,len(v)),'/',len(v),flush=True)
   for x in v:
    x[5]=json.dumps(x[5]); c.execute('insert into visual values(?,?,?,?,?,?,?,?,?)',x)
   status={'pdf_sha256':sourcehash,'pdf_pages':len(d),'text_pages':pages,'text_chunks':textrows,'eligible_image_regions':tot,'paired_regions':len(v),'unpaired_eligible_regions':tot-len(v),'numbered_pairs':sum(bool(x[4]) for x in v),'ocr_status':dict(collections.Counter(x[7] for x in v)),'visual_proxy_vectors':sum(x[8] is not None for x in v),'visual_pixel_vectors':0,'embedding_digest':emb.digest if emb else None,'schema':1}
   c.executemany('insert into meta values(?,?)',[(k,json.dumps(x)) for k,x in status.items()])
   assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
  os.replace(tmp,output);print(json.dumps(status))
 finally:tmp.unlink(missing_ok=True)
