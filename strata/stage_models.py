"""Fetch pinned, hash-verified public models; no uploaded book data is transmitted."""
import argparse,hashlib,json,os,urllib.request,tempfile
from pathlib import Path
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('destination');p.add_argument('--bge-only',action='store_true');p.add_argument('--larger-vision',action='store_true');a=p.parse_args()
 data=json.loads(Path(__file__).with_name('models.json').read_text())
 root=Path(a.destination);root.mkdir(exist_ok=True,parents=True)
 for m in data:
  name=m['path']
  if a.bge_only and not name.startswith('bge/'):continue
  if not a.bge_only and not name.startswith(('bge/','vision4/' if a.larger_vision else 'vision/')):continue
  dst=root/name;dst.parent.mkdir(exist_ok=True,parents=True)
  if dst.is_file() and dst.stat().st_size==m['bytes'] and digest(dst)==m['sha256']:
   print('verified',name);continue
  fd,tn=tempfile.mkstemp(dir=dst.parent,prefix='.model-')
  try:
   print('downloading',name,flush=True)
   req=urllib.request.Request('https://huggingface.co/'+m['repo']+'/resolve/'+m['revision']+'/'+m['remote'],headers={'User-Agent':'BookEvidenceReader/1.0'})
   sha=hashlib.sha256();total=0
   with os.fdopen(fd,'wb') as f, urllib.request.urlopen(req,timeout=180) as r:
    while chunk:=r.read(1024*1024):
     total+=len(chunk)
     if total>m['bytes']:raise ValueError('download larger than manifest')
     sha.update(chunk);f.write(chunk)
   if total!=m['bytes'] or sha.hexdigest()!=m['sha256']:raise ValueError('model digest or size mismatch')
   os.replace(tn,dst)
  finally:Path(tn).unlink(missing_ok=True)
if __name__=='__main__':main()
