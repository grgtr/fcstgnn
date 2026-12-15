"""Public NASA, UCI, and ISRUC cohort III sources, run from repository root."""
import hashlib, json, re, shutil, time, urllib.request as web
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

raw = Path("data/raw")
raw.mkdir(exist_ok=True, parents=True)
def reserve():
    for path in [Path("."), Path("/mnt/d")]:
        if path.exists() and shutil.disk_usage(path).free < 32*2**30:
            raise OSError("Резерв 30 ГиБ под угрозой")

def retry(fn):
    for i in range(4):
        try:
            return fn()
        except Exception as e:
            print("Попытка",i+1,repr(e),flush=True)
            if i==3: raise
            time.sleep(2**i)

def fetch(name,url,kind):
    p=raw/name
    p.parent.mkdir(exist_ok=True,parents=True)
    part=p.with_suffix(p.suffix+".part")
    def transfer():
        reserve()
        offset=part.stat().st_size if part.exists() else 0
        request=web.Request(url,headers={"Range":f"bytes={offset}-"} if offset else {})
        with web.urlopen(request,timeout=90) as r:
            if r.status==206:
                assert r.headers["Content-Range"].startswith(f"bytes {offset}-")
            else: offset=0
            if "html" in r.headers.get("Content-Type",""):
                raise ValueError(f"{name} HTML вместо данных")
            with part.open("ab" if offset else "wb") as out:
                shutil.copyfileobj(r,out,2**20)
            if r.headers.get("Content-Length"):
                assert part.stat().st_size==offset+int(r.headers["Content-Length"])
        try:
            if kind=="zip":
                with ZipFile(part) as z: assert z.testzip() is None
            if kind=="mat":
                with part.open("rb") as f: assert f.read(6)==b"MATLAB" and part.stat().st_size>300_000_000
            if kind=="txt":
                labels=list(map(int,part.read_text(encoding="utf-8-sig").strip().splitlines()))
                assert len(labels)>700 and set(labels)<=set([0,1,2,3,5])
        except Exception:
            part.unlink(missing_ok=True)
            raise
        part.replace(p)
    if not p.exists(): retry(transfer)
    with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    meta=p.with_suffix(p.suffix+".json")
    if meta.exists(): assert json.loads(meta.read_text())["sha256"]==digest
    meta.write_text(json.dumps(dict(url=url,sha256=digest,bytes=p.stat().st_size),indent=2))
    print(name,p.stat().st_size,digest,flush=True)
    return p

def folder(fid):
    def read():
        with web.urlopen("https://drive.google.com/drive/folders/"+fid,timeout=40) as r:
            html=r.read().decode()
        items=re.findall(r'data-id="([\w-]{15,})".*?aria-label="([^"]+)"',html)
        return {s.split()[0]:key for key,s in items if " Shared" in s}
    return retry(read)

def nasa():
    p=fetch("CMAPSSData.zip","https://data.nasa.gov/docs/legacy/CMAPSSData.zip","zip")
    with ZipFile(p) as z:
        for i in range(1,5):
            for prefix in ["RUL","train","test"]:
                z.extract(f"{prefix}_FD00{i}.txt",raw/"CMAPSSData")

def har():
    p=fetch("HAR.zip","https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip","zip")
    with ZipFile(p) as z:
        with ZipFile(z.extract("UCI HAR Dataset.zip",raw)) as data:
            for n in data.namelist():
                if n.startswith("UCI HAR Dataset/") and n.endswith(".txt"): data.extract(n,raw)

def isruc():
    mat=folder("1beKxa5tGbGjH75idoSQE-M19DofeeBFU")
    labels=folder("1P8c7H5mnFScXVG4-hIsk5ePapzRgklqA")
    base="https://drive.usercontent.google.com/download?export=download&confirm=t&id="
    def subject(i):
        name=f"{i}_1.txt"
        fid=folder(labels[str(i)])[name]
        fetch("ISRUC/"+name,base+fid,"txt")
        name=f"subject{i}.mat"
        fetch("ISRUC/"+name,base+mat[name],"mat")
    with ThreadPoolExecutor(3) as pool: list(pool.map(subject,range(1,11)))

if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(fn) for fn in (nasa,har,isruc)]
        for job in jobs: job.result()
