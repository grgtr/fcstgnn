"""One worker per GPU. Clock includes worker startup, validation, checkpointing."""
import settings
from settings import ORDER
from download import reserve
import argparse, datetime as dt, json, os, sys, subprocess, shlex, time, fcntl, statistics
from pathlib import Path
from zoneinfo import ZoneInfo
REG=Path("runs/queue.json")
ROOT=Path("runs")
def stamp():
    return dt.datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds")
def note(s):
    print(stamp(),s,flush=True)
    with open("JOURNAL.md","a") as f: print("\n- "+stamp()+" · "+s,file=f)
def save(state):
    state["used"]=sum(j["seconds"] for j in state["jobs"].values())
    tmp=REG.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(REG)
def ready(name):
    return Path(f"data/processed/{name}.json").exists()
def execute(cmd,log):
    note(f"`{shlex.join(cmd)}` · [лог]({log})")
    with log.open("a") as out:
        return subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT)
def summarize():
    if Path("scripts/report.py").exists():
        code=execute([sys.executable,"scripts/report.py"],Path("logs/report.log"))
        note(f"Сводка · код {code}")
        return code
    return 0
def queue(args):
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if REG.exists() and not args.resume: raise SystemExit("Use --resume")
    state=json.loads(REG.read_text()) if REG.exists() else {"jobs":{}}
    jobs=state["jobs"]
    state.update(budget=args.gpu_hours*3600,target=args.max_seeds,phase="running")
    if state.get("active"):
        key=state.pop("active")
        r=jobs[key]
        path=ROOT/key/"epochs.json"
        if path.exists(): r["seconds"]=max(r["seconds"],json.loads(path.read_text())[-1]["elapsed"])
        r["status"]="interrupted"
    save(state)
    def used(): return sum(item["seconds"] for item in jobs.values())
    def work(name,seed):
        key=f"{name}/{seed}"
        out=ROOT/key
        out.mkdir(exist_ok=True,parents=True)
        record=jobs.setdefault(key,dict(seconds=0))
        result=out/"result.json"
        if result.exists():
            record.update(status="done",seconds=max(record["seconds"],json.loads(result.read_text())["seconds"]))
            save(state)
            return True
        reserve()
        remaining=state["budget"]-used()
        if remaining<=0: return False
        start=time.time()
        record.update(start=start,status="running")
        state["active"]=key
        save(state)
        code=execute([sys.executable,"-u","scripts/train.py",name,str(seed),"--deadline",str(start+remaining)],out/"train.log")
        record["seconds"]+=time.time()-start
        state.pop("active")
        record.update(status="done" if code==0 and result.exists() else ("paused" if code==75 else "failed"),code=code)
        save(state)
        msg=f"{key} · {record['status']}, код {code}, {record['seconds']:.1f} с"
        if record["status"]=="done":
            res=json.loads(result.read_text())
            msg+=" · "+str(res["github"])+" · [результат]("+str(result)+")"
        note(msg)
        return code!=75
    note(f"Цель {args.max_seeds} кругов, бюджет {args.gpu_hours} GPU-ч. Источники и протокол проверены.")
    for seed in range(args.max_seeds):
        if seed and not any(f"{name}/{seed}" in jobs for name in ORDER):
            forecast=state.get("forecast",0)
            if used()+forecast*1.15>state["budget"]:
                state["phase"]="budget"
                break
        budget=True
        for name in ORDER:
            if ready(name) and not work(name,seed):
                budget=False
                break
        if not budget:
            state["phase"]="budget"
            break
        if seed==0 and args.wait_isruc and "ISRUC/0" not in jobs:
            if not ready("ISRUC"):
                note("Ожидание подготовки ISRUC, время ожидания не входит в бюджет GPU.")
                end=time.time()+args.wait_isruc
                while not ready("ISRUC") and time.time()<end: time.sleep(10)
            if ready("ISRUC") and not work("ISRUC",seed):
                state["phase"]="budget"
                break
        state["missing"]=[n for n in ORDER if not ready(n)]
        missing=[n for n in ORDER if ready(n) and jobs.get(f"{n}/{seed}",{}).get("status")!="done"]
        if missing or not any(ready(n) for n in ORDER):
            state["phase"]="needs_review"
            note(f"Ошибка конфигурации {missing}. Остальные готовые задания текущего круга обработаны.")
            break
        forecast=sum(statistics.mean(v["seconds"] for k,v in jobs.items() if k.startswith(n+"/") and v["status"]=="done")
                     for n in ORDER if ready(n))
        state.update(forecast=forecast,rounds=seed+1)
        save(state)
        note(f"Круг {seed+1} · потрачено {used()/3600:.3f} GPU-ч, прогноз на круг {forecast/60:.1f} мин, осталось до цели {(args.max_seeds-seed-1)*forecast/3600:.2f} ч. Пропущено {state['missing']}.")
        if seed<args.max_seeds-1: summarize()
    else: state["phase"]="partial" if state.get("missing") else "done"
    state["used"]=used()
    save(state)
    status=summarize()
    note(f"Очередь · {state['phase']} · {used()/3600:.3f} GPU-ч")
    return status or (1 if state["phase"]=="needs_review" else 0)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["status","run"])
    p.add_argument("--max-seeds",type=int,default=10)
    p.add_argument("--gpu-hours",type=float,default=3)
    p.add_argument("--wait-isruc",type=int,default=0,help="Seconds to wait after first round")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.action=="status":
        state=json.loads(REG.read_text()) if REG.exists() else {}
        state["used"]=sum(j["seconds"] for j in state.get("jobs",{}).values())
        print({k:v for k,v in state.items() if k!="jobs"})
        for key,rec in state.get("jobs",{}).items():
            file=ROOT/key/"epochs.json"
            print(key,rec["status"],round(rec["seconds"],1),len(json.loads(file.read_text())) if file.exists() else 0)
    else: raise SystemExit(queue(args))
