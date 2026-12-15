import os, sys, json, ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
SOURCE=ROOT/"upstream"/"FC_STGNN"
sys.path.insert(0,str(SOURCE))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mpl"))
os.environ["MPLBACKEND"]="Agg"
sys.dont_write_bytecode=True
ORDER=("FD001","HAR","ISRUC","FD002","FD003","FD004")
SETTINGS=ROOT/"configs"/"models.json"
if __name__=="__main__":
    configs={}
    for name in ORDER:
        kind="RUL" if name.startswith("FD") else name
        tree=ast.parse((SOURCE/f"main_{kind}.py").read_text())
        fn=next(item for item in ast.walk(tree) if isinstance(item,ast.FunctionDef) and item.name.startswith("args_config"))
        conf=dict(num_sensor=14,n_class=1,max_rul=125,drop_last=False)
        for node in fn.body:
            if isinstance(node,ast.If):
                if ast.literal_eval(node.test.comparators[0])!=int(name[-1]): continue
                nodes=node.body
            else: nodes=[node]
            for a in nodes:
                if isinstance(a,ast.Assign):
                    k=a.targets[0].attr
                    if k=="time_denpen_len": continue
                    conf[k]=ast.literal_eval(a.value)
        conf["time_denpen_len"]=conf["window_sample"]//conf["patch_size"]
        configs[name]=conf
    SETTINGS.write_text(json.dumps(configs,indent=2)+"\n")
    print(configs)
else:
    CONFIG=json.loads(SETTINGS.read_text())
